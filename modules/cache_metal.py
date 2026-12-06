import os
import re
import sys
import copy
import json
import math
import mmap
import time
import struct
import argparse
import contextlib
import warnings
from concurrent.futures import Future, ThreadPoolExecutor

import numpy as np

import util_gpu
from cache import (NATIVE_MODEL_FILES, SOGAR_RECORD_DTYPE, SOGAR_RECORD_SIZE, _dnn_network, build_action_plan,
                   build_single_tables, compare_caches, load_actions, load_concatenated_instances)
from cache_cpu import CpuCacheBuilder, compute_loss_cpu, cpu_threads, load_predictor_cpu, load_trained_model_cpu
from util_gpu import CDF

# Apple-GPU (Metal) version of cache.py: the same tables, rows, costs and packed layout. Rows, costs and tree-model
# predictions run as Metal kernels (torch.mps.compile_shader), tabnet/dnn on MPS; packing on the CPU as cache_cpu.py,
# into page-aligned memory that recourse-metal maps for the GPU without a copy.
SOGAR_METAL_MEM_FRACTION = 0.25        # of the GPU's recommended working set, for one batch
SOGAR_METAL_MAX_BATCH_BYTES = 4 << 30
# rows per batch at most: without materialized rows a batch is limited by this, not by its memory, so that one kernel
# call stays short (macOS may stop long GPU command buffers when the GPU also drives the display); the batch size
# changes nothing in the cache
SOGAR_METAL_MAX_BATCH_ROWS = 1 << 25
TORCH_MPS_CHUNK_ROWS = 1 << 16
# the last SOGAR_METAL_TREE_CHECK=1 result (rows, margins, flips, costs differing; identical), for metal_check.py
LAST_TREE_CHECK = None

_KERNELS = r'''
#include <metal_stdlib>
using namespace metal;

// NaN tested on the bits: the kernels may be compiled with fast math
inline bool is_nan_bits(float v) { return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u; }

// One row per (instance, action) of the batch, as cache.py's fill_rows + scatter_rows; with mps != 0 also the
// action's MPS cost: the max over its components' costs and 0, NaN propagating (cp.max). Exact in float32: rounding
// to float32 is monotonic, so the max of the rounded single costs is the rounded max.
kernel void rows_and_costs(device float* rows, device float* act_cost,
                           device const float* x32, device const int* inv, device const int* act_ptr,
                           device const int* es, device const long* ebase, device const int* estride,
                           device const float* vals, device const int* tcols, device const int* comp,
                           device const float* costs32, device const int* cost_off,
                           constant long& b0, constant long& n_rows, constant long& n_actions,
                           constant long& n_features, constant long& n_single, constant long& k_max,
                           constant long& mps, uint t [[thread_position_in_grid]]) {
  if (long(t) >= n_rows) return;
  const uint b = t / uint(n_actions);
  const uint a = t - b * uint(n_actions);
  const long i = b0 + long(b);
  device float* row = rows + long(t) * n_features;
  device const float* base = x32 + i * n_features;
  for (long f = 0; f < n_features; ++f) row[f] = base[f];
  device const int* inv_i = inv + i * n_single;
  for (int e = act_ptr[a]; e < act_ptr[a + 1]; ++e) {
    const long src = ebase[e] + long(inv_i[es[e]]) * long(estride[e]);
    const int col = tcols[src];
    if (col >= 0) row[col] = vals[src];
  }
  if (mps != 0) {
    float m = -INFINITY;
    bool has_nan = false;
    for (long k = 0; k < k_max; ++k) {
      const int j = comp[long(a) * k_max + k];
      const float v = j == int(n_single) ? 0.0f : costs32[cost_off[j] + inv_i[j]];
      if (is_nan_bits(v)) has_nan = true;
      else if (v > m) m = v;
    }
    act_cost[t] = has_nan ? NAN : (m > 0.0f ? m : 0.0f);
  }
}

// The raw score (margin) of a tree ensemble per row, summed in float32 from `base`. flags: bit 0 default left,
// bits 1-2 LightGBM missing type (0 none, 1 zero, 2 NaN), bit 3 XGBoost split (v < threshold, NaN goes default).
// LightGBM thresholds are the largest float32 not above the double threshold, so v <= threshold is LightGBM's
// double comparison for every float32 v.
kernel void tree_margin(device float* margin, device const float* rows, device const int* feature,
                        device const float* threshold, device const int* left, device const int* right,
                        device const uchar* flags, device const float* leaf_value, device const int* roots,
                        constant long& n_rows, constant long& n_features, constant long& n_trees,
                        constant float& base, uint t [[thread_position_in_grid]]) {
  if (long(t) >= n_rows) return;
  device const float* x = rows + long(t) * n_features;
  float m = base;
  for (long k = 0; k < n_trees; ++k) {
    int node = roots[k];
    while (feature[node] >= 0) {
      float v = x[feature[node]];
      const uchar fl = flags[node];
      const bool nan_v = is_nan_bits(v);
      bool go_left;
      if ((fl & 8) != 0) {
        go_left = nan_v ? (fl & 1) != 0 : v < threshold[node];
      } else {
        const uchar missing = (fl >> 1) & 3;
        if (nan_v && missing != 2) v = 0.0f;
        if ((missing == 1 && v >= -1e-35f && v <= 1e-35f) || (missing == 2 && nan_v)) go_left = (fl & 1) != 0;
        else go_left = v <= threshold[node];
      }
      node = go_left ? left[node] : right[node];
    }
    m += leaf_value[node];
  }
  margin[t] = m;
}

// Tree models without the rows (SOGAR_METAL_TREE_EDITS, on by default): the same margins, bit for bit, from the same
// float32 values, comparisons and leaf values added in the same tree order. An action changes a few columns of its
// instance (its edits, at most MAX_EDITS, applied in rows_and_costs' order: a later edit of a column wins), so a tree
// walk reads the instance's own row (shared by all its actions, so cached) and the edits; and a tree whose path for the
// instance tests none of the edited columns ends in the same leaf as for the instance itself, so its leaf value is
// taken from tree_paths instead of walking it.
#ifndef MAX_EDITS
#define MAX_EDITS 8
#endif

// One split, as tree_margin decides it
inline bool go_left_at(float v, uchar fl, float thr) {
  const bool nan_v = is_nan_bits(v);
  if ((fl & 8) != 0) return nan_v ? (fl & 1) != 0 : v < thr;
  const uchar missing = (fl >> 1) & 3;
  if (nan_v && missing != 2) v = 0.0f;
  if ((missing == 1 && v >= -1e-35f && v <= 1e-35f) || (missing == 2 && nan_v)) return (fl & 1) != 0;
  return v <= thr;
}

// Per instance b of the batch (instance b0 + b) and tree k: the leaf value of the instance itself (base_leaf[b * n_trees
// + k]) and the columns its path tests (bit k % 32 of path_mask[(b * n_features + f) * words + k / 32] for column f; the
// buffer zeroed before). Thread (b, w) takes trees 32w .. 32w + 31, so it alone writes word w.
kernel void tree_paths(device float* base_leaf, device int* path_mask, device const float* x32,
                       device const int* feature, device const float* threshold, device const int* left,
                       device const int* right, device const uchar* flags, device const float* leaf_value,
                       device const int* roots, constant long& b0, constant long& nb, constant long& n_features,
                       constant long& n_trees, constant long& words, uint t [[thread_position_in_grid]]) {
  if (long(t) >= nb * words) return;
  const long b = long(t) / words;
  const long w = long(t) - b * words;
  device const float* x = x32 + (b0 + b) * n_features;
  device int* pm = path_mask + b * n_features * words;
  const long k_end = 32 * w + 32 < n_trees ? 32 * w + 32 : n_trees;
  for (long k = 32 * w; k < k_end; ++k) {
    const int bit = as_type<int>(1u << uint(k - 32 * w));
    int node = roots[k];
    while (feature[node] >= 0) {
      const int f = feature[node];
      pm[long(f) * words + w] |= bit;
      node = go_left_at(x[f], flags[node], threshold[node]) ? left[node] : right[node];
    }
    base_leaf[b * n_trees + k] = leaf_value[node];
  }
}

// The margin of row t = (instance b0 + b, action a) of the batch, as tree_margin on rows_and_costs' row
kernel void tree_margin_edits(device float* margin, device const float* x32, device const int* inv,
                              device const int* act_ptr, device const int* es, device const long* ebase,
                              device const int* estride, device const float* vals, device const int* tcols,
                              device const int* feature, device const float* threshold, device const int* left,
                              device const int* right, device const uchar* flags, device const float* leaf_value,
                              device const int* roots, device const float* base_leaf, device const int* path_mask,
                              constant long& b0, constant long& n_rows, constant long& n_actions,
                              constant long& n_features, constant long& n_single, constant long& n_trees,
                              constant long& words, constant float& base, uint t [[thread_position_in_grid]]) {
  if (long(t) >= n_rows) return;
  const uint b = t / uint(n_actions);
  const uint a = t - b * uint(n_actions);
  const long i = b0 + long(b);
  device const float* x = x32 + i * n_features;
  device const int* inv_i = inv + i * n_single;
  int ecol[MAX_EDITS];
  float evals[MAX_EDITS];
  int ne = 0;
  for (int e = act_ptr[a]; e < act_ptr[a + 1]; ++e) {
    const long src = ebase[e] + long(inv_i[es[e]]) * long(estride[e]);
    const int col = tcols[src];
    if (col >= 0 && ne < MAX_EDITS) {  // MAX_EDITS: the most edit entries of an action (set by the host)
      ecol[ne] = col;
      evals[ne] = vals[src];
      ++ne;
    }
  }
  device const int* pm = path_mask + long(b) * n_features * words;
  device const float* bl = base_leaf + long(b) * n_trees;
  float m = base;
  for (long w = 0; w < words; ++w) {
    uint mask = 0;
    for (int j = 0; j < ne; ++j) mask |= as_type<uint>(pm[long(ecol[j]) * words + w]);
    const long k_end = 32 * w + 32 < n_trees ? 32 * w + 32 : n_trees;
    for (long k = 32 * w; k < k_end; ++k) {
      if (((mask >> uint(k - 32 * w)) & 1u) != 0) {
        int node = roots[k];
        while (feature[node] >= 0) {
          const int f = feature[node];
          float v = x[f];
          for (int j = 0; j < ne; ++j) {
            if (ecol[j] == f) v = evals[j];
          }
          node = go_left_at(v, flags[node], threshold[node]) ? left[node] : right[node];
        }
        m += leaf_value[node];
      } else {
        m += bl[k];
      }
    }
  }
  margin[t] = m;
}

// The rows of the batch rows which[0 .. count) (for the CPU recheck of margins near 0), as rows_and_costs builds them
kernel void rows_for(device float* rows, device const long* which, device const float* x32, device const int* inv,
                     device const int* act_ptr, device const int* es, device const long* ebase,
                     device const int* estride, device const float* vals, device const int* tcols,
                     constant long& b0, constant long& count, constant long& n_actions, constant long& n_features,
                     constant long& n_single, uint j [[thread_position_in_grid]]) {
  if (long(j) >= count) return;
  const long t = which[j];
  const long b = t / n_actions;
  const long a = t - b * n_actions;
  const long i = b0 + b;
  device float* row = rows + long(j) * n_features;
  device const float* src_row = x32 + i * n_features;
  for (long f = 0; f < n_features; ++f) row[f] = src_row[f];
  device const int* inv_i = inv + i * n_single;
  for (int e = act_ptr[a]; e < act_ptr[a + 1]; ++e) {
    const long src = ebase[e] + long(inv_i[es[e]]) * long(estride[e]);
    const int col = tcols[src];
    if (col >= 0) row[col] = vals[src];
  }
}

// rows_and_costs' MPS cost alone (the tree path needs no rows)
kernel void action_costs(device float* act_cost, device const int* inv, device const int* comp,
                         device const float* costs32, device const int* cost_off, constant long& b0,
                         constant long& n_rows, constant long& n_actions, constant long& n_single,
                         constant long& k_max, uint t [[thread_position_in_grid]]) {
  if (long(t) >= n_rows) return;
  const uint b = t / uint(n_actions);
  const uint a = t - b * uint(n_actions);
  device const int* inv_i = inv + (b0 + long(b)) * n_single;
  float m = -INFINITY;
  bool has_nan = false;
  for (long k = 0; k < k_max; ++k) {
    const int j = comp[long(a) * k_max + k];
    const float v = j == int(n_single) ? 0.0f : costs32[cost_off[j] + inv_i[j]];
    if (is_nan_bits(v)) has_nan = true;
    else if (v > m) m = v;
  }
  act_cost[t] = has_nan ? NAN : (m > 0.0f ? m : 0.0f);
}
'''


def page_aligned_empty(count, dtype):
  # anonymous memory: page aligned and a whole number of pages, so recourse-metal can map it for the GPU in place
  nbytes = count * np.dtype(dtype).itemsize
  size = max(mmap.PAGESIZE, -(-nbytes // mmap.PAGESIZE) * mmap.PAGESIZE)
  return np.frombuffer(mmap.mmap(-1, size), dtype=dtype, count=count)


class MetalCacheBuilder(CpuCacheBuilder):
  # cache_cpu's builder (same packing, same CpuCache result), with the packed entries in page-aligned memory
  def __init__(self, n_instances, n_actions):
    super().__init__(n_instances, n_actions)
    self.packed = page_aligned_empty(n_instances * n_actions, np.uint16)


def _float32_floor(x):
  # the largest float32 <= x (x a double)
  with np.errstate(over='ignore'):
    f = np.float32(x)
  if float(f) > x:
    f = np.nextafter(f, np.float32(-np.inf))
  return f


class TreeForest:
  # A binary tree ensemble as flat node arrays for tree_margin; leaves have feature -1. value_bound: the sum over
  # trees of the largest |leaf value|, plus |base|, for the float32 error bound of the margin.
  def __init__(self):
    self.feature, self.threshold, self.left, self.right, self.flags, self.value = [], [], [], [], [], []
    self.roots = []
    self.base = 0.0
    self.value_bound = 0.0
    self.sigmoid = 1.0

  def node(self):
    self.feature.append(-1)
    self.threshold.append(np.float32(0))
    self.left.append(-1)
    self.right.append(-1)
    self.flags.append(0)
    self.value.append(0.0)
    return len(self.feature) - 1

  def arrays(self):
    return {
      'feature': np.asarray(self.feature, dtype=np.int32),
      'threshold': np.asarray(self.threshold, dtype=np.float32),
      'left': np.asarray(self.left, dtype=np.int32),
      'right': np.asarray(self.right, dtype=np.int32),
      'flags': np.asarray(self.flags, dtype=np.uint8),
      'value': np.asarray(self.value, dtype=np.float32),
      'roots': np.asarray(self.roots, dtype=np.int32),
    }

  @property
  def n_trees(self):
    return len(self.roots)

  def margin_window(self):
    # |float32 margin - exact margin| <= this (n float32 adds and the leaf values rounded to float32), plus the
    # float32 rounding of a probability near 0.5: rows inside it are decided by the native library on the CPU
    return (self.n_trees + 2) * 2.0 ** -23 * self.value_bound + 2.0 ** -20


def lightgbm_forest(booster):
  model = booster.dump_model()
  if model.get('num_class', 1) != 1 or model.get('num_tree_per_iteration', 1) != 1:
    raise ValueError("cache_metal: only binary LightGBM models")
  m = re.search(r'sigmoid:([0-9.eE+-]+)', model.get('objective', ''))
  forest = TreeForest()
  forest.sigmoid = float(m.group(1)) if m else 1.0
  missing_types = {'None': 0, 'Zero': 1, 'NaN': 2}

  def add(node):
    i = forest.node()
    if 'split_index' not in node:
      forest.value[i] = node['leaf_value']
      return i, abs(node['leaf_value'])
    if node.get('decision_type', '<=') != '<=':
      raise ValueError(f"cache_metal: LightGBM split {node['decision_type']} (categorical) is not supported")
    forest.feature[i] = int(node['split_feature'])
    forest.threshold[i] = _float32_floor(float(node['threshold']))
    forest.flags[i] = (1 if node['default_left'] else 0) | (missing_types[node['missing_type']] << 1)
    forest.left[i], left_max = add(node['left_child'])
    forest.right[i], right_max = add(node['right_child'])
    return i, max(left_max, right_max)

  for tree in model['tree_info']:
    root, tree_max = add(tree['tree_structure'])
    forest.roots.append(root)
    forest.value_bound += tree_max
  return forest


def xgboost_forest(booster):
  learner = json.loads(booster.save_raw('json').decode())['learner']
  objective = learner['objective']['name']
  if objective not in ('binary:logistic', 'binary:logitraw', 'reg:logistic'):
    raise ValueError(f"cache_metal: XGBoost objective {objective} is not supported (binary only)")
  booster_cfg = learner['gradient_booster']
  if booster_cfg.get('name', 'gbtree') != 'gbtree':
    raise ValueError(f"cache_metal: XGBoost booster {booster_cfg.get('name')} is not supported (gbtree only)")
  base_score = float(re.findall(r'[-+0-9.eE]+', str(learner['learner_model_param']['base_score']))[0])
  forest = TreeForest()
  # XGBoost keeps base_score as a probability for the logistic objectives; the margin starts from its logit
  forest.base = base_score if objective == 'binary:logitraw' else math.log(base_score / (1.0 - base_score))
  forest.value_bound = abs(forest.base)
  for tree in booster_cfg['model']['trees']:
    if any(int(s) != 0 for s in tree.get('split_type', [])):
      raise ValueError("cache_metal: XGBoost categorical splits are not supported")
    offset = len(forest.feature)
    tree_max = 0.0
    for k in range(len(tree['left_children'])):
      i = forest.node()
      if tree['left_children'][k] == -1:
        forest.value[i] = tree['split_conditions'][k]
        tree_max = max(tree_max, abs(tree['split_conditions'][k]))
        continue
      forest.feature[i] = int(tree['split_indices'][k])
      forest.threshold[i] = np.float32(tree['split_conditions'][k])
      forest.left[i] = offset + int(tree['left_children'][k])
      forest.right[i] = offset + int(tree['right_children'][k])
      forest.flags[i] = (1 if int(tree['default_left'][k]) else 0) | 8
    forest.roots.append(offset)
    forest.value_bound += tree_max
  return forest


def model_forest(model, model_type):
  if model_type == 'lightgbm':
    return lightgbm_forest(model.booster_ if hasattr(model, 'booster_') else model)
  booster = model.get_booster() if hasattr(model, 'get_booster') else model
  return xgboost_forest(booster)


class TreeMetalPredictor:
  # flips (uint8) of a batch of rows on the GPU; rows whose float32 margin is too close to 0 for the sign to be
  # certain are predicted again by the native library on the CPU (cache_cpu's predictor), so the 0/1 loss matches
  # cache_cpu.py exactly. Other losses take the probabilities from the float32 margin.
  def __init__(self, torch, lib, model, model_type, threads):
    self.torch = torch
    self.lib = lib
    self.forest = model_forest(model, model_type)
    self.window = self.forest.margin_window()
    self.cpu_predict = load_predictor_cpu(model, model_type, threads)
    self.arrays = {k: torch.from_numpy(v).to('mps') for k, v in self.forest.arrays().items()}
    self.rechecked = 0
    self.plan = {}  # the batch tables of the tree path without rows (set_plan)

  def margin_rows(self, rows, n_rows, n_features):
    # the margins of materialized rows (rows_and_costs)
    a = self.arrays
    margin = self.torch.empty(n_rows, dtype=self.torch.float32, device='mps')
    self.lib.tree_margin(margin, rows, a['feature'], a['threshold'], a['left'], a['right'], a['flags'], a['value'],
                         a['roots'], n_rows, n_features, self.forest.n_trees, float(self.forest.base), threads=n_rows)
    return margin

  def set_plan(self, plan):
    # the tree path without rows (margin_edits, rows_near): the batch tables on the GPU (x32, inv, act_ptr, es, ebase,
    # estride, vals, tcols) and n_actions, n_features, n_single
    self.plan = plan

  def margin_edits(self, b0, nb, n_rows):
    # the margins of the batch's nb instances from b0 (n_rows rows), as margin_rows on rows_and_costs' rows
    torch = self.torch
    a = self.arrays
    p = self.plan
    n_trees = self.forest.n_trees
    words = (n_trees + 31) // 32
    base_leaf = torch.empty(nb * n_trees, dtype=torch.float32, device='mps')
    path_mask = torch.zeros(nb * p['n_features'] * words, dtype=torch.int32, device='mps')
    self.lib.tree_paths(base_leaf, path_mask, p['x32'], a['feature'], a['threshold'], a['left'], a['right'], a['flags'],
                        a['value'], a['roots'], b0, nb, p['n_features'], n_trees, words, threads=nb * words)
    margin = torch.empty(n_rows, dtype=torch.float32, device='mps')
    self.lib.tree_margin_edits(margin, p['x32'], p['inv'], p['act_ptr'], p['es'], p['ebase'], p['estride'], p['vals'],
                               p['tcols'], a['feature'], a['threshold'], a['left'], a['right'], a['flags'], a['value'],
                               a['roots'], base_leaf, path_mask, b0, n_rows, p['n_actions'], p['n_features'],
                               p['n_single'], n_trees, words, float(self.forest.base), threads=n_rows)
    return margin

  def rows_near(self, b0, which):
    # the rows `which` (batch row numbers, int64 on the GPU) as rows_and_costs builds them, for the CPU recheck
    p = self.plan
    count = which.numel()
    rows = self.torch.empty((count, p['n_features']), dtype=self.torch.float32, device='mps')
    self.lib.rows_for(rows, which, p['x32'], p['inv'], p['act_ptr'], p['es'], p['ebase'], p['estride'], p['vals'],
                      p['tcols'], b0, count, p['n_actions'], p['n_features'], p['n_single'], threads=count)
    return rows

  def flips_from_margin(self, margin, loss, rows_at, count=True):
    # rows_at(which): the rows of the batch row numbers which (int64 on the GPU)
    torch = self.torch
    if loss != '01':
      p1 = torch.sigmoid(margin * self.forest.sigmoid).cpu().numpy()
      return compute_loss_cpu(p1, loss)
    flips = (margin > 0).to(torch.uint8).cpu().numpy()
    near = torch.nonzero(margin.abs() <= self.window).flatten()
    if near.numel():
      idx = near.cpu().numpy()
      flips[idx] = compute_loss_cpu(self.cpu_predict(rows_at(near).cpu().numpy()), '01')
      if count:
        self.rechecked += idx.size
    return flips

  def flips(self, rows, n_rows, n_features, loss):
    margin = self.margin_rows(rows, n_rows, n_features)
    return self.flips_from_margin(margin, loss, lambda near: rows[near])

  def flips_edits(self, b0, nb, n_rows, loss):
    # flips without the rows; also returns the margins (for SOGAR_METAL_TREE_CHECK)
    margin = self.margin_edits(b0, nb, n_rows)
    return self.flips_from_margin(margin, loss, lambda near: self.rows_near(b0, near)), margin


class TorchMpsPredictor:
  # the network on MPS in eval mode (the original pytorch_tabnet modules); class probabilities of MPS rows
  def __init__(self, torch, network, chunk_rows=TORCH_MPS_CHUNK_ROWS):
    self.torch = torch
    self.network = copy.deepcopy(network).to('mps').eval()  # a copy: an in-memory model stays where it is
    for m in self.network.modules():
      for k, v in list(vars(m).items()):
        if isinstance(v, torch.Tensor) and v.device.type != 'mps':
          setattr(m, k, v.to('mps'))
      if hasattr(m, 'virtual_batch_size'):
        m.virtual_batch_size = chunk_rows  # ghost batch norm in eval mode: running stats, the chunking only costs time
    self.chunk_rows = chunk_rows
    self.rechecked = 0

  def flips(self, rows, n_rows, _n_features, loss):
    # _n_features: the same arguments as TreeMetalPredictor.flips (the network takes the width from the rows)
    torch = self.torch
    out = torch.empty((n_rows, 2), dtype=torch.float32, device='mps')
    with torch.inference_mode():
      for s in range(0, n_rows, self.chunk_rows):
        e = min(s + self.chunk_rows, n_rows)
        logits = self.network(rows[s:e])
        if isinstance(logits, tuple):
          logits = logits[0]
        out[s:e] = torch.nn.functional.softmax(logits.float(), dim=1)
    return compute_loss_cpu(out.cpu().numpy(), loss)


def mps_working_set(torch):
  # the GPU memory macOS recommends for this process (unified memory, so part of the RAM)
  if hasattr(torch.mps, 'recommended_max_memory'):
    return int(torch.mps.recommended_max_memory())
  return 8 << 30


def pick_batch_size_metal(torch, n_actions, n_features, rows=True) -> tuple[int, int]:
  # rows: the batch's rows are materialized (rows_and_costs), else only margins, costs and flips per row
  working_set = mps_working_set(torch)
  per_instance = n_actions * ((n_features * 4 if rows else 0) + 4 + 4 + 2 * 4 + 1 + 4 + 1 + SOGAR_RECORD_SIZE)
  budget = min(SOGAR_METAL_MAX_BATCH_BYTES, int(working_set * SOGAR_METAL_MEM_FRACTION))
  return max(1, min(budget // per_instance, SOGAR_METAL_MAX_BATCH_ROWS // n_actions)), working_set


def generate_cost_prediction_cache_metal(dataset_name, model_type, fold, loss, cost, batch_size=0, compare=None,
                                         profile=False, model=None, keep_in_memory=False, threads=0,
                                         torch_chunk=TORCH_MPS_CHUNK_ROWS, progress=None):
  # model: an already fitted in-memory model (e.g. straight from training); when None the fold's saved trained_model.*
  # file is loaded instead
  # keep_in_memory: return a CpuCache (packed as it is built, page aligned for recourse-metal) instead of writing
  # prediction_cache.bin
  # progress: called with the fraction of instances done (0..1) after each batch, e.g. for a console progress line
  global LAST_TREE_CHECK
  import torch
  if not torch.backends.mps.is_available():
    print("  Error: MPS (Metal) is not available: cache_metal.py needs macOS on Apple silicon")
    return None
  warnings.filterwarnings('ignore', category=UserWarning)
  threads = cpu_threads(threads)

  sogar_dir = os.path.join(os.path.dirname(str(__file__)), '..', 'results', 'sogar')
  dataset_dir = os.path.join(sogar_dir, dataset_name)
  fold_dir = os.path.join(dataset_dir, model_type, f'f{fold}')
  actions_file = os.path.join(dataset_dir, 'actions.json')
  concatenated_file = os.path.join(fold_dir, 'concatenated_instances.csv')
  model_file = os.path.join(fold_dir, NATIVE_MODEL_FILES[model_type])
  if not os.path.exists(model_file) and os.path.exists(os.path.join(fold_dir, 'trained_model.pkl')):
    model_file = os.path.join(fold_dir, 'trained_model.pkl')
  output_file = os.path.join(fold_dir, 'prediction_cache.bin')

  required = [(actions_file, 'actions.json'), (concatenated_file, 'concatenated_instances.csv')]
  if model is None:
    required.append((model_file, os.path.basename(model_file)))
  for file_path, file_desc in required:
    if not os.path.exists(file_path):
      print(f"  Error: {file_desc} not found at {file_path}")
      return None

  def tick():
    if profile:
      torch.mps.synchronize()
    return time.perf_counter()

  timings = {k: 0.0 for k in
       ['1_load', '2a_cdf', '2b_tables', '3_plan', '4_model', '5_upload', '6_rows_costs', '8_predict', '9_pack',
        '10_write_wait']}
  t0 = time.time()
  ts = tick()
  actions = load_actions(actions_file)
  x_df = load_concatenated_instances(concatenated_file)
  x64 = x_df.to_numpy(dtype=np.float64, copy=True)
  n_inst, n_features = x64.shape
  n_actions = len(actions)
  n_single = next((i for i, a in enumerate(actions) if a['type'] == 'combination'), n_actions)
  singles = actions[:n_single]
  if model is None:
    model = load_trained_model_cpu(model_file)
  timings['1_load'] = tick() - ts
  print(f"   Instances: {n_inst:,}  Features: {n_features}  Actions: {n_actions:,} ({n_single:,} single)")
  print(f"   Entries: {n_inst * n_actions:,}  "
        f"Cache size: {float(n_inst * n_actions * SOGAR_RECORD_SIZE / (1 << 30)):.2f} GB")

  ts = tick()
  with util_gpu.numpy_kde():  # util_gpu's NumPy KDE (as cache_cpu.py)
    cdf = CDF(dataset_name, model_type, fold)
  timings['2a_cdf'] = tick() - ts
  ts = tick()
  tables = build_single_tables(x64, singles, cdf, cost)
  timings['2b_tables'] = tick() - ts
  ts = tick()
  comp_mat, e_action, e_single, e_local = build_action_plan(actions, n_single, tables['cols'], tables['val_stride'],
                                                            n_features)
  act_ptr = np.searchsorted(e_action, np.arange(n_actions + 1, dtype=np.int64))  # e_action is sorted
  k_max = comp_mat.shape[1]
  timings['3_plan'] = tick() - ts

  ts = tick()
  # tree models: the margins without the rows (SOGAR_METAL_TREE_EDITS=0: the rows path); SOGAR_METAL_TREE_CHECK=1 also
  # runs the rows path on every batch and compares the margins (bits), flips and costs
  tree_edits = model_type in ('lightgbm', 'xgboost') and os.environ.get('SOGAR_METAL_TREE_EDITS', '1') != '0'
  tree_check = tree_edits and os.environ.get('SOGAR_METAL_TREE_CHECK', '0') == '1'
  need_rows = not tree_edits or tree_check
  max_edits = int(np.diff(act_ptr).max()) if n_actions else 1  # edit entries of an action, at most
  lib = torch.mps.compile_shader(f'#define MAX_EDITS {max(1, max_edits)}\n' + _KERNELS)
  if model_type in ('lightgbm', 'xgboost'):
    predictor = TreeMetalPredictor(torch, lib, model, model_type, threads)
  elif model_type == 'tabnet':
    clf = model.classifier if hasattr(model, 'classifier') else model
    predictor = TorchMpsPredictor(torch, clf.network, torch_chunk)
  else:
    predictor = TorchMpsPredictor(torch, _dnn_network(torch, model), torch_chunk)
  timings['4_model'] = tick() - ts

  ts = tick()

  def to_mps(a, dtype):
    return torch.from_numpy(np.ascontiguousarray(a, dtype=dtype)).to('mps')

  x_g = to_mps(x64, np.float32)
  inv_g = to_mps(tables['inv'], np.int32)
  act_ptr_g = to_mps(act_ptr, np.int32)
  es_g = to_mps(e_single, np.int32)
  ebase_g = to_mps(tables['val_offset'][e_single] + e_local, np.int64)
  estride_g = to_mps(tables['val_stride'][e_single], np.int32)
  vals_g = to_mps(tables['vals'], np.float32)
  tcols_g = to_mps(tables['tcols'], np.int32)
  comp_g = to_mps(comp_mat, np.int32)
  costs32_g = to_mps(tables['costs'], np.float32)
  cost_off_g = to_mps(tables['cost_offset'], np.int32)
  timings['5_upload'] = tick() - ts
  mps = cost == 'MPS'
  # other cost methods add the component costs: in float64 on the CPU as cache.py, the GPU has no doubles
  single_costs = tables['costs']
  cost_offset = tables['cost_offset']

  if tree_edits and isinstance(predictor, TreeMetalPredictor):  # tree_edits: always a tree model
    predictor.set_plan({'x32': x_g, 'inv': inv_g, 'act_ptr': act_ptr_g, 'es': es_g, 'ebase': ebase_g,
                        'estride': estride_g, 'vals': vals_g, 'tcols': tcols_g, 'n_actions': n_actions,
                        'n_features': n_features, 'n_single': n_single})
    print(f"   Trees: walked with each action's edits (at most {max_edits}), only those its edits reach"
          f"{'; every batch also through the rows and compared (SOGAR_METAL_TREE_CHECK=1)' if tree_check else ''}")
  elif model_type in ('lightgbm', 'xgboost'):
    print("   Trees: on the rows of every action (SOGAR_METAL_TREE_EDITS=0)")
  check = {'rows': 0, 'margins': 0, 'flips': 0, 'costs': 0}

  builder = MetalCacheBuilder(n_inst, n_actions) if keep_in_memory else None
  if batch_size <= 0:
    batch_size, working_set = pick_batch_size_metal(torch, n_actions, n_features, rows=need_rows)
    print(f"   GPU working set: {working_set / (1 << 30):.1f} GB -> batch {batch_size} instances "
          f"({batch_size * n_actions:,} rows)")
  batch_size = min(batch_size, n_inst)
  rows_buf = torch.empty((batch_size * n_actions if need_rows else 0, n_features), dtype=torch.float32, device='mps')
  cost_buf = torch.empty(batch_size * n_actions, dtype=torch.float32, device='mps')

  def timed_write(fh, data):
    tw0 = time.perf_counter()
    fh.write(data)
    return time.perf_counter() - tw0

  write_time = 0.0
  with contextlib.ExitStack() as stack:
    write_fut: Future | None = None
    if builder is None:
      f_out = stack.enter_context(open(output_file, 'wb'))
      writer = stack.enter_context(ThreadPoolExecutor(max_workers=1))
      f_out.write(struct.pack('ii', n_inst, n_actions))
    for b0 in range(0, n_inst, batch_size):
      b1 = min(b0 + batch_size, n_inst)
      nb = b1 - b0
      n_rows = nb * n_actions

      ts = tick()
      if need_rows:
        lib.rows_and_costs(rows_buf, cost_buf, x_g, inv_g, act_ptr_g, es_g, ebase_g, estride_g, vals_g, tcols_g, comp_g,
                           costs32_g, cost_off_g, b0, n_rows, n_actions, n_features, n_single, k_max, int(mps),
                           threads=n_rows)
      if mps and tree_edits:
        # the costs alone (in check mode into their own buffer, compared with rows_and_costs')
        edit_cost = torch.empty(n_rows, dtype=torch.float32, device='mps') if tree_check else cost_buf
        lib.action_costs(edit_cost, inv_g, comp_g, costs32_g, cost_off_g, b0, n_rows, n_actions, n_single, k_max,
                         threads=n_rows)
        if tree_check:
          check['costs'] += int((edit_cost.view(torch.int32) != cost_buf[:n_rows].view(torch.int32)).sum().item())
          cost_buf[:n_rows] = edit_cost
      if mps:
        act_cost = None
      else:
        single_cost = single_costs[cost_offset[None, :] + tables['inv'][b0:b1]]
        single_cost = np.concatenate([single_cost, np.zeros((nb, 1), dtype=np.float64)], axis=1)
        act_cost = single_cost[:, comp_mat].sum(axis=2).astype(np.float32).reshape(-1)
      t1 = tick()
      timings['6_rows_costs'] += t1 - ts
      ts = t1

      if tree_edits and isinstance(predictor, TreeMetalPredictor):  # tree_edits: always a tree model
        loss_arr, margin = predictor.flips_edits(b0, nb, n_rows, loss)
        if tree_check:
          rows = rows_buf[:n_rows]
          margin_rows = predictor.margin_rows(rows, n_rows, n_features)
          loss_rows = predictor.flips_from_margin(margin_rows, loss, lambda near: rows[near], count=False)
          check['rows'] += n_rows
          check['margins'] += int((margin.view(torch.int32) != margin_rows.view(torch.int32)).sum().item())
          check['flips'] += int(np.count_nonzero(np.asarray(loss_arr) != np.asarray(loss_rows)))
        del margin
      else:
        loss_arr = predictor.flips(rows_buf[:n_rows], n_rows, n_features, loss)
      if act_cost is None:
        act_cost = cost_buf[:n_rows].cpu().numpy()
      t1 = tick()
      timings['8_predict'] += t1 - ts
      ts = t1

      if builder is not None:
        builder.add(b0, act_cost, loss_arr)
        timings['9_pack'] += time.perf_counter() - ts
      else:
        records = np.empty(n_rows, dtype=SOGAR_RECORD_DTYPE)
        records['c'] = act_cost
        records['l'] = loss_arr
        timings['9_pack'] += time.perf_counter() - ts
        ts = time.perf_counter()
        if write_fut is not None:
          write_time += write_fut.result()
        timings['10_write_wait'] += time.perf_counter() - ts
        write_fut = writer.submit(timed_write, f_out, records)
      print(f"\r   Progress: {b1 / n_inst * 100:3.0f}%", end='', flush=True)
      if progress is not None:
        progress(b1 / n_inst)
    print()
    if write_fut is not None:
      ts = time.perf_counter()
      write_time += write_fut.result()
      timings['10_write_wait'] += time.perf_counter() - ts

  del rows_buf, cost_buf
  torch.mps.empty_cache()  # the batch buffers' memory back to the system (shared with recourse-metal)
  metal_cache = None
  if builder is not None:
    ts = time.perf_counter()
    metal_cache = builder.finish()
    timings['9_pack'] += time.perf_counter() - ts
  total = time.time() - t0
  if tree_check:
    same = check['margins'] == 0 and check['flips'] == 0 and check['costs'] == 0
    LAST_TREE_CHECK = dict(check, identical=same)
    print(f"   Tree edits check: {check['rows']:,} rows, margins differing (bits) {check['margins']:,}, flips "
          f"{check['flips']:,}, costs {check['costs']:,} -> {'IDENTICAL' if same else 'DIFFERENT'}")
  if predictor.rechecked:
    print(f"   {predictor.rechecked:,} rows with a margin near 0 predicted again on the CPU")
  if profile:
    print("   Timing (s):")
    for k, v in timings.items():
      print(f"     {k:<14} {v:8.2f}")
    if builder is None:
      print(f"     {'10_write':<14} {write_time:8.2f}  (background thread, overlaps the batches)")
  if metal_cache is not None:
    print(f"  * kept in memory in {total:.1f}s: {metal_cache.describe()}")
    return metal_cache
  print(f"  * written in {total:.1f}s -> {output_file}")

  if compare:
    compare_path = compare if os.path.isabs(compare) or os.path.exists(compare) else os.path.join(fold_dir, compare)
    compare_caches(output_file, compare_path)
  return output_file


def main():
  parser = argparse.ArgumentParser(description='Generate cost prediction cache on an Apple GPU (Metal / MPS)')
  parser.add_argument('dataset', help='Dataset name (e.g., attrition)')
  parser.add_argument('--model', default='lightgbm', choices=['lightgbm', 'xgboost', 'tabnet', 'dnn'],
                      help='Model type (default: lightgbm)')
  parser.add_argument('--fold', type=int, choices=list(range(1, 11)), default=1, help='Fold number (default: 1)')
  parser.add_argument('--loss', default='01', choices=['01', 'proba', 'hinge', 'logloss'],
                      help='loss function (default: 01)')
  parser.add_argument('--cost', default='MPS', help='cost method (default: MPS)')
  parser.add_argument('--batch', type=int, default=0, help='instances per batch (0 = auto from the GPU working set)')
  parser.add_argument('--threads', type=lambda v: v if v == 'cores' else int(v), default=0,
                      help="CPU threads for packing and rechecks: 0 = every logical CPU (default), 'cores', or a number")
  parser.add_argument('--compare', default=None,
                      help='existing cache file to compare against (e.g. the cache_cpu.py prediction_cache.bin)')
  parser.add_argument('--in-memory', action='store_true',
                      help='build the packed in-memory cache instead of writing prediction_cache.bin')
  parser.add_argument('--profile', action='store_true', help='synchronize the GPU at each step and print per-step timing')
  parser.add_argument('--torch-chunk', type=int, default=TORCH_MPS_CHUNK_ROWS,
                      help=f'tabnet/dnn: rows per forward pass (default: {TORCH_MPS_CHUNK_ROWS})')
  args = parser.parse_args()

  cache = generate_cost_prediction_cache_metal(
    dataset_name=args.dataset,
    model_type=args.model,
    fold=args.fold,
    loss=args.loss,
    cost=args.cost,
    batch_size=args.batch,
    compare=args.compare,
    profile=args.profile,
    keep_in_memory=args.in_memory,
    threads=args.threads,
    torch_chunk=args.torch_chunk,
  )
  sys.exit(0 if cache is not None else 1)


if __name__ == '__main__':
  main()
