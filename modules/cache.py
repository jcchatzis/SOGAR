import os
import sys
import json
import time
import pickle
import struct
import argparse
import contextlib
import itertools
import tempfile
import warnings
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd

from util_gpu import CDF, DNNClassifier, apply_action, loss_hinge, loss_proba

SOGAR_COST_OUTPUT_DTYPE = np.float32
SOGAR_LOSS_OUTPUT_DTYPE = np.uint8
SOGAR_COST_BYTES = np.dtype(SOGAR_COST_OUTPUT_DTYPE).itemsize
SOGAR_LOSS_BYTES = np.dtype(SOGAR_LOSS_OUTPUT_DTYPE).itemsize
SOGAR_RECORD_SIZE = SOGAR_COST_BYTES + SOGAR_LOSS_BYTES
SOGAR_RECORD_DTYPE = np.dtype(
  [('c', np.dtype(SOGAR_COST_OUTPUT_DTYPE).newbyteorder('<')), ('l', SOGAR_LOSS_OUTPUT_DTYPE)])
SOGAR_GPU_MEM_FRACTION = 0.6


def load_actions(actions_file: str) -> list[dict[str, Any]]:
  with open(actions_file, 'r') as f:
    actions_dict: dict[str, Any] = json.load(f)
  actions = []
  for idx in sorted(actions_dict.keys(), key=int):
    action = actions_dict[idx]
    if action['type'] == 'combination':
      action['actions_ids'] = [int(x) for x in action['actions']]
    actions.append(action)
  return actions


def load_concatenated_instances(csv_file):
  df = pd.read_csv(csv_file)
  return df.drop(df.columns[-1], axis=1)


NATIVE_MODEL_FILES = {'lightgbm': 'trained_model.txt', 'xgboost': 'trained_model.json', 'tabnet': 'trained_model.zip',
                      'dnn': 'trained_model.pt'}
NATIVE_FIL_TYPES = {'trained_model.txt': 'lightgbm', 'trained_model.json': 'xgboost_json'}


def load_trained_model(model_file):
  if model_file.endswith('.zip'):
    from pytorch_tabnet.tab_model import TabNetClassifier
    model = TabNetClassifier(device_name='cuda')
    with warnings.catch_warnings(record=False):
      warnings.simplefilter('ignore', FutureWarning)
      model.load_model(model_file)
    return model
  if model_file.endswith('.pt'):
    import torch
    ckpt = torch.load(model_file, map_location='cpu', weights_only=False)
    model = DNNClassifier(**ckpt['params'], device='cuda')
    model.set_normalization(ckpt['norm_mean'], ckpt['norm_std'])
    model.load_state_dict(ckpt['state_dict'])
    return model
  with open(model_file, 'rb') as f:
    return pickle.load(f)


def action_columns(action):
  cols = set()
  if 'original_feature' in action:
    cols.add(int(action['original_feature']))
  if 'original_features' in action:
    cols.update(int(c) for c in action['original_features'])
  if 'original_feature_from' in action:
    cols.add(int(action['original_feature_from']))
  return np.array(sorted(cols), dtype=np.int64)


def fast_setup_on():
  # SOGAR_FAST_SETUP=0: the original np.unique(axis=0) per single action and np.unique overlap check (identical
  # results, ~1.8 s slower per adult fold)
  return os.environ.get('SOGAR_FAST_SETUP', '1') != '0'


class RowUniques:
  # np.unique(x64[:, cols], axis=0, return_index=True, return_inverse=True) for many column sets of one array, from one
  # integer key per row instead of sorting the rows as records (adult: 98 single actions, 1.4 -> ~0.1 s per fold).
  # Each column's values become their rank among its distinct values (np.unique of the column: the same float order and
  # equality as the record comparison, -0.0 == 0.0), computed once per column; the ranks of `cols`, in that order,
  # combined in mixed radix sort as the rows do lexicographically, so the 1-D np.unique of the keys (stable sort, the
  # first row of each group) gives the same unique order, first indices and inverse. None (the caller then uses
  # np.unique(axis=0)) for no columns, a column with NaN, or keys that would not fit in int64.
  def __init__(self, x64):
    self.x64 = x64
    self.ranks = {}

  def column(self, c):
    if c not in self.ranks:
      col = self.x64[:, c]
      if np.isnan(col).any():
        self.ranks[c] = None
      else:
        values, rank = np.unique(col, return_inverse=True)
        self.ranks[c] = (rank.reshape(-1).astype(np.int64), len(values))
    return self.ranks[c]

  def unique(self, cols):
    if len(cols) == 0:
      return None
    key = np.zeros(self.x64.shape[0], dtype=np.int64)
    radix = 1
    for c in cols:
      found = self.column(int(c))
      if found is None:
        return None
      rank, n_values = found
      radix *= n_values
      if radix >= 1 << 62:
        return None
      key *= n_values
      key += rank
    _, rep_idx, inv = np.unique(key, return_index=True, return_inverse=True)
    return rep_idx, inv.reshape(-1)


def build_single_tables(x64, singles, cdf, cost_method) -> dict[str, Any]:
  n = x64.shape[0]
  n_single = len(singles)
  inv_all = np.empty((n, n_single), dtype=np.int32)
  val_chunks, col_chunks, cost_chunks = [], [], []
  val_offset = np.empty(n_single, dtype=np.int64)
  val_stride = np.empty(n_single, dtype=np.int64)
  cost_offset = np.empty(n_single, dtype=np.int64)
  cols_list = []
  v_off = 0
  c_off = 0
  n_calls = 0
  row_uniques = RowUniques(x64) if fast_setup_on() else None
  for j, action in enumerate(singles):
    cols = action_columns(action)
    cols_list.append(cols)
    found = row_uniques.unique(cols) if row_uniques is not None else None
    if found is None:
      states = x64[:, cols]
      _, rep_idx, inv = np.unique(states, axis=0, return_index=True, return_inverse=True)
    else:
      rep_idx, inv = found
    inv = inv.reshape(-1)
    n_states = len(rep_idx)
    changes = []
    costs = np.empty(n_states, dtype=np.float64)
    for u, r in enumerate(rep_idx):
      modified, c = apply_action(x64[r], action, cdf, method=cost_method)
      new_vals = modified[cols]
      changed = np.flatnonzero(new_vals != x64[r, cols])
      changes.append((cols[changed], new_vals[changed]))
      costs[u] = c
    m = max(1, max(len(ch[0]) for ch in changes))
    vals = np.zeros((n_states, m), dtype=np.float32)
    tcols = np.full((n_states, m), -1, dtype=np.int32)
    for u, (ccols, cvals) in enumerate(changes):
      vals[u, :len(ccols)] = cvals
      tcols[u, :len(ccols)] = ccols
    n_calls += n_states
    inv_all[:, j] = inv
    val_chunks.append(vals.reshape(-1))
    col_chunks.append(tcols.reshape(-1))
    cost_chunks.append(costs)
    val_offset[j] = v_off
    val_stride[j] = m
    cost_offset[j] = c_off
    v_off += vals.size
    c_off += n_states
  return {
    'inv': inv_all,
    'vals': np.concatenate(val_chunks) if val_chunks else np.zeros(0, np.float32),
    'tcols': np.concatenate(col_chunks) if col_chunks else np.zeros(0, np.int32),
    'costs': np.concatenate(cost_chunks) if cost_chunks else np.zeros(0, np.float64),
    'val_offset': val_offset,
    'val_stride': val_stride,
    'cost_offset': cost_offset,
    'cols': cols_list,
    'n_calls': n_calls,
  }


def build_action_plan(actions, n_single, cols_list, val_stride, n_features):
  n_actions = len(actions)
  comps = [[a] if a < n_single else actions[a]['actions_ids'] for a in range(n_actions)]
  lens = np.fromiter((len(c) for c in comps), dtype=np.int64, count=n_actions)
  flat = np.fromiter(itertools.chain.from_iterable(comps), dtype=np.int64, count=int(lens.sum()))
  k_max = int(lens.max())
  comp_mat = np.full((n_actions, k_max), n_single, dtype=np.int32)
  rows = np.repeat(np.arange(n_actions, dtype=np.int64), lens)
  slot = np.arange(len(flat), dtype=np.int64) - np.repeat(np.cumsum(lens) - lens, lens)
  comp_mat[rows, slot] = flat

  def expand(counts):
    return np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(np.cumsum(counts) - counts, counts)

  clen = np.array([len(c) for c in cols_list], dtype=np.int64)
  coff = np.cumsum(clen) - clen
  cols_flat = np.concatenate(cols_list).astype(np.int64) if len(cols_list) else np.zeros(0, np.int64)
  multi = lens[rows] > 1
  ma, mj = rows[multi], flat[multi]
  if len(ma):
    cnt = clen[mj]
    keys = np.repeat(ma, cnt) * n_features + cols_flat[np.repeat(coff[mj], cnt) + expand(cnt)]
    if fast_setup_on():
      # the same count as len(keys) - len(np.unique(keys)): equal neighbours after a sort (adult 0.54 -> ~0.03 s)
      keys.sort()
      n_overlap = int(np.count_nonzero(keys[1:] == keys[:-1]))
    else:
      n_overlap = len(keys) - len(np.unique(keys))
    if n_overlap > 0:
      print(
        f"   WARNING: {n_overlap:,} overlapping columns inside combinations; GPU write order undefined (CPU may differ)")

  m = np.asarray(val_stride, dtype=np.int64)[flat].astype(np.int64, copy=False)
  e_action = np.repeat(rows, m)
  e_single = np.repeat(flat, m)
  e_local = expand(m)
  return comp_mat, e_action, e_single, e_local


def export_model_for_fil(model, model_type, tmp_dir):
  if model_type == 'lightgbm':
    path = os.path.join(tmp_dir, 'model.txt')
    booster = model.booster_ if hasattr(model, 'booster_') else model
    booster.save_model(path)
    return path, 'lightgbm'
  if model_type == 'xgboost':
    path = os.path.join(tmp_dir, 'model.json')
    booster = model.get_booster() if hasattr(model, 'get_booster') else model
    booster.save_model(path)
    return path, 'xgboost_json'
  raise ValueError(f"FIL supports only tree models (lightgbm, xgboost), got {model_type}")


_SCATTER_KERNEL = None
_FILL_KERNEL = None


def fill_rows(cp, rows, base, n_actions, n_features):
  global _FILL_KERNEL
  if _FILL_KERNEL is None:
    _FILL_KERNEL = cp.ElementwiseKernel(
      'raw float32 base, int64 AF, int64 F',
      'float32 rows',
      'rows = base[(i / AF) * F + (i % F)];',
      'sogar_fill_rows')
  _FILL_KERNEL(base, n_actions * n_features, n_features, rows)


def scatter_rows(cp, rows, ea, es, ebase, estride, inv_b, vals, tcols, n_actions, n_features, n_single):
  global _SCATTER_KERNEL
  if _SCATTER_KERNEL is None:
    _SCATTER_KERNEL = cp.ElementwiseKernel(
      'raw int32 ea, raw int32 es, raw int64 ebase, raw int32 estride, raw int32 inv, raw float32 vals, raw int32 tcols, int64 E, int64 A, int64 F, int64 NS',
      'raw float32 rows',
      '''
      long long b = i / E;
      long long e = i - b * E;
      long long src = ebase[e] + (long long)inv[b * NS + es[e]] * estride[e];
      int col = tcols[src];
      if (col >= 0) rows[(b * A + ea[e]) * F + col] = vals[src];
      ''',
      'sogar_scatter_rows')
  nb = rows.shape[0]
  n_entries = ea.size
  _SCATTER_KERNEL(ea, es, ebase, estride, inv_b, vals, tcols, n_entries, n_actions, n_features, n_single, rows, size=nb * n_entries)


def load_fil(path, fil_model_type):
  # noinspection PyPackageRequirements
  import nvforest
  fil = nvforest.load_model(path, model_type=fil_model_type, device='gpu', precision='single')
  assert isinstance(fil, nvforest.GPUForestInferenceClassifier), f"expected a classifier, got {type(fil).__name__}"
  return fil


def _make_fast_binary_embedder(torch, emb):
  if getattr(emb, 'skip_embedding', False) or not hasattr(emb, 'embeddings'):
    return None
  cont = [bool(c) for c in emb.continuous_idx]
  cat_pos = [i for i, c in enumerate(cont) if not c]
  if len(cat_pos) != len(emb.embeddings):
    return None
  for e in emb.embeddings:
    if tuple(e.weight.shape) != (2, 1):
      return None
  w = torch.stack([e.weight.detach()[:, 0] for e in emb.embeddings], dim=1).float().cuda()

  class FastBinaryEmbedder(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.register_buffer('cat_idx', torch.tensor(cat_pos, dtype=torch.long, device='cuda'))
      self.register_buffer('w0', w[0].contiguous())
      self.register_buffer('w1', w[1].contiguous())

    def forward(self, x):
      out = x.float().clone()
      xc = x[:, self.cat_idx].long()
      out[:, self.cat_idx] = torch.where(xc == 1, self.w1, self.w0)
      return out

  return FastBinaryEmbedder()


_SPARSEMAX_KERNEL = None


def _make_fast_sparsemax(torch):
  # noinspection PyPackageRequirements
  import cupy as cp

  global _SPARSEMAX_KERNEL
  if _SPARSEMAX_KERNEL is None:
    _SPARSEMAX_KERNEL = cp.RawKernel(r'''
        #define FULL 0xffffffffu
        #define NEG (-3.402823466e38f)
        extern "C" __global__
        void sparsemax_warp(const float* __restrict__ z, float* __restrict__ out, long long n, int d) {
            int lane = threadIdx.x & 31;
            long long r = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
            if (r >= n) return;
            const float* zr = z + r * d;
            float* orow = out + r * d;
            float v[4];
            float mx = NEG;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int j = lane + 32 * s;
                v[s] = (j < d) ? zr[j] : NEG;
                mx = fmaxf(mx, v[s]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, off));
            #pragma unroll
            for (int s = 0; s < 4; ++s) v[s] = (lane + 32 * s < d) ? v[s] - mx : NEG;
            int k[4] = {0, 0, 0, 0};
            float sm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) {
                for (int l = 0; l < 32; ++l) {
                    if (l + 32 * s2 >= d) break;
                    float zj = __shfl_sync(FULL, v[s2], l);
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        if (zj >= v[s]) { k[s] += 1; sm[s] += zj; }
                    }
                }
            }
            int kb = 0;
            float sb = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (lane + 32 * s < d && 1.0f + k[s] * v[s] > sm[s] && k[s] > kb) { kb = k[s]; sb = sm[s]; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                int ko = __shfl_xor_sync(FULL, kb, off);
                float so = __shfl_xor_sync(FULL, sb, off);
                if (ko > kb) { kb = ko; sb = so; }
            }
            float tau = (sb - 1.0f) / (float)kb;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                int j = lane + 32 * s;
                if (j < d) orow[j] = fmaxf(v[s] - tau, 0.0f);
            }
        }
        ''', 'sparsemax_warp')
  kernel = _SPARSEMAX_KERNEL

  class FastSparsemax(torch.nn.Module):
    def __init__(self, orig):
      super().__init__()
      self.orig = orig

    @torch.compiler.disable
    def forward(self, x):
      n, d = x.shape
      if d > 128:
        return self.orig(x)
      x32 = x.float().contiguous()
      out = torch.empty_like(x32)
      threads = 128
      blocks = (n * 32 + threads - 1) // threads
      kernel((blocks,), (threads,),
             (cp.from_dlpack(x32), cp.from_dlpack(out), cp.int64(n), cp.int32(d)))
      return out.to(x.dtype)

  return FastSparsemax


class TorchPredictor:
  def __init__(self, network, chunk_rows=1 << 20, fast=False, compile_net=False, torch_profile=False, plain=False):
    import torch
    self.torch = torch
    self.torch_profile = torch_profile
    self.network = network.to('cuda').eval()
    for m in self.network.modules():
      for k, v in list(vars(m).items()):
        if isinstance(v, torch.Tensor) and v.device.type != 'cuda':
          setattr(m, k, v.to('cuda'))
    self.chunk_rows = chunk_rows
    self.fast = fast
    for parent in ([] if plain else list(self.network.modules())):
      for name, child in list(parent.named_children()):
        if hasattr(child, 'virtual_batch_size') and isinstance(getattr(child, 'bn', None), torch.nn.BatchNorm1d):
          setattr(parent, name, child.bn)
        elif type(child).__name__ == 'Sparsemax' and getattr(child, 'dim', -1) in (-1, 1):
          setattr(parent, name, _make_fast_sparsemax(torch)(child))
        elif type(child).__name__ == 'EmbeddingGenerator':
          fast_emb = _make_fast_binary_embedder(torch, child)
          if fast_emb is not None:
            setattr(parent, name, fast_emb)
    for m in self.network.modules():
      if hasattr(m, 'virtual_batch_size'):
        m.virtual_batch_size = chunk_rows
    if fast:
      torch.backends.cuda.matmul.allow_tf32 = True
      torch.backends.cudnn.allow_tf32 = True
    self.forward = torch.compile(self.network, dynamic=True) if compile_net else self.network

  def predict_proba(self, rows_2d):
    # noinspection PyPackageRequirements
    import cupy as cp
    torch = self.torch
    rows_2d = cp.ascontiguousarray(rows_2d, dtype=cp.float32)
    out = cp.empty((rows_2d.shape[0], 2), dtype=cp.float32)
    if self.torch_profile:
      self.torch_profile = False
      self._profile(torch.from_dlpack(rows_2d[:self.chunk_rows]))
    with torch.inference_mode(), torch.device('cuda'), torch.autocast('cuda', dtype=torch.float16, enabled=self.fast):
      for s in range(0, rows_2d.shape[0], self.chunk_rows):
        x = torch.from_dlpack(rows_2d[s:s + self.chunk_rows])
        logits = self.forward(x)
        if isinstance(logits, tuple):
          logits = logits[0]
        p = torch.nn.functional.softmax(logits.float(), dim=1).contiguous()
        out[s:s + p.shape[0]] = cp.from_dlpack(p)
    torch.cuda.synchronize()
    return out

  def _profile(self, x):
    torch = self.torch
    from torch.profiler import profile, ProfilerActivity
    with torch.inference_mode(), torch.device('cuda'), torch.autocast('cuda', dtype=torch.float16, enabled=self.fast):
      for _ in range(2):
        self.forward(x)
      torch.cuda.synchronize()
      with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        self.forward(x)
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by='cuda_time_total', row_limit=25))


def _dnn_network(torch, model):
  if model.norm_mean is None or model.norm_std is None:
    return model.network

  class Normalize(torch.nn.Module):
    def __init__(self):
      super().__init__()
      self.register_buffer('mean', torch.as_tensor(model.norm_mean, dtype=torch.float32))
      self.register_buffer('std', torch.as_tensor(model.norm_std, dtype=torch.float32))

    def forward(self, x):
      return (x - self.mean) / self.std

  return torch.nn.Sequential(Normalize(), model.network)


def load_predictor(model, model_type, tmp_dir, torch_opts=None):
  if model_type == 'tabnet':
    clf = model.classifier if hasattr(model, 'classifier') else model
    return TorchPredictor(clf.network, **(torch_opts or {}))
  if model_type == 'dnn':
    import torch
    return TorchPredictor(_dnn_network(torch, model), **(torch_opts or {}))
  model_path, fil_type = export_model_for_fil(model, model_type, tmp_dir)
  return load_fil(model_path, fil_type)


def compute_loss(fil, rows_2d, loss_funct, cp):
  cp.cuda.get_current_stream().synchronize()
  proba = cp.asarray(fil.predict_proba(rows_2d))
  if proba.ndim == 2 and proba.shape[1] == 1:
    proba = proba[:, 0]
  if proba.ndim == 1:
    proba = cp.stack([1.0 - proba, proba], axis=1)
  if loss_funct == '01':
    return (proba[:, 1] > 0.5).astype(cp.uint8)
  proba_h = cp.asnumpy(proba).astype(np.float64)
  if 'hinge' in loss_funct:
    p1 = np.clip(proba_h[:, 1], 1e-15, 1 - 1e-15)
    logits = np.log(p1 / (1.0 - p1))
    return cp.asarray(loss_hinge(logits, loss_type=loss_funct, target=0, dtype=SOGAR_LOSS_OUTPUT_DTYPE))
  return cp.asarray(loss_proba(proba_h, loss_type=loss_funct, target=0, dtype=SOGAR_LOSS_OUTPUT_DTYPE))


TORCH_BYTES_PER_ROW = 4096


def pick_batch_size(n_actions, n_features, k_max, n_single, reserve_bytes=0) -> tuple[int, int]:
  # noinspection PyPackageRequirements
  import cupy as cp
  free_bytes, _ = cp.cuda.runtime.memGetInfo()
  free_bytes = max(0, free_bytes - reserve_bytes)
  per_instance = (
          2 * n_actions * n_features * 4
          + 2 * n_actions * k_max * 8
          + n_single * 16
          + n_actions * (2 * 4 + 8 + 2 * SOGAR_RECORD_SIZE)
  )
  return max(1, int(free_bytes * SOGAR_GPU_MEM_FRACTION // per_instance)), free_bytes


def compare_caches(path_a, path_b, chunk=50_000_000):
  rec = SOGAR_RECORD_DTYPE
  with open(path_a, 'rb') as fa, open(path_b, 'rb') as fb:
    ha = struct.unpack('ii', fa.read(8))
    hb = struct.unpack('ii', fb.read(8))
  if ha != hb:
    print(f"   Compare: header mismatch {ha} vs {hb}")
    return
  total = ha[0] * ha[1]
  expected = 8 + total * rec.itemsize
  for p in (path_a, path_b):
    size = os.path.getsize(p)
    if size != expected:
      print(f"   Compare: {p} is {size:,} bytes, expected {expected:,} (incomplete/interrupted file?)")
      return
  a = np.memmap(path_a, dtype=rec, mode='r', offset=8, shape=(total,))
  b = np.memmap(path_b, dtype=rec, mode='r', offset=8, shape=(total,))
  cost_exact = 0
  max_diff = 0.0
  loss_mismatch = 0
  for s in range(0, total, chunk):
    e = min(s + chunk, total)
    ca, cb = a['c'][s:e], b['c'][s:e]
    cost_exact += int(np.count_nonzero(ca == cb))
    max_diff = max(max_diff, float(np.max(np.abs(ca.astype(np.float64) - cb))))
    loss_mismatch += int(np.count_nonzero(a['l'][s:e] != b['l'][s:e]))
  print(f"   Compare vs {path_b}:")
  print(f"     cost exact match: {cost_exact / total * 100:.4f}%  max |diff|: {max_diff:.3e}")
  print(f"     loss mismatches : {loss_mismatch:,} / {total:,} ({loss_mismatch / total * 100:.6f}%)")


# An entry of the packed GPU cache holds a 15-bit index into the cost table and the flip bit
GPU_CACHE_MAX_PACKED_COSTS = 1 << 15


class GpuCache:
  # Cost-prediction cache kept on the GPU for cstreed's recourse-gpu, instead of prediction_cache.bin.
  # Row-major [n_instances x n_actions], train rows first. packed: uint16 per entry, the rank of its cost in the sorted
  # `table` (float32, by value then bit pattern, as recourse_gpu.cu's pack_cache) | 0x8000 when the entry flips;
  # cost/flip (float32/uint8) instead when the cache could not be packed (`reason`).
  def __init__(self, n_instances, n_actions, packed=None, table=None, cost=None, flip=None, reason=None):
    self.n_instances = n_instances
    self.n_actions = n_actions
    self.packed = packed
    self.table = table
    self.cost = cost
    self.flip = flip
    self.reason = reason

  @property
  def nbytes(self) -> int:
    return self.packed.nbytes if self.packed is not None else self.cost.nbytes + self.flip.nbytes

  def describe(self):
    if self.packed is not None:
      return f"packed, {len(self.table):,} distinct costs, {self.nbytes / (1 << 20):.1f} MB"
    return f"not packed ({self.reason}), {self.nbytes / (1 << 20):.1f} MB"

  def to_host(self, chunk_rows=4096):
    # cost (float32) and flip (uint8) host arrays [n_instances x n_actions], for the CPU task (cstreed costs/flips);
    # decoded on the GPU a chunk of rows at a time
    # noinspection PyPackageRequirements
    import cupy as cp
    cost = np.empty((self.n_instances, self.n_actions), dtype=np.float32)
    flip = np.empty((self.n_instances, self.n_actions), dtype=np.uint8)
    table = cp.asarray(self.table) if self.packed is not None else None
    for r0 in range(0, self.n_instances, chunk_rows):
      r1 = min(r0 + chunk_rows, self.n_instances)
      lo, hi = r0 * self.n_actions, r1 * self.n_actions
      if self.packed is not None and table is not None:  # set together; both tested for the type checker
        p = self.packed[lo:hi]
        cost[r0:r1] = cp.asnumpy(table[p & 0x7FFF]).reshape(r1 - r0, self.n_actions)
        flip[r0:r1] = cp.asnumpy((p >> 15).astype(cp.uint8)).reshape(r1 - r0, self.n_actions)
      else:
        cost[r0:r1] = cp.asnumpy(self.cost[lo:hi]).reshape(r1 - r0, self.n_actions)
        flip[r0:r1] = cp.asnumpy(self.flip[lo:hi]).reshape(r1 - r0, self.n_actions)
    return cost, flip

  def to_cstreed(self):
    # the gpu_cache argument of cstreed.solve_recourse
    return {
      'n_instances': self.n_instances,
      'n_actions': self.n_actions,
      'packed_ptr': self.packed.data.ptr if self.packed is not None else 0,
      'cost_ptr': self.cost.data.ptr if self.cost is not None else 0,
      'flip_ptr': self.flip.data.ptr if self.flip is not None else 0,
      'table': self.table if self.table is not None else np.empty(0, dtype=np.float32),
    }


class GpuCacheBuilder:
  # Packs each batch as soon as it is computed. An entry first holds a provisional id (the order in which its cost's bit
  # pattern was first seen) and the flip bit; finish() renumbers the ids in place to ranks in the sorted table.
  # Switches to a float cache when a flip is above 1 or there are more distinct costs than a 15-bit index holds.
  def __init__(self, cp, n_instances, n_actions):
    self.cp = cp
    self.n_instances = n_instances
    self.n_actions = n_actions
    self.packed = cp.empty(n_instances * n_actions, dtype=cp.uint16)
    self.keys = cp.empty(0, dtype=cp.uint32)         # provisional table: cost bit patterns by first appearance
    self.sorted_keys = cp.empty(0, dtype=cp.uint32)  # the same keys sorted, for the lookup
    self.sorted_ids = cp.empty(0, dtype=cp.uint16)   # provisional id of each sorted key
    self.cost = self.flip = None
    self.reason = None
    self.pack_kernel = cp.ElementwiseKernel(
      'uint16 id, uint8 flip', 'uint16 packed', 'packed = (unsigned short)(id | (flip ? 0x8000 : 0))',
      'sogar_pack_cache')
    self.unpack_kernel = cp.ElementwiseKernel(
      'uint16 packed, raw float32 table', 'float32 cost, uint8 flip',
      'cost = table[packed & 0x7FFF]; flip = (unsigned char)(packed >> 15)', 'sogar_unpack_cache')
    self.remap_kernel = cp.ElementwiseKernel(
      'raw uint16 rank', 'uint16 packed', 'packed = (unsigned short)(rank[packed & 0x7FFF] | (packed & 0x8000))',
      'sogar_remap_cache')

  def lookup(self, keys):
    pos = self.cp.searchsorted(self.sorted_keys, keys)
    return self.cp.minimum(pos, self.sorted_keys.size - 1, out=pos)

  def add(self, row0, cost, flip):
    # cost (float32) and flip (uint8): the flat entries of the instances from row0 on
    cp = self.cp
    lo = row0 * self.n_actions
    hi = lo + cost.size
    if self.cost is None and int(flip.max()) > 1:
      self.to_float(lo, 'flip values above 1')
    if self.cost is None:
      keys = cost.view(cp.uint32)
      pos = self.lookup(keys) if self.sorted_keys.size else None
      missing = self.sorted_keys[pos] != keys if pos is not None else cp.ones(keys.size, dtype=cp.bool_)
      if bool(missing.any()):
        new_keys = cp.unique(keys[missing])
        if self.keys.size + new_keys.size > GPU_CACHE_MAX_PACKED_COSTS:
          self.to_float(lo, f'more than {GPU_CACHE_MAX_PACKED_COSTS} distinct costs')
        else:
          self.keys = cp.concatenate([self.keys, new_keys])
          order = cp.argsort(self.keys)
          self.sorted_keys = self.keys[order]
          self.sorted_ids = order.astype(cp.uint16)
          pos = self.lookup(keys)
      if self.cost is None:
        self.pack_kernel(self.sorted_ids[pos], flip, self.packed[lo:hi])
        return
    self.cost[lo:hi] = cost
    self.flip[lo:hi] = flip

  def to_float(self, done, reason):
    # decode the entries packed so far with the provisional table, then keep cost + flip
    cp = self.cp
    total = self.n_instances * self.n_actions
    self.cost = cp.empty(total, dtype=cp.float32)
    self.flip = cp.empty(total, dtype=cp.uint8)
    if done:
      self.unpack_kernel(self.packed[:done], self.keys.view(cp.float32), self.cost[:done], self.flip[:done])
    self.packed = None
    self.reason = reason
    print(f"\n   GPU cache: not packed ({reason})")

  def finish(self):
    cp = self.cp
    if self.cost is not None:
      return GpuCache(self.n_instances, self.n_actions, cost=self.cost, flip=self.flip, reason=self.reason)
    keys = cp.asnumpy(self.keys)
    values = keys.view(np.float32)
    order = np.lexsort((keys, values))  # by value, then bit pattern (+0.0 before -0.0), as pack_cache sorts
    rank = np.empty(keys.size, dtype=np.uint16)
    rank[order] = np.arange(keys.size, dtype=np.uint16)
    self.remap_kernel(cp.asarray(rank), self.packed)
    return GpuCache(self.n_instances, self.n_actions, packed=self.packed, table=values[order].copy())


def generate_cost_prediction_cache_gpu(dataset_name, model_type, fold, loss, cost, batch_size=0, compare=None,
                                       profile=False, torch_opts=None, model=None, keep_on_gpu=False, progress=None):
  # model: an already fitted in-memory model (e.g. straight from training, still on the GPU);
  # when None the fold's saved trained_model.* file is loaded instead
  # keep_on_gpu: return a GpuCache (packed on the GPU as it is built) for cstreed instead of writing prediction_cache.bin
  # progress: called with the fraction of instances done (0..1) after each batch, e.g. for a console progress line
  # noinspection PyPackageRequirements
  import cupy as cp
  if model_type in ('lightgbm', 'xgboost'):
    # noinspection PyPackageRequirements
    import cuml
    cuml.set_global_output_type('cupy')
    # Importing cuml points CuPy at RMM, whose default resource has no pool: every temporary array of the batch loop is
    # a cudaMalloc + cudaFree, and each cudaFree waits for the whole GPU (~5,850 of each per adult fold, the GPU idle
    # 2.5 s). CuPy's own pool back (as before cuml's import); sogar.py's free_gpu() empties it after the cache. Adult
    # lightgbm fold 1 on the RTX 4090: 10.2 -> 7.6 s, cache bit-identical (2026-11-10). SOGAR_CUPY_POOL=0: RMM's allocator
    if os.environ.get('SOGAR_CUPY_POOL', '1') != '0':
      cp.cuda.set_allocator(cp.get_default_memory_pool().malloc)
  warnings.filterwarnings('ignore', category=UserWarning)

  sogar_dir = os.path.join(os.path.dirname(str(__file__)), '..', 'results', 'sogar')
  dataset_dir = os.path.join(sogar_dir, dataset_name)
  fold_dir = os.path.join(dataset_dir, model_type, f'f{fold}')
  actions_file = os.path.join(dataset_dir, 'actions.json')
  concatenated_file = os.path.join(fold_dir, 'concatenated_instances.csv')
  model_file = os.path.join(fold_dir, NATIVE_MODEL_FILES[model_type])
  if not os.path.exists(model_file) and os.path.exists(os.path.join(fold_dir, 'trained_model.pkl')):
    model_file = os.path.join(fold_dir, 'trained_model.pkl')
  native_fil_type = NATIVE_FIL_TYPES.get(os.path.basename(model_file)) if model is None else None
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
      cp.cuda.get_current_stream().synchronize()
    return time.perf_counter()

  timings = {k: 0.0 for k in
       ['1_load', '2a_cdf', '2b_tables', '3_plan', '4_fil', '5_upload', '6a_fill', '6b_scatter', '7_costs', '8_predict',
        '9_pack', '10_copy_back', '10_write', '10_write_wait']}
  t0 = time.time()
  ts = tick()
  actions = load_actions(actions_file)
  x_df = load_concatenated_instances(concatenated_file)
  x64 = x_df.values.astype(np.float64)
  n_inst, n_features = x64.shape
  n_actions = len(actions)
  n_single = next((i for i, a in enumerate(actions) if a['type'] == 'combination'), n_actions)
  singles = actions[:n_single]
  if model is None and not native_fil_type:
    model = load_trained_model(model_file)
  timings['1_load'] = tick() - ts
  print(f"   Instances: {n_inst:,}  Features: {n_features}  Actions: {n_actions:,} ({n_single:,} single)")
  print(f"   Entries: {n_inst * n_actions:,}  "
        f"Cache size: {float(n_inst * n_actions * SOGAR_RECORD_SIZE / (1 << 30)):.2f} GB")

  ts = tick()
  cdf = CDF(dataset_name, model_type, fold)
  timings['2a_cdf'] = tick() - ts
  ts = tick()
  tables = build_single_tables(x64, singles, cdf, cost)
  timings['2b_tables'] = tick() - ts
  ts = tick()
  comp_mat, e_action, e_single, e_local = build_action_plan(actions, n_single, tables['cols'], tables['val_stride'],
                                                            n_features)
  timings['3_plan'] = tick() - ts

  ts = tick()
  if native_fil_type:
    fil = load_fil(model_file, native_fil_type)
  else:
    tmp_dir = tempfile.TemporaryDirectory()
    try:
      fil = load_predictor(model, model_type, tmp_dir.name, torch_opts)
    finally:
      tmp_dir.cleanup()
  timings['4_fil'] = tick() - ts

  ts = tick()
  x_g = cp.asarray(x64.astype(np.float32))
  inv_g = cp.asarray(tables['inv'])
  vals_g = cp.asarray(tables['vals'])
  tcols_g = cp.asarray(tables['tcols'])
  costs_g = cp.asarray(tables['costs'])
  cost_off_g = cp.asarray(tables['cost_offset'].astype(np.int32))
  comp_g = cp.asarray(comp_mat)
  ea_g = cp.asarray(e_action.astype(np.int32))
  es_g = cp.asarray(e_single.astype(np.int32))
  ebase_g = cp.asarray((tables['val_offset'][e_single] + e_local).astype(np.int64))
  estride_g = cp.asarray(tables['val_stride'][e_single].astype(np.int32))
  k_max = comp_mat.shape[1]
  timings['5_upload'] = tick() - ts

  # allocated before the batch size is picked, so the free GPU memory accounts for it
  builder = GpuCacheBuilder(cp, n_inst, n_actions) if keep_on_gpu else None
  if batch_size <= 0:
    reserve = (torch_opts or {}).get('chunk_rows', 1 << 20) * TORCH_BYTES_PER_ROW if model_type in ('tabnet',
                                                                                                    'dnn') else 0
    batch_size, free_bytes = pick_batch_size(n_actions, n_features, k_max, n_single, reserve)
    print(
      f"   GPU free: {free_bytes / (1 << 30):.1f} GB -> batch {batch_size} instances ({batch_size * n_actions:,} rows)")
  batch_size = min(batch_size, n_inst)

  # noinspection PyPackageRequirements
  import cupyx
  rows_buf = cp.empty((batch_size, n_actions, n_features), dtype=cp.float32)
  max_rows = batch_size * n_actions
  out_dev, out_host = [], []  # the file path's record buffers (device, pinned host); the GPU cache uses none
  if builder is None:
    out_dev = [cp.empty((max_rows, SOGAR_RECORD_SIZE), dtype=cp.uint8) for _ in range(2)]
    out_host = [cupyx.empty_pinned((max_rows, SOGAR_RECORD_SIZE), dtype=np.uint8) for _ in range(2)]
  copy_stream = cp.cuda.Stream(non_blocking=True)
  copy_done = [cp.cuda.Event(), cp.cuda.Event()]
  write_fut: list[Future | None] = [None, None]
  slot_rows = [0, 0]

  def timed_write(fh, data):
    tw0 = time.perf_counter()
    fh.write(data)
    return time.perf_counter() - tw0

  # stats_pos = 0
  # stats_zero_cost = 0
  # written = 0
  with contextlib.ExitStack() as stack:
    if builder is None:
      f_out = stack.enter_context(open(output_file, 'wb'))
      writer = stack.enter_context(ThreadPoolExecutor(max_workers=1))
      f_out.write(struct.pack('ii', n_inst, n_actions))
    prev_slot = None
    for i_batch, b0 in enumerate(range(0, n_inst, batch_size)):
      b1 = min(b0 + batch_size, n_inst)
      nb = b1 - b0

      ts = tick()
      base = x_g[b0:b1]
      rows = rows_buf[:nb]
      fill_rows(cp, rows, base, n_actions, n_features)
      t1 = tick()
      timings['6a_fill'] += t1 - ts
      ts = t1
      inv_b = cp.ascontiguousarray(inv_g[b0:b1])
      scatter_rows(cp, rows, ea_g, es_g, ebase_g, estride_g, inv_b, vals_g, tcols_g, n_actions, n_features, n_single)
      t1 = tick()
      timings['6b_scatter'] += t1 - ts
      ts = t1

      single_cost = costs_g[cost_off_g[None, :] + inv_b]
      single_cost = cp.concatenate([single_cost, cp.zeros((nb, 1), dtype=cp.float64)], axis=1)
      comp_cost = single_cost[:, comp_g]
      if cost == 'MPS':
        act_cost = cp.maximum(comp_cost.max(axis=2), 0.0)
      else:
        act_cost = comp_cost.sum(axis=2)
      del comp_cost, single_cost
      t1 = tick()
      timings['7_costs'] += t1 - ts
      ts = t1

      loss_arr = compute_loss(fil, rows.reshape(nb * n_actions, n_features), loss, cp)
      del rows
      t1 = tick()
      timings['8_predict'] += t1 - ts
      ts = t1

      if builder is not None:
        builder.add(b0, act_cost.astype(cp.float32).reshape(-1), loss_arr.astype(cp.uint8, copy=False).reshape(-1))
        del act_cost, loss_arr
        timings['9_pack'] += tick() - ts
        print(f"\r   Progress: {b1 / n_inst * 100:3.0f}%", end='', flush=True)
        if progress is not None:
          progress(b1 / n_inst)
        continue

      slot = i_batch % 2
      n_rows = nb * n_actions
      cost_out = act_cost.astype(SOGAR_COST_OUTPUT_DTYPE).reshape(-1)
      out = out_dev[slot][:n_rows]
      out[:, :SOGAR_COST_BYTES] = cost_out.view(cp.uint8).reshape(-1, SOGAR_COST_BYTES)
      out[:, SOGAR_COST_BYTES:] = loss_arr.astype(SOGAR_LOSS_OUTPUT_DTYPE).reshape(-1).view(cp.uint8).reshape(-1,
                                                                                                              SOGAR_LOSS_BYTES)
      # stats_pos += int(cp.count_nonzero(loss_arr))
      # stats_zero_cost += int(cp.count_nonzero(cost_out == 0))
      del cost_out, act_cost, loss_arr
      t1 = tick()
      timings['9_pack'] += t1 - ts
      ts = t1

      fut = write_fut[slot]
      if fut is not None:
        timings['10_write'] += fut.result()
        write_fut[slot] = None
      timings['10_write_wait'] += time.perf_counter() - ts
      packed = cp.cuda.Event()
      packed.record(cp.cuda.get_current_stream())
      copy_stream.wait_event(packed)
      out.get(stream=copy_stream, out=out_host[slot][:n_rows], blocking=False)
      copy_done[slot] = cp.cuda.Event()
      copy_done[slot].record(copy_stream)
      slot_rows[slot] = n_rows

      if prev_slot is not None:
        ts = time.perf_counter()
        copy_done[prev_slot].synchronize()
        timings['10_copy_back'] += time.perf_counter() - ts
        write_fut[prev_slot] = writer.submit(timed_write, f_out, out_host[prev_slot][:slot_rows[prev_slot]])
      prev_slot = slot

      # written += nb * n_actions
      print(f"\r   Progress: {b1 / n_inst * 100:3.0f}%", end='', flush=True)
      if progress is not None:
        progress(b1 / n_inst)
    print()
    if prev_slot is not None:
      ts = time.perf_counter()
      copy_done[prev_slot].synchronize()
      timings['10_copy_back'] += time.perf_counter() - ts
      write_fut[prev_slot] = writer.submit(timed_write, f_out, out_host[prev_slot][:slot_rows[prev_slot]])
    ts = time.perf_counter()
    for fut in write_fut:
      if fut is not None:
        timings['10_write'] += fut.result()
    timings['10_write_wait'] += time.perf_counter() - ts

  gpu_cache = None
  if builder is not None:
    ts = tick()
    gpu_cache = builder.finish()
    cp.cuda.Device().synchronize()
    timings['9_pack'] += tick() - ts
  total = time.time() - t0
  # print(f"   positive: {stats_pos:,}  zero-cost: {stats_zero_cost:,}")
  if profile:
    print("   Timing (s):")
    for k, v in timings.items():
      note = '  (background thread, overlaps GPU)' if k == '10_write' else ''
      print(f"     {k:<14} {v:8.2f}{note}")
  # print(f"  * {written:,} entries in {total:.1f}s -> {output_file}")
  if gpu_cache is not None:
    print(f"  * kept on the GPU in {total:.1f}s: {gpu_cache.describe()}")
    return gpu_cache
  print(f"  * written in {total:.1f}s -> {output_file}")

  if compare:
    compare_path = compare if os.path.isabs(compare) or os.path.exists(compare) else os.path.join(fold_dir, compare)
    compare_caches(output_file, compare_path)
  return output_file


def main():
  parser = argparse.ArgumentParser(description='Generate cost prediction cache on GPU (cuML FIL)')
  parser.add_argument('dataset', help='Dataset name (e.g., attrition)')
  parser.add_argument('--model', default='lightgbm', choices=['lightgbm', 'xgboost', 'tabnet', 'dnn'],
                      help='Model type (default: lightgbm)')
  parser.add_argument('--fold', type=int, choices=list(range(1, 11)), default=1, help='Fold number (default: 1)')
  parser.add_argument('--loss', default='01', choices=['01', 'proba', 'hinge', 'logloss'],
                      help='loss function (default: 01)')
  parser.add_argument('--cost', default='MPS', help='cost method (default: MPS)')
  parser.add_argument('--batch', type=int, default=0, help='instances per GPU batch (0 = auto from free VRAM)')
  parser.add_argument('--compare', default=None,
                      help='existing cache file to compare against (e.g. CPU prediction_cache.bin)')
  parser.add_argument('--profile', action='store_true', help='synchronize GPU at each step and print per-step timing')
  parser.add_argument('--fast', action='store_true',
                      help='tabnet/dnn: fp16 autocast + TF32 (faster, may flip a few p~0.5 losses)')
  parser.add_argument('--compile', action='store_true', help='tabnet/dnn: torch.compile the network')
  parser.add_argument('--torch-plain', action='store_true',
                      help='tabnet: original pytorch_tabnet modules (reference for correctness)')
  parser.add_argument('--torch-profile', action='store_true',
                      help='tabnet/dnn: print torch profiler table for one chunk')
  parser.add_argument('--torch-chunk', type=int, default=1 << 20, help='tabnet/dnn: rows per forward pass')
  args = parser.parse_args()

  cache_file = generate_cost_prediction_cache_gpu(
    dataset_name=args.dataset,
    model_type=args.model,
    fold=args.fold,
    loss=args.loss,
    cost=args.cost,
    batch_size=args.batch,
    compare=args.compare,
    profile=args.profile,
    torch_opts={'chunk_rows': args.torch_chunk, 'fast': args.fast, 'compile_net': args.compile,
                'torch_profile': args.torch_profile, 'plain': args.torch_plain},
  )
  sys.exit(0 if cache_file else 1)


if __name__ == '__main__':
  main()
