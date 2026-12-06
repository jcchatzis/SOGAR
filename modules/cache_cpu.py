import os
import sys
import copy
import time
import pickle
import struct
import argparse
import contextlib
import warnings
from concurrent.futures import Future, ThreadPoolExecutor

import numba
import numpy as np
from numba import njit, prange
from threadpoolctl import threadpool_limits

import util_gpu
from cache import (GPU_CACHE_MAX_PACKED_COSTS, NATIVE_MODEL_FILES, SOGAR_RECORD_DTYPE, SOGAR_RECORD_SIZE, _dnn_network,
                   build_action_plan, build_single_tables, compare_caches, load_actions, load_concatenated_instances)
from util_gpu import CDF, DNNClassifier, loss_hinge, loss_proba

# CPU version of cache.py: the same tables, rows, costs and packed layout, built with all cores and no CUDA
SOGAR_CPU_MEM_FRACTION = 0.25         # of the available RAM, for one batch
SOGAR_CPU_MAX_BATCH_BYTES = 4 << 30
# tabnet/dnn: rows per forward pass and threads per pass; more threads per pass run slower (measured on 32 threads),
# so the passes run on threads // TORCH_CPU_OP_THREADS workers. The probabilities depend on these two (float rounding),
# not on the number of workers.
TORCH_CPU_CHUNK_ROWS = 8192
TORCH_CPU_OP_THREADS = 8


def logical_cpus():
  return len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1


def physical_cores():
  # cores (not SMT threads) among the CPUs this process may run on; the logical count when the topology is unknown
  if hasattr(os, 'sched_getaffinity'):
    cores = set()
    for cpu in os.sched_getaffinity(0):
      topo = f'/sys/devices/system/cpu/cpu{cpu}/topology/'
      for name in ('core_cpus_list', 'thread_siblings_list'):
        try:
          with open(topo + name) as f:
            cores.add(f.read().strip())
          break
        except OSError:
          continue
      else:
        return logical_cpus()
    return len(cores)
  if sys.platform == 'darwin':
    try:
      import subprocess
      return int(subprocess.run(['sysctl', '-n', 'hw.physicalcpu'], capture_output=True, text=True).stdout)
    except (OSError, ValueError):
      pass
  return logical_cpus()


def cpu_threads(threads=0):
  # 0: every logical CPU (SMT threads too: tree prediction runs ~25% faster on 32 threads than on the 24 cores of an
  # i9-14900KS, torch the same); 'cores': one thread per physical core; n > 0: n threads
  if int(threads) > 0:
    return int(threads)
  return logical_cpus()


def available_ram():
  try:
    with open('/proc/meminfo') as f:
      for line in f:
        if line.startswith('MemAvailable:'):
          return int(line.split()[1]) * 1024
  except OSError:
    pass
  try:
    return os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
  except (ValueError, OSError):
    pass
  # macOS (no /proc, no SC_AVPHYS_PAGES): the free, inactive and speculative pages vm_stat reports
  try:
    import re
    import subprocess
    out = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout
    page = re.search(r'page size of (\d+) bytes', out)
    pages = re.findall(r'^Pages (?:free|inactive|speculative):\s+(\d+)\.', out, re.MULTILINE)
    if page and pages:
      return int(page.group(1)) * sum(int(p) for p in pages)
  except (OSError, ValueError):
    pass
  return os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') // 2


@njit(parallel=True, cache=True)
def _rows_and_costs(x32, inv, b0, nb, act_ptr, es, ebase, estride, vals, tcols, comp, costs, cost_off, n_single, mps,
                    rows, act_cost):
  # one row per (instance, action), as cache.py's fill_rows + scatter_rows, and its cost as cache.py's step 7
  n_actions = act_ptr.size - 1
  n_features = x32.shape[1]
  k_max = comp.shape[1]
  for t in prange(nb * n_actions):
    b = t // n_actions
    a = t - b * n_actions
    i = b0 + b
    for f in range(n_features):
      rows[t, f] = x32[i, f]
    for e in range(act_ptr[a], act_ptr[a + 1]):
      src = ebase[e] + inv[i, es[e]] * estride[e]
      col = tcols[src]
      if col >= 0:
        rows[t, col] = vals[src]
    if mps:
      # max over the components and the zero padding, then max with 0 (NaN propagates, as cp.max)
      m = -np.inf
      has_nan = False
      for k in range(k_max):
        j = comp[a, k]
        v = 0.0 if j == n_single else costs[cost_off[j] + inv[i, j]]
        if np.isnan(v):
          has_nan = True
        elif v > m:
          m = v
      c = np.nan if has_nan else max(m, 0.0)
    else:
      c = 0.0
      for k in range(k_max):
        j = comp[a, k]
        c += 0.0 if j == n_single else costs[cost_off[j] + inv[i, j]]
    act_cost[t] = np.float32(c)


@njit(parallel=True, cache=True)
def _lookup(sorted_keys, keys, pos, missing):
  m = sorted_keys.size
  n_missing = 0
  for t in prange(keys.size):
    p = np.searchsorted(sorted_keys, keys[t]) if m else 0
    if p >= m:
      p = m - 1
    pos[t] = p
    miss = m == 0 or sorted_keys[p] != keys[t]
    missing[t] = miss
    if miss:
      n_missing += 1
  return n_missing


@njit(parallel=True, cache=True)
def _pack(sorted_ids, pos, flip, packed):
  for t in prange(pos.size):
    packed[t] = sorted_ids[pos[t]] | (0x8000 if flip[t] else 0)


@njit(parallel=True, cache=True)
def _remap(rank, packed):
  for t in prange(packed.size):
    p = packed[t]
    packed[t] = rank[p & 0x7FFF] | (p & 0x8000)


@njit(parallel=True, cache=True)
def _unpack(packed, table, cost, flip):
  for t in prange(packed.size):
    p = packed[t]
    cost[t] = table[p & 0x7FFF]
    flip[t] = p >> 15


class CpuCache:
  # The layout of cache.GpuCache, in host memory: row-major [n_instances x n_actions], train rows first. packed: uint16
  # per entry, the rank of its cost in the sorted `table` (float32, by value then bit pattern) | 0x8000 when the entry
  # flips; cost/flip (float32/uint8) instead when the cache could not be packed (`reason`).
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

  def to_host(self):
    # cost (float32) and flip (uint8) arrays [n_instances x n_actions], for the CPU task (cstreed costs/flips)
    shape = (self.n_instances, self.n_actions)
    if self.packed is None:
      return self.cost.reshape(shape), self.flip.reshape(shape)
    cost = np.empty(shape, dtype=np.float32)
    flip = np.empty(shape, dtype=np.uint8)
    _unpack(self.packed, self.table, cost.reshape(-1), flip.reshape(-1))
    return cost, flip


class CpuCacheBuilder:
  # cache.GpuCacheBuilder on the CPU: an entry first holds a provisional id (the order in which its cost's bit pattern
  # was first seen) and the flip bit; finish() renumbers the ids in place to ranks in the sorted table. Switches to a
  # float cache when a flip is above 1 or there are more distinct costs than a 15-bit index holds.
  def __init__(self, n_instances, n_actions):
    self.n_instances = n_instances
    self.n_actions = n_actions
    self.packed = np.empty(n_instances * n_actions, dtype=np.uint16)
    self.keys = np.empty(0, dtype=np.uint32)         # provisional table: cost bit patterns by first appearance
    self.sorted_keys = np.empty(0, dtype=np.uint32)  # the same keys sorted, for the lookup
    self.sorted_ids = np.empty(0, dtype=np.uint16)   # provisional id of each sorted key
    self.cost = self.flip = None
    self.reason = None

  def add(self, row0, cost, flip):
    # cost (float32) and flip (uint8): the flat entries of the instances from row0 on
    lo = row0 * self.n_actions
    hi = lo + cost.size
    if self.cost is None and int(flip.max()) > 1:
      self.to_float(lo, 'flip values above 1')
    if self.cost is None:
      keys = cost.view(np.uint32)
      pos = np.empty(keys.size, dtype=np.int32)
      missing = np.empty(keys.size, dtype=np.bool_)
      if _lookup(self.sorted_keys, keys, pos, missing):
        new_keys = np.unique(keys[missing])
        if self.keys.size + new_keys.size > GPU_CACHE_MAX_PACKED_COSTS:
          self.to_float(lo, f'more than {GPU_CACHE_MAX_PACKED_COSTS} distinct costs')
        else:
          self.keys = np.concatenate([self.keys, new_keys])
          order = np.argsort(self.keys)
          self.sorted_keys = self.keys[order]
          self.sorted_ids = order.astype(np.uint16)
          _lookup(self.sorted_keys, keys, pos, missing)
      if self.cost is None:
        _pack(self.sorted_ids, pos, flip, self.packed[lo:hi])
        return
    self.cost[lo:hi] = cost
    self.flip[lo:hi] = flip

  def to_float(self, done, reason):
    # decode the entries packed so far with the provisional table, then keep cost + flip
    total = self.n_instances * self.n_actions
    self.cost = np.empty(total, dtype=np.float32)
    self.flip = np.empty(total, dtype=np.uint8)
    if done:
      _unpack(self.packed[:done], self.keys.view(np.float32), self.cost[:done], self.flip[:done])
    self.packed = None
    self.reason = reason
    print(f"\n   CPU cache: not packed ({reason})")

  def finish(self) -> CpuCache:
    if self.cost is not None:
      return CpuCache(self.n_instances, self.n_actions, cost=self.cost, flip=self.flip, reason=self.reason)
    keys = self.keys
    values = keys.view(np.float32)
    order = np.lexsort((keys, values))  # by value, then bit pattern (+0.0 before -0.0), as cache.py and pack_cache
    rank = np.empty(keys.size, dtype=np.uint16)
    rank[order] = np.arange(keys.size, dtype=np.uint16)
    _remap(rank, self.packed)
    return CpuCache(self.n_instances, self.n_actions, packed=self.packed, table=values[order].copy())


def load_trained_model_cpu(model_file):
  # cache.load_trained_model on the CPU (it puts tabnet and dnn on 'cuda')
  if model_file.endswith('.txt'):
    import lightgbm as lgb
    return lgb.Booster(model_file=model_file)
  if model_file.endswith('.json'):
    import xgboost as xgb
    return xgb.Booster(model_file=model_file)
  if model_file.endswith('.zip'):
    from pytorch_tabnet.tab_model import TabNetClassifier
    model = TabNetClassifier(device_name='cpu')
    with warnings.catch_warnings(record=False):
      warnings.simplefilter('ignore', FutureWarning)
      model.load_model(model_file)
    return model
  if model_file.endswith('.pt'):
    import torch
    ckpt = torch.load(model_file, map_location='cpu', weights_only=False)
    model = DNNClassifier(**ckpt['params'], device='cpu')
    model.set_normalization(ckpt['norm_mean'], ckpt['norm_std'])
    model.load_state_dict(ckpt['state_dict'])
    return model
  with open(model_file, 'rb') as f:
    return pickle.load(f)


class TorchCpuPredictor:
  # the network on the CPU in eval mode: the original pytorch_tabnet modules (cache.py's --torch-plain reference)
  def __init__(self, network, threads, chunk_rows=TORCH_CPU_CHUNK_ROWS, op_threads=TORCH_CPU_OP_THREADS):
    import torch
    self.torch = torch
    self.network = copy.deepcopy(network).to('cpu').eval()  # a copy: an in-memory model stays where it is
    for m in self.network.modules():
      for k, v in list(vars(m).items()):
        if isinstance(v, torch.Tensor) and v.device.type != 'cpu':
          setattr(m, k, v.to('cpu'))
      if hasattr(m, 'virtual_batch_size'):
        m.virtual_batch_size = chunk_rows  # ghost batch norm in eval mode: running stats, the chunking only costs time
    self.op_threads = max(1, min(op_threads, threads))
    self.workers = max(1, threads // self.op_threads)
    self.chunk_rows = chunk_rows

  def __call__(self, rows_2d):
    torch = self.torch
    out = np.empty((rows_2d.shape[0], 2), dtype=np.float32)

    def run(s):
      with torch.inference_mode():
        logits = self.network(torch.from_numpy(rows_2d[s:s + self.chunk_rows]))
        if isinstance(logits, tuple):
          logits = logits[0]
        p = torch.nn.functional.softmax(logits.float(), dim=1)
        out[s:s + p.shape[0]] = p.numpy()

    prev_threads = torch.get_num_threads()
    torch.set_num_threads(self.op_threads)  # the workers' passes take the global intra-op thread count
    try:
      with ThreadPoolExecutor(max_workers=self.workers) as pool:
        list(pool.map(run, range(0, rows_2d.shape[0], self.chunk_rows)))
    finally:
      torch.set_num_threads(prev_threads)
    return out


def load_predictor_cpu(model, model_type, threads, torch_chunk=TORCH_CPU_CHUNK_ROWS,
                       torch_threads=TORCH_CPU_OP_THREADS):
  # a function rows_2d (float32) -> class probabilities, all cores (util.py sets OMP_NUM_THREADS=1, so the thread
  # counts are passed explicitly; the caller also lifts the OpenMP limit around it)
  if model_type == 'lightgbm':
    booster = model.booster_ if hasattr(model, 'booster_') else model
    return lambda rows_2d: booster.predict(rows_2d, num_threads=threads)
  if model_type == 'xgboost':
    booster = (model.get_booster() if hasattr(model, 'get_booster') else model).copy()
    booster.set_param({'device': 'cpu', 'nthread': threads})
    return lambda rows_2d: booster.inplace_predict(rows_2d)
  if model_type == 'tabnet':
    clf = model.classifier if hasattr(model, 'classifier') else model
    return TorchCpuPredictor(clf.network, threads, torch_chunk, torch_threads)
  if model_type == 'dnn':
    import torch
    return TorchCpuPredictor(_dnn_network(torch, model), threads, torch_chunk, torch_threads)
  raise ValueError(f"Unknown model type: {model_type}")


def compute_loss_cpu(proba, loss_funct):
  # cache.compute_loss on the host; the probabilities are taken as float32, as cache.py's predictors return them
  proba = np.asarray(proba, dtype=np.float32)
  if proba.ndim == 2 and proba.shape[1] == 1:
    proba = proba[:, 0]
  if proba.ndim == 1:
    proba = np.stack([1.0 - proba, proba], axis=1)
  if loss_funct == '01':
    return np.greater(proba[:, 1], 0.5).astype(np.uint8)
  proba_h = proba.astype(np.float64)
  if 'hinge' in loss_funct:
    p1 = np.clip(proba_h[:, 1], 1e-15, 1 - 1e-15)
    logits = np.log(p1 / (1.0 - p1))
    return loss_hinge(logits, loss_type=loss_funct, target=0, dtype=np.uint8)
  return loss_proba(proba_h, loss_type=loss_funct, target=0, dtype=np.uint8)


def pick_batch_size_cpu(n_actions, n_features, reserve_bytes=0) -> tuple[int, int]:
  free_bytes = max(0, available_ram() - reserve_bytes)
  per_instance = n_actions * (
          n_features * 4    # rows
          + 4 + 8 + 2 * 4   # cost, predicted probabilities (float64), the float32 [p0, p1] pair
          + 1 + 4 + 1       # flip, lookup position, missing flag
          + SOGAR_RECORD_SIZE)
  budget = min(SOGAR_CPU_MAX_BATCH_BYTES, int(free_bytes * SOGAR_CPU_MEM_FRACTION))
  return max(1, budget // per_instance), free_bytes


def generate_cost_prediction_cache_cpu(dataset_name, model_type, fold, loss, cost, batch_size=0, compare=None,
                                       profile=False, model=None, keep_in_memory=False, threads=0,
                                       torch_chunk=TORCH_CPU_CHUNK_ROWS, torch_threads=TORCH_CPU_OP_THREADS,
                                       progress=None):
  # model: an already fitted in-memory model (e.g. straight from training); when None the fold's saved trained_model.*
  # file is loaded instead
  # keep_in_memory: return a CpuCache (packed as it is built) instead of writing prediction_cache.bin
  # progress: called with the fraction of instances done (0..1) after each batch, e.g. for a console progress line
  warnings.filterwarnings('ignore', category=UserWarning)
  threads = cpu_threads(threads)
  # noinspection PyUnresolvedReferences
  numba.set_num_threads(min(threads, numba.config.NUMBA_NUM_THREADS))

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

  timings = {k: 0.0 for k in
       ['1_load', '2a_cdf', '2b_tables', '3_plan', '4_model', '6_rows_costs', '8_predict', '9_pack', '10_write_wait']}
  t0 = time.time()
  ts = time.perf_counter()
  actions = load_actions(actions_file)
  x_df = load_concatenated_instances(concatenated_file)
  x64 = x_df.values.astype(np.float64)
  n_inst, n_features = x64.shape
  n_actions = len(actions)
  n_single = next((i for i, a in enumerate(actions) if a['type'] == 'combination'), n_actions)
  singles = actions[:n_single]
  if model is None:
    model = load_trained_model_cpu(model_file)
  timings['1_load'] = time.perf_counter() - ts
  print(f"   Instances: {n_inst:,}  Features: {n_features}  Actions: {n_actions:,} ({n_single:,} single)")
  print(f"   Entries: {n_inst * n_actions:,}  "
        f"Cache size: {float(n_inst * n_actions * SOGAR_RECORD_SIZE / (1 << 30)):.2f} GB")

  ts = time.perf_counter()
  with util_gpu.numpy_kde():  # the NumPy branch of util_gpu's KDE: CuPy can be installed without a usable GPU
    cdf = CDF(dataset_name, model_type, fold)
  timings['2a_cdf'] = time.perf_counter() - ts
  ts = time.perf_counter()
  tables = build_single_tables(x64, singles, cdf, cost)
  timings['2b_tables'] = time.perf_counter() - ts
  ts = time.perf_counter()
  comp_mat, e_action, e_single, e_local = build_action_plan(actions, n_single, tables['cols'], tables['val_stride'],
                                                            n_features)
  act_ptr = np.searchsorted(e_action, np.arange(n_actions + 1, dtype=np.int64)).astype(np.int64)  # e_action is sorted
  x32 = np.ascontiguousarray(x64.astype(np.float32))
  inv = np.ascontiguousarray(tables['inv'])
  es = e_single.astype(np.int32)
  ebase = (tables['val_offset'][e_single] + e_local).astype(np.int64)
  estride = tables['val_stride'][e_single].astype(np.int64)
  vals = tables['vals'].astype(np.float32, copy=False)
  tcols = tables['tcols'].astype(np.int32, copy=False)
  comp = np.ascontiguousarray(comp_mat)
  costs = tables['costs'].astype(np.float64, copy=False)
  cost_off = tables['cost_offset'].astype(np.int64)
  timings['3_plan'] = time.perf_counter() - ts

  ts = time.perf_counter()
  predict = load_predictor_cpu(model, model_type, threads, torch_chunk, torch_threads)
  timings['4_model'] = time.perf_counter() - ts

  # allocated before the batch size is picked, so the free RAM accounts for it (np.empty does not touch the pages)
  builder = CpuCacheBuilder(n_inst, n_actions) if keep_in_memory else None
  if batch_size <= 0:
    batch_size, free_bytes = pick_batch_size_cpu(n_actions, n_features, builder.packed.nbytes if builder else 0)
    print(f"   RAM free: {free_bytes / (1 << 30):.1f} GB -> batch {batch_size} instances "
          f"({batch_size * n_actions:,} rows), {threads} threads")
  batch_size = min(batch_size, n_inst)
  rows_buf = np.empty((batch_size * n_actions, n_features), dtype=np.float32)
  cost_buf = np.empty(batch_size * n_actions, dtype=np.float32)
  mps = cost == 'MPS'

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
      n_rows = (b1 - b0) * n_actions

      ts = time.perf_counter()
      rows = rows_buf[:n_rows]
      act_cost = cost_buf[:n_rows]
      _rows_and_costs(x32, inv, b0, b1 - b0, act_ptr, es, ebase, estride, vals, tcols, comp, costs, cost_off, n_single,
                      mps, rows, act_cost)
      t1 = time.perf_counter()
      timings['6_rows_costs'] += t1 - ts
      ts = t1

      # XGBoost ignores nthread above the OpenMP limit, which OMP_NUM_THREADS=1 (util.py) sets to 1
      with threadpool_limits(limits=threads, user_api='openmp'):
        proba = predict(rows)
      loss_arr = compute_loss_cpu(proba, loss)
      del proba
      t1 = time.perf_counter()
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

  cpu_cache = None
  if builder is not None:
    ts = time.perf_counter()
    cpu_cache = builder.finish()
    timings['9_pack'] += time.perf_counter() - ts
  total = time.time() - t0
  if profile:
    print("   Timing (s):")
    for k, v in timings.items():
      print(f"     {k:<14} {v:8.2f}")
    if builder is None:
      print(f"     {'10_write':<14} {write_time:8.2f}  (background thread, overlaps the batches)")
  if cpu_cache is not None:
    print(f"  * kept in memory in {total:.1f}s: {cpu_cache.describe()}")
    return cpu_cache
  print(f"  * written in {total:.1f}s -> {output_file}")

  if compare:
    compare_path = compare if os.path.isabs(compare) or os.path.exists(compare) else os.path.join(fold_dir, compare)
    compare_caches(output_file, compare_path)
  return output_file


def main():
  parser = argparse.ArgumentParser(description='Generate cost prediction cache on the CPU (all cores, no CUDA)')
  parser.add_argument('dataset', help='Dataset name (e.g., attrition)')
  parser.add_argument('--model', default='lightgbm', choices=['lightgbm', 'xgboost', 'tabnet', 'dnn'],
                      help='Model type (default: lightgbm)')
  parser.add_argument('--fold', type=int, choices=list(range(1, 11)), default=1, help='Fold number (default: 1)')
  parser.add_argument('--loss', default='01', choices=['01', 'proba', 'hinge', 'logloss'],
                      help='loss function (default: 01)')
  parser.add_argument('--cost', default='MPS', help='cost method (default: MPS)')
  parser.add_argument('--batch', type=int, default=0, help='instances per batch (0 = auto from free RAM)')
  parser.add_argument('--threads', type=lambda v: v if v == 'cores' else int(v), default=0,
                      help="threads: 0 = every logical CPU (default), 'cores' = one per physical core, or a number")
  parser.add_argument('--compare', default=None,
                      help='existing cache file to compare against (e.g. the GPU prediction_cache.bin)')
  parser.add_argument('--in-memory', action='store_true',
                      help='build the packed in-memory cache instead of writing prediction_cache.bin')
  parser.add_argument('--profile', action='store_true', help='print per-step timing')
  parser.add_argument('--torch-chunk', type=int, default=TORCH_CPU_CHUNK_ROWS,
                      help=f'tabnet/dnn: rows per forward pass (default: {TORCH_CPU_CHUNK_ROWS})')
  parser.add_argument('--torch-threads', type=int, default=TORCH_CPU_OP_THREADS,
                      help=f'tabnet/dnn: threads per forward pass (default: {TORCH_CPU_OP_THREADS})')
  args = parser.parse_args()

  cache = generate_cost_prediction_cache_cpu(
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
    torch_threads=args.torch_threads,
  )
  sys.exit(0 if cache is not None else 1)


if __name__ == '__main__':
  main()
