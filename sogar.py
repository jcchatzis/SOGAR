import argparse
import contextlib
import ctypes
import gc
import json
import os
import re
import shutil
import sys
import threading
import time
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_DIR = os.path.join(SCRIPT_DIR, 'modules')
# the pipeline modules live in modules/ and import each other by bare name
sys.path.insert(0, CODE_DIR)
# prepare resolves ../data relative to modules/
os.chdir(CODE_DIR)

from prepare import prepare_dataset
from binarizer import binarize_dataset_by_name
from actions import generate_actions_json
from train import train_fold
from cache import generate_cost_prediction_cache_gpu
from cache_cpu import generate_cost_prediction_cache_cpu
from cache_metal import generate_cost_prediction_cache_metal
import streed
from streed import run_recourse
from reporting.solutions import SOLUTIONS_FILE
from stats import FOLDS_FILE, fold_summaries, write_dataset_reports

with open(os.path.join(SCRIPT_DIR, 'metadata', 'datasets.json')) as _f:
  DATASETS = {name: cfg for name, cfg in json.load(_f).items() if cfg.get('exp', False)}


def combination_mode(actions_cfg):
  # actions.py always emits single actions; combinations of size 2 and/or 3 are optional
  min_c = max(2, actions_cfg['min_combinations'])
  max_c = actions_cfg['max_combinations']
  if max_c > 3:
    raise ValueError(f"max_combinations={max_c} is not supported (at most 3)")
  sizes = set(range(min_c, max_c + 1))
  if sizes == {2, 3}:
    return 'both'
  if sizes == {2}:
    return '2'
  if sizes == {3}:
    return '3'
  return 'none'


def gpu_problem():
  # why the GPU pipeline cannot run here, None when it can: cache.py needs a CUDA GPU that CuPy sees, the solver a
  # cstreed built with recourse-gpu (streed/build.sh builds it when nvcc is found)
  try:
    # noinspection PyPackageRequirements
    import cupy as cp
    if cp.cuda.runtime.getDeviceCount() == 0:
      return "no CUDA GPU visible"
  except Exception as e:
    return f"no usable CUDA GPU: {e}"
  if not hasattr(streed.cstreed, 'RecourseGPUTree'):
    return "cstreed was built without CUDA (cpu variant)"
  return None


def metal_problem():
  # why the Metal pipeline cannot run here, None when it can: cache_metal.py needs an Apple GPU that torch's MPS sees,
  # the solver a cstreed built with recourse-metal (streed/build.sh builds it on macOS)
  if sys.platform != 'darwin':
    return "Metal needs macOS"
  try:
    import torch
    if not torch.backends.mps.is_available():
      return "torch sees no MPS (Metal) device"
  except Exception as e:
    return f"no usable torch MPS: {e}"
  if not hasattr(streed.cstreed, 'RecourseMetalTree'):
    return "cstreed was built without Metal (streed/build.sh builds it on macOS)"
  return None


def free_mps():
  gc.collect()
  try:
    import torch
    if torch.backends.mps.is_available():
      torch.mps.empty_cache()
  except ImportError:
    pass


def free_gpu():
  gc.collect()
  try:
    import torch
    if torch.cuda.is_available():
      torch.cuda.synchronize()
      torch.cuda.empty_cache()
  except ImportError:
    torch = None
  try:
    # noinspection PyPackageRequirements
    import cupy as cp
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
  except ImportError:
    pass


@contextlib.contextmanager
def tee_output(log_path, console=None):
  # Everything written to the process output (fd 1), Python prints and the C++ solver's own lines alike, is appended
  # to log_path: fd 1 points at a pipe that a thread copies. Without `console` the thread copies it all to the console
  # too; with it, it hands console() each complete line (str, no newline) and None at the end, and writes what that
  # returns (None: nothing). Yields a function that writes text straight to the console.
  sys.stdout.flush()
  console_fd = os.dup(1)
  read_fd, write_fd = os.pipe()
  os.dup2(write_fd, 1)
  os.close(write_fd)
  lock = threading.Lock()

  def to_console(data):
    if data:
      data = data.encode() if isinstance(data, str) else data
      with lock:
        while data:
          data = data[os.write(console_fd, data):]

  def pump():
    pending = b''
    with open(log_path, 'ab') as logf:
      while chunk := os.read(read_fd, 1 << 16):
        logf.write(chunk)
        logf.flush()
        if console is None:
          to_console(chunk)
          continue
        *lines, pending = (pending + chunk).split(b'\n')
        for line in lines:
          to_console(console(line.decode(errors='replace')))
    if console is not None:
      if pending:
        to_console(console(pending.decode(errors='replace')))
      to_console(console(None))

  thread = threading.Thread(target=pump, daemon=True)
  thread.start()
  try:
    yield to_console
  finally:
    sys.stdout.flush()
    ctypes.CDLL(None).fflush(None)  # C/C++ output still in the stdio buffer
    os.dup2(console_fd, 1)          # closes the pipe's last write end: the thread reads to the end and stops
    thread.join()
    os.close(read_fd)
    os.close(console_fd)


class SolverConsole:
  # The console view of the solver while tee_output sends all its output to the log: the header line (header()), then
  # one line per depth STreeD searches, `depth = N` with its progress and SolveLeafNode count (redrawn in place on a
  # terminal) and at the end its time. Keeps the TOP 10 table run_recourse prints (top) for after the solve.
  # live: the console is a terminal.
  SEARCH = re.compile(r'Search d \(_max_depth\) =\s*(\d+)')
  PROGRESS = re.compile(r'Progress:\s*([\d.]+)%')
  LEAVES = re.compile(r'\| SolveLeafNode: (\d+)')
  DONE = re.compile(r' \|\s*[\d.]+ seconds(?: \| SolveLeafNode: (\d+))?')  # the count: cstreed from 2026-11-01
  TOP_TITLE = 'TOP 10 (BEST) SOLUTIONS'
  TOP_LINE = re.compile(r'Rank |-+$|\d+\s+#')  # the table's column names, rule and rows

  def __init__(self, live):
    self.live = live
    self.started = False  # the header is out
    self.depth = None     # the depth being searched
    self.t_depth = 0.0
    self.top = []         # the TOP 10 table's lines
    self.in_top = False

  def header(self, info):
    # run_recourse's on_start: replaces the " - Solver..." line
    self.started = True
    return (("\r" if self.live else "") +
            f" - Solver on {info['n_train']:,} train instances, {info['n_test']:,} test instances, "
            f"{info['n_features']:,} features (deny {info['n_deny']:,}), depth = {info['max_depth']}\n")

  def __call__(self, line):
    if line is None:  # end of the output: end a depth line left open (a failed solve)
      return "\n" if self.live and self.depth is not None else None
    if line.strip() == self.TOP_TITLE:
      self.top, self.in_top = [line], True
      return None
    if self.in_top:
      if self.TOP_LINE.match(line):
        self.top.append(line)
        return None
      self.in_top = False
    if m := self.SEARCH.match(line):
      self.depth, self.t_depth = int(m[1]), time.time()
      return f"   - depth = {self.depth}" if self.live else None
    if self.depth is None:
      return None
    if m := self.PROGRESS.match(line):
      if not self.live:
        return None
      text = f"   - depth = {self.depth} {float(m[1]):5.1f}%"
      if leaves := self.LEAVES.search(line):
        text += f", {int(leaves[1]):,} solved leaves"
      return f"\r{text}\033[K"
    if m := self.DONE.match(line):
      text = f"   - depth = {self.depth} in {time.time() - self.t_depth:.2f}s"
      if m[1] is not None:
        text += f", {int(m[1]):,} solved leaves"
      self.depth = None
      return f"\r{text}\033[K\n" if self.live else f"{text}\n"
    return None


def keep_first_fold_result(model_dir, result_name):
  """After a complete run (all folds, statistics written): the folds' results for the statistics in FOLDS_FILE, fold
  1's result folder f1/result/<result_name> (its plots and files) moved to <model>/result (replacing an earlier one)
  without its solutions.json, then every other folder in model_dir (the fold folders, with their other runs) removed;
  files such as sogar.log stay. The run's D-N-L stays in FOLDS_FILE ("result") and the plot titles. Returns the kept
  folder."""
  summaries = fold_summaries(Path(model_dir), result_name)
  source = os.path.join(model_dir, 'f1', 'result', result_name)
  kept = os.path.join(model_dir, 'result')
  if os.path.isdir(kept):
    shutil.rmtree(kept)
  shutil.move(source, kept)
  solutions = os.path.join(kept, SOLUTIONS_FILE)
  if os.path.exists(solutions):
    os.remove(solutions)
  with open(os.path.join(kept, FOLDS_FILE), 'w') as f:
    json.dump({"result": result_name, "folds": summaries}, f, indent=1)
  for entry in os.scandir(model_dir):
    if entry.name != 'result' and entry.is_dir(follow_symlinks=False):
      shutil.rmtree(entry.path)
  return kept


def main():
  parser = argparse.ArgumentParser(add_help=True)
  parser.add_argument(
    "--model",
    required=True,
    type=str,
    choices=["lightgbm", "tabnet", "xgboost", "dnn"],
  )
  parser.add_argument("dataset", type=str, choices=sorted(DATASETS))
  parser.add_argument(
    "--device",
    default="auto",
    choices=["auto", "gpu", "metal", "cpu"],
    help="auto (default): a CUDA GPU when it can run the pipeline, else an Apple GPU (Metal), else the CPU; "
         "gpu: cache.py + recourse-gpu; metal: cache_metal.py + recourse-metal (macOS, training on the CPU); "
         "cpu: the GPU is hidden, so training, cache_cpu.py and recourse run on the CPU as on a machine without CUDA",
  )
  parser.add_argument(
    "--fold",
    type=int,
    default=None,
    help="run only this fold (1 .. the dataset's n_folds; the folds are still split n_folds ways); default: all folds",
  )
  parser.add_argument(
    "--debug",
    action="store_true",
    help="keep the fold folders. Without it, once all folds of the model are done and the statistics are written, "
         "fold 1's result folder (its plots and files) is kept as <model>/result (without solutions.json, with "
         "folds.json for the statistics) and every other folder in <model> is removed",
  )
  args = parser.parse_args()
  auto_notes = []  # why auto picked no GPU
  if args.device == "cpu":
    # before anything initializes CUDA: torch, xgboost, CuPy and cstreed then see no GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    device = "cpu"
  elif args.device in ("gpu", "metal"):
    problem = gpu_problem() if args.device == "gpu" else metal_problem()
    if problem:
      print(f"  * --device {args.device}: {problem}")
      sys.exit(1)
    device = args.device
  else:
    device = "cpu"
    for candidate, problem_of in (("gpu", gpu_problem), ("metal", metal_problem)):
      problem = problem_of()
      if problem is None:
        device = candidate
        break
      auto_notes.append(problem)
  release_memory = {"gpu": free_gpu, "metal": free_mps, "cpu": gc.collect}[device]
  cfg = DATASETS[args.dataset]
  n_folds = cfg['n_folds']
  if args.fold is not None and not 1 <= args.fold <= n_folds:
    print(f"  * --fold {args.fold}: {args.dataset} has folds 1 .. {n_folds}")
    sys.exit(1)
  actions_cfg = cfg['actions']
  cache_cfg = cfg['cache']
  solver_cfg = cfg['solver']

  # results/ and results/sogar/ are created when missing (a fresh copy, e.g. the Mac's, which rsync leaves without them)
  sogar_dir = os.path.join(SCRIPT_DIR, 'results', 'sogar')
  os.makedirs(sogar_dir, exist_ok=True)
  dataset_dir = os.path.join(sogar_dir, args.dataset)
  log_dir = os.path.join(dataset_dir, args.model)
  os.makedirs(log_dir, exist_ok=True)
  log_path = os.path.join(log_dir, "sogar.log")
  open(log_path, 'w').close()

  @contextlib.contextmanager
  def logged(echo=False, console=None):
    # Python output goes to the log; echo=True sends all output (also the C++ solver's lines) to the console and the log,
    # or only what `console` makes of it to the console (see tee_output); yields tee_output's console writer
    if echo:
      with tee_output(log_path, console) as to_console:
        yield to_console
      return
    with open(log_path, 'a', buffering=1) as logf, contextlib.redirect_stdout(logf):
      yield

  def fail(msg):
    print(f"  * {msg}, details in {log_path}")
    sys.exit(1)

  def progress_line(label):
    # a progress callback that redraws `label NN%` on the console line, also inside logged() (which sends Python's
    # output to the log); call it before logged() so it holds the console; None when the console is not a terminal
    console = sys.stdout
    if not console.isatty():
      return None

    def update(fraction):
      console.write(f"\r{label} {fraction * 100:3.0f}%")
      console.flush()
    return update

  t0 = time.time()
  print(f"### Dataset {args.dataset} ##########")
  print(f" - Log File {log_path}")
  print(f" - Device {device}" + (f" (auto: {'; '.join(auto_notes)})" if device == "cpu" and auto_notes else ""))

  print(" - Prepare dataset...")
  with logged():
    prepare_dataset(args.dataset)

  print(" - Binarize dataset...")
  with logged():
    ok = binarize_dataset_by_name(args.dataset, skip_existing=False)
  if not ok:
    fail("Binarization failed")

  print(" - Create actions...")
  with logged():
    generate_actions_json(
      os.path.join(dataset_dir, 'context.json'),
      dataset_dir,
      combination_mode=combination_mode(actions_cfg),
      include_categorical=actions_cfg['include_categorical'],
      categorical_mode=actions_cfg['categorical_mode'],
    )

  # Without --debug only fold 1's result folder survives a complete run (keep_first_fold_result), so the folds' report
  # (top_10_solutions.md with its tree plots) and plots are not made per fold: run_recourse hands back a job per fold
  # (streed.make_outputs), made at the end for the folds whose result folder is kept: fold 1 after a complete run, every
  # fold of this run otherwise (statistics skipped or failed: nothing is removed). --debug: made per fold, as before.
  deferred_outputs = {}
  for fold in ([args.fold] if args.fold is not None else range(1, n_folds + 1)):
    t1 = time.time()
    print(f"### FOLD {fold}/{n_folds} ##########")

    print(f" - Train model {args.model}...", end="", flush=True)
    ts = time.time()
    with logged():
      model = train_fold(args.dataset, args.model, fold, n_folds)
    if model is None:
      print()
      fail("Training failed")
    print(f"in {time.time() - ts:.2f}s")

    print(" - Create cache...", end="", flush=True)
    ts = time.time()
    progress = progress_line(" - Create cache...")
    with logged():
      # the freshly trained model is handed over in memory (tabnet/dnn networks stay on the GPU); the cache stays on
      # the CUDA GPU for STreeD, or in host memory (metal: page aligned, mapped for the Apple GPU in place); packed
      # when it can be, no prediction_cache.bin
      cache_args = dict(
        dataset_name=args.dataset,
        model_type=args.model,
        fold=fold,
        loss=cache_cfg['loss'],
        cost=cache_cfg['cost'],
        model=model,
        progress=progress,
      )
      if device == "gpu":
        cost_cache = generate_cost_prediction_cache_gpu(**cache_args, keep_on_gpu=True)
      elif device == "metal":
        cost_cache = generate_cost_prediction_cache_metal(**cache_args, keep_in_memory=True)
      else:
        cost_cache = generate_cost_prediction_cache_cpu(**cache_args, keep_in_memory=True)
    if cost_cache is None:
      print()
      fail("Cache creation failed")
    if cost_cache.packed is not None:
      costs = f"{len(cost_cache.table):,} distinct costs"
    else:
      costs = f"not packed ({cost_cache.reason})"
    if progress is not None:
      print("\r - Create cache...\033[K", end="")  # back to the label, the percentage cleared
    print(f" {cost_cache.nbytes / 1024 ** 2:.1f} MB, {costs}, in {time.time() - ts:.2f}s")

    del model
    release_memory()

    if device == "gpu":
      task = "recourse-gpu"
    elif device == "metal" and cost_cache.packed is not None:
      task = "recourse-metal"
    else:
      task = "recourse"
      if device == "metal":
        # recourse-metal takes the packed cache only (more than 32768 costs or flips above 1 leave it unpacked)
        print(f"  * Cache not packed ({cost_cache.reason}): STreeD runs recourse on the CPU")
    view = SolverConsole(live=sys.stdout.isatty())
    if view.live:
      print(" - Solver...", end="", flush=True)
    ts = time.time()
    with logged(echo=True, console=view) as to_console:
      result = run_recourse(
        args.dataset,
        model_type=args.model,
        fold=fold,
        max_depth=solver_cfg['max_depth'],
        min_leaf_node_size=solver_cfg['min_leaf_size'],
        time_limit=solver_cfg['time'],
        task=task,
        gpu_cache=cost_cache if device == "gpu" else None,
        cpu_cache=None if device == "gpu" else cost_cache,
        on_start=lambda info: to_console(view.header(info)),
        outputs=None if args.debug else deferred_outputs.setdefault(fold, []),
      )
    if result is None:
      if view.live and not view.started:
        print()
      fail("Solver failed")
    print(f"  * Solved in {time.time() - ts:.2f} seconds")
    if view.top:
      print("\n".join(view.top))

    del cost_cache
    release_memory()
    print(f"### Fold {fold} in {time.time() - t1:.2f} seconds\n")

  # Statistics over the folds (stats.py: the dataset's results.md / results-d2.md / results-d4.md, all its models), once
  # every fold of this model has a result for this depth / node budget / min leaf size: after a full run, or after a
  # --fold run that completes the last missing fold
  result_name = f"D{solver_cfg['max_depth']}-N{2 ** solver_cfg['max_depth'] - 1}-L{solver_cfg['min_leaf_size']}"
  missing = [k for k in range(1, n_folds + 1)
             if not os.path.exists(os.path.join(log_dir, f'f{k}', 'result', result_name, SOLUTIONS_FILE))]
  remove_folds = False
  if missing:
    print(f" - Statistics skipped: no {result_name} result yet for fold{'s' if len(missing) > 1 else ''} "
          f"{', '.join(map(str, missing))}")
  else:
    ts = time.time()
    try:
      with logged():
        written = write_dataset_reports(Path(dataset_dir))
      print(f" - Statistics: {', '.join(os.path.relpath(p, SCRIPT_DIR) for p in written)} in {time.time() - ts:.2f}s")
    except Exception as e:  # the folds are done; only the summary failed (nothing is removed then)
      print(f"  * Statistics failed: {e}")
    else:
      if args.debug:
        print(" - Fold folders kept (--debug)")
      else:
        remove_folds = True

  # the deferred reports and plots (without --debug), before fold 1's folder is moved
  for k in ([1] if remove_folds else sorted(deferred_outputs)):
    jobs = deferred_outputs.get(k, [])
    if not jobs:
      continue
    ts = time.time()
    with logged():
      for job in jobs:
        job()
    print(f" - Report and plots of fold {k} in {time.time() - ts:.2f}s")

  if remove_folds:
    ts = time.time()
    kept = keep_first_fold_result(log_dir, result_name)
    print(f" - Kept {os.path.relpath(kept, SCRIPT_DIR)}, removed the fold folders in {time.time() - ts:.2f}s")

  print(f"Completed successfully in {time.time() - t0:.2f} seconds")


if __name__ == "__main__":
  main()
