import numpy as np
from numpy.typing import DTypeLike
import json
import re
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

# macOS: LightGBM and XGBoost link @rpath/libomp.dylib (Homebrew's) while torch bundles its own libomp, and two OpenMP
# runtimes in one process segfault: imported after torch, LightGBM/XGBoost are handed torch's copy; imported first,
# multithreaded torch crashes beside them. The fix is one runtime: torch/lib/libomp.dylib a link to Homebrew's
# (warned about below). Loading LightGBM and XGBoost here, before any torch import, still keeps the tree models
# working without the link.
def _macos_openmp_check():
  import importlib.util
  spec = importlib.util.find_spec('torch')
  if spec is None or not spec.submodule_search_locations:
    return
  torch_omp = os.path.join(list(spec.submodule_search_locations)[0], 'lib', 'libomp.dylib')
  brew_omp = next((p for p in ('/opt/homebrew/opt/libomp/lib/libomp.dylib', '/usr/local/opt/libomp/lib/libomp.dylib')
                   if os.path.exists(p)), None)
  if os.path.exists(torch_omp) and brew_omp and os.path.realpath(torch_omp) != os.path.realpath(brew_omp):
    lib = os.path.dirname(torch_omp)
    print(f"WARNING: torch and LightGBM/XGBoost use different OpenMP runtimes, which segfaults multi-threaded torch "
          f"next to them. Make torch use Homebrew's:\n  mv {lib}/libomp.dylib {lib}/libomp.dylib.torch && "
          f"ln -s {brew_omp} {lib}/libomp.dylib", file=sys.stderr)


if sys.platform == 'darwin':
  _macos_openmp_check()
  for _name in ('lightgbm', 'xgboost'):
    try:
      __import__(_name)
    except ImportError:
      pass

base_dir = os.path.join(os.path.dirname(str(__file__)), '..', 'results', 'sogar')

def loss(proba, loss_type='01', target=0, dtype=np.float32):
  proba = np.asarray(proba)
  prob_1 = proba[:, 1] if proba.ndim == 2 else proba[1]
  if loss_type == '01':
    return np.greater_equal(prob_1, 0.5).astype(dtype) if target == 0 else np.less(prob_1, 0.5).astype(dtype)
  if loss_type == 'proba':
    return np.asarray(prob_1, dtype=dtype) if target == 0 else np.asarray(np.subtract(1, prob_1), dtype=dtype)
  prob_1 = np.clip(prob_1, 1e-7, 1 - 1e-7)
  if loss_type == 'logloss':
    return (-np.log(prob_1)).astype(dtype) if target == 1 else (-np.log(np.subtract(1, prob_1))).astype(dtype)
  raw_score = np.log(prob_1 / (1 - prob_1))
  y = +1 if target == 1 else -1
  margin = 1.0 - y * raw_score
  if loss_type == 'hinge':
    return np.maximum(0.0, margin).astype(dtype)
  if loss_type == 'smooth_hinge':
    return (np.maximum(0.0, margin) ** 2).astype(dtype)
  if loss_type == 'huber_style_hinge':
    return (np.maximum(0.0, margin) + 0.5 * margin ** 2).astype(dtype)
  return np.exp(-y * raw_score).astype(dtype)

def loss_hinge(logits, loss_type='hinge', target=0, dtype: DTypeLike = np.float32):
  logits = np.asarray(logits)
  y = +1 if target == 1 else -1
  margin = 1.0 - y * logits
  if loss_type == 'hinge':
    return np.maximum(0.0, margin).astype(dtype)
  if loss_type == 'smooth_hinge':
    return (np.maximum(0.0, margin) ** 2).astype(dtype)
  if loss_type == 'huber_style_hinge':
    return (np.maximum(0.0, margin) + 0.5 * margin ** 2).astype(dtype)
  return np.exp(-y * logits).astype(dtype)

def loss_proba(proba_array, loss_type='proba', target=0, dtype: DTypeLike = np.float32):
  proba = np.asarray(proba_array)
  prob_1 = proba[:, 1]
  if loss_type == 'proba':
    return np.asarray(prob_1, dtype=dtype) if target == 0 else np.asarray(np.subtract(1, prob_1), dtype=dtype)
  prob_1 = np.clip(prob_1, 1e-7, 1 - 1e-7)
  return (-np.log(prob_1)).astype(dtype) if target == 1 else (-np.log(np.subtract(1, prob_1))).astype(dtype)

def apply_action(instance_features, action, cdf, method='MPS'):
  modified = instance_features.copy()
  action_type = action['type']

  if action_type == 'atomic':
    target_value = action['value']
    original_feature_idx = action['original_feature']
    if modified[original_feature_idx] == target_value:
      return modified, 0.0 # not modified
    modified[original_feature_idx] = target_value
    cost = 0.0
    if method == 'MPS':
      cost, _ = cdf.mps(action['original_feature_name'], modified[original_feature_idx], target_value)
    elif method == 'TLPS':
      cost, _ = cdf.tlps(action['original_feature_name'], modified[original_feature_idx], target_value)
    return modified, cost

  elif action_type == 'categorical':
    values = action['values']
    original_features = action['original_features']
    all_match = True
    for original_idx, target_val in zip(original_features, values):
      if modified[original_idx] != target_val:
        all_match = False
        break
    if all_match:
      return modified, 0.0 # Already at target

    target_cost = 0.0
    for original_idx, target_val in zip(original_features, values):
      current_val = modified[original_idx]
      if method == 'TLPS' and current_val != target_val:
        target_cost += cdf.tlps(action['original_feature_name'], current_val, target_val)[0]
      else:
        if current_val == 0 and target_val == 1:
          if method == 'MPS':
            target_cost, _ = cdf.mps(action['original_feature_name'], current_val, target_val)
      modified[original_idx] = target_val
    return modified, target_cost

  elif action_type == 'categorical_from_to':
    original_features = action['original_features']
    original_feature_from = action['original_feature_from']

    if modified[original_feature_from] != 1:
      return modified, 0.0
    to_values = action['to_values']
    target_cost = 0.0
    for i, (original_idx, target_val) in enumerate(zip(original_features, to_values)):
      current_val = modified[original_idx]
      if method == 'TLPS' and current_val != target_val:
        target_cost += cdf.tlps(action['original_feature_name_to'], current_val, target_val)[0]
      else:
        if current_val == 0 and target_val == 1:
          if method == 'MPS':
            target_cost, _ = cdf.mps(action['original_feature_name_to'], current_val, target_val)
      modified[original_idx] = target_val
    return modified, target_cost

  elif action_type == 'relative':
    original_feature_idx = action['original_feature']
    current_value = modified[original_feature_idx]
    target_value = current_value + action['step']
    if target_value == current_value:
      return modified, 0.0
    cost, target_value = cdf.cost(action['original_feature_name'], current_value, target_value, method=method)
    if cost > 0:
      modified[original_feature_idx] = target_value
    return modified, cost

  raise ValueError(f"Unknown action type: {action_type}")

def apply_action_to_instance_nonbinarized(instance_features, action, value_cdf_cache=None, method='MPS', interpolation_cache=None):
  modified = instance_features.copy()
  action_type = action['type']

  if action_type == 'atomic':
    target_value = action['value']
    original_feature_idx = action['original_feature']
    if modified[original_feature_idx] == target_value:
      return modified, 0.0 # not modified
    modified[original_feature_idx] = target_value
    if method == 'MPS':
      return modified, value_cdf_cache[action['original_feature_name']]['mps_cost']
    elif method == 'TLPS':
      return modified, value_cdf_cache[action['original_feature_name']]['tlps_cost']
    else:
      raise ValueError(f"Unknown cost method: {method}")

  elif action_type == 'categorical':
    values = action['values']
    original_features = action['original_features']
    all_match = True
    for original_idx, target_val in zip(original_features, values):
      if modified[original_idx] != target_val:
        all_match = False
        break
    if all_match:
      return modified, 0.0 # Already at target

    target_cost = 0.0
    for original_idx, target_val in zip(original_features, values):
      current_val = modified[original_idx]
      if method == 'TLPS' and current_val != target_val:
        target_cost += value_cdf_cache[action['original_feature_name']]['tlps_cost']
      else:
        if current_val == 0 and target_val == 1:
          if method == 'MPS':
            target_cost = value_cdf_cache[action['original_feature_name']]['mps_cost']
      modified[original_idx] = target_val
    return modified, target_cost

  elif action_type == 'relative':
    original_feature_idx = action['original_feature']
    current_value = modified[original_feature_idx]
    target_value = current_value + action['step']
    cache_entry = value_cdf_cache[action['original_feature_name']]
    cdf_lookup = cache_entry['cdf_lookup']
    values_type = cache_entry['values_type']
    max_value = cache_entry['max_value']
    min_value = cache_entry['min_value']

    if target_value == current_value:
      return modified, 0.0
    target_cdf = None
    if values_type == 'integer':
      current_key = str(int(current_value))
      target_key = str(int(target_value))
      if int(target_value) > max_value:
        target_value = max_value
        target_cdf = 1 - 1e-6
      elif int(target_value) < min_value:
        target_value = min_value
        target_cdf = 1e-6
    else:
      current_key = str(float(current_value))
      target_key = str(float(target_value))
      if float(target_value) > max_value:
        target_value = max_value
        target_cdf = 1 - 1e-6
      elif float(target_value) < min_value:
        target_value = min_value
        target_cdf = 1e-6

    current_cdf = cdf_lookup.get(current_key)

    if current_cdf is None:
      interp_func = interpolation_cache.get(action['original_feature_name'])
      if interp_func is not None:
        current_cdf = float(interp_func(current_value))
      else:
        if current_value <= min_value:
          current_cdf = 1e-6
        elif current_value >= max_value:
          current_cdf = 1 - 1e-6
        else:
          current_cdf = (current_value - min_value) / (max_value - min_value)

    if target_cdf is not None:
      modified[original_feature_idx] = target_value
      if method == 'MPS':
        cost = abs(current_cdf - target_cdf)
      elif method == 'TLPS':
        cost = abs(np.log2((1 - target_cdf) / (1 - current_cdf)))
      else:
        raise ValueError(f"Unknown cost method: {method}")
      return modified, cost
    else:
      target_cdf = cdf_lookup.get(target_key)
      if target_cdf is not None:
        if method == 'MPS':
          cost = abs(current_cdf - target_cdf)
        elif method == 'TLPS':
          cost = abs(np.log2((1 - target_cdf) / (1 - current_cdf)))
        else:
          raise ValueError(f"Unknown cost method: {method}")
      else:
        cost = calculate_cdf_cost_value_level(current_value, target_value, cache_entry, interpolation_cache[action['original_feature_name']], method=method)
      if cost > 0:
        modified[original_feature_idx] = target_value

      return modified, cost

  raise ValueError(f"Unknown action type: {action_type}")

def calculate_cdf_cost_value_level(current_value, target_value, cache_entry, interp_func, method='MPS'):
  cdf_lookup = cache_entry.get('cdf_lookup', {})
  values_type = cache_entry['values_type']
  if values_type == 'integer':
    current_key = str(int(current_value))
    target_key = str(int(target_value))
  else:
    current_key = str(float(current_value))
    target_key = str(float(target_value))

  current_cdf = cdf_lookup.get(current_key)
  target_cdf = cdf_lookup.get(target_key)

  if current_cdf is None:
    current_cdf = float(interp_func(current_value))

  if target_cdf is None:
    target_cdf = float(interp_func(target_value))

  if method == 'MPS':
    return abs(current_cdf - target_cdf)
  elif method == 'TLPS':
    return abs(np.log2((1 - target_cdf) / (1 - current_cdf)))
  else:
    raise ValueError(f"Unknown cost method: {method}")

# torch declares nn.Module.__call__ as a Callable class attribute, which PyCharm does not see as callable
# noinspection PyCallingNonCallable
class DNNClassifier:
  def __init__(
    self,
    input_dim,
    width=128,
    depth=3,
    dropout=None,
    lr=1e-3,
    batch_size=256,
    epochs=50,
    weight_decay=1e-4,
    device=None,
    seed=0,
  ):
    self.input_dim = int(input_dim)
    self.width = int(width)
    self.depth = int(depth)
    self.dropout = dropout
    self.lr = float(lr)
    self.batch_size = int(batch_size)
    self.epochs = int(epochs)
    self.weight_decay = float(weight_decay)
    self.seed = int(seed)

    import torch
    if device is None:
      self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
      self.device = device

    self._torch = torch
    self._model = None
    self._state_dict = None
    self.norm_mean = None
    self.norm_std = None

  def set_normalization(self, mean, std):
    self.norm_mean = None if mean is None else mean.astype('float32', copy=False)
    self.norm_std = None if std is None else std.astype('float32', copy=False)

  @property
  def network(self):
    if self._model is None:
      raise RuntimeError('Model is not fitted')
    return self._model

  def _normalize(self, x):
    if self.norm_mean is None or self.norm_std is None:
      return x
    return (x - self.norm_mean) / self.norm_std

  def _build_model(self):
    torch = self._torch

    class DNN(torch.nn.Module):
      def __init__(self, input_dim, width, depth, output_dim, dropout=None):
        super().__init__()
        layers: list[torch.nn.Module] = [torch.nn.Linear(input_dim, width), torch.nn.ReLU()]
        for _ in range(depth - 1):
          layers.append(torch.nn.Linear(width, width))
          if dropout is not None:
            layers.append(torch.nn.Dropout(p=float(dropout)))
          layers.append(torch.nn.ReLU())
        layers.append(torch.nn.Linear(width, output_dim))
        self.layers = torch.nn.Sequential(*layers)

      def forward(self, x):
        return self.layers(x)

    return DNN(self.input_dim, self.width, self.depth, output_dim=2, dropout=self.dropout)

  def fit(self, x, y):
    torch = self._torch
    torch.manual_seed(self.seed)
    if torch.cuda.is_available():
      torch.cuda.manual_seed_all(self.seed)
    # reproducible GPU training: deterministic cuBLAS/cuDNN kernels (cuBLAS also needs CUBLAS_WORKSPACE_CONFIG,
    # set in train.py before CUDA starts)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    x = x.astype('float32', copy=False)
    x = self._normalize(x)
    # a writable copy: pandas 3's copy-on-write hands out read-only label arrays, and torch.from_numpy warns about them
    y = np.array(y, dtype='int64')

    x_t = torch.from_numpy(x).to(self.device)
    y_t = torch.from_numpy(y).to(self.device)
    n = x_t.shape[0]

    self._model = self._build_model().to(self.device)
    opt = torch.optim.Adam(self._model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()

    self._model.train()
    for _ in range(self.epochs):
      perm = torch.randperm(n, device=self.device)
      for i in range(0, n, self.batch_size):
        idx = perm[i:i + self.batch_size]
        xb = x_t[idx]
        yb = y_t[idx]
        opt.zero_grad(set_to_none=True)
        logits = self._model(xb)
        batch_loss = loss_fn(logits, yb)
        batch_loss.backward()
        opt.step()
    return self

  def predict(self, x):
    torch = self._torch
    if self._model is None:
      raise RuntimeError('Model is not fitted')
    x = x.astype('float32', copy=False)
    x = self._normalize(x)
    x_t = torch.from_numpy(x).to(self.device)
    self._model.eval()
    with torch.no_grad():
      logits = self._model(x_t)
      preds = torch.argmax(logits, dim=1)
    return preds.detach().cpu().numpy()

  def decision_function(self, x):
    torch = self._torch
    if self._model is None:
      raise RuntimeError('Model is not fitted')
    x = x.astype('float32', copy=False)
    x = self._normalize(x)
    x_t = torch.from_numpy(x).to(self.device)
    self._model.eval()
    with torch.no_grad():
      logits = self._model(x_t)
      margin = logits[:, 1]
    return margin.detach().cpu().numpy()

  def predict_proba(self, x):
    torch = self._torch
    if self._model is None:
      raise RuntimeError('Model is not fitted')
    x = x.astype('float32', copy=False)
    x = self._normalize(x)
    x_t = torch.from_numpy(x).to(self.device)
    self._model.eval()
    with torch.no_grad():
      logits = self._model(x_t)
      probs = torch.softmax(logits, dim=1)
    return probs.detach().cpu().numpy()

  def state_dict(self):
    if self._model is None:
      raise RuntimeError('Model is not fitted')
    return {k: v.detach().cpu() for k, v in self._model.state_dict().items()}

  def load_state_dict(self, state_dict):
    self._model = self._build_model().to(self.device)
    self._model.load_state_dict(state_dict)
    self._model.eval()

  def __getstate__(self):
    state = self.__dict__.copy()
    if self._model is not None:
      state['_state_dict'] = {k: v.detach().cpu() for k, v in self._model.state_dict().items()}
    state['_model'] = None
    state['_torch'] = None
    return state

  def __setstate__(self, state):
    import torch
    self.__dict__.update(state)
    self._torch = torch
    if self.device is None:
      self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if self._state_dict is not None:
      self._model = self._build_model().to(self.device)
      self._model.load_state_dict(self._state_dict)
      self._model.eval()

class MyTabNetClassifier:
  def __init__(self, feature_types, pretraining_ratio=0.5, mask_type='sparsemax', num_workers=0, max_epochs=1000, patience=50, class_weight='uniform', verbose=0, device_name='auto', seed=0, n_jobs=1):
    import torch
    from pytorch_tabnet.pretraining import TabNetPretrainer
    from pytorch_tabnet.tab_model import TabNetClassifier
    from contextlib import redirect_stdout
    
    try:
      torch.set_num_threads(n_jobs)
      torch.set_num_interop_threads(n_jobs)
    except RuntimeError:
      pass  # interop threads can be set once per process (a later model, e.g. the next fold): the first setting stays

    self.os = os
    self.redirect_stdout = redirect_stdout
    if device_name == 'auto':
      device_name = 'cuda' if torch.cuda.is_available() else 'cpu'
    cat_idxs = [d for d in range(len(feature_types)) if feature_types[d]=='B']
    cat_dims = [2] * len(cat_idxs)
    self.pretrainer = TabNetPretrainer(cat_idxs=cat_idxs, cat_dims=cat_dims, optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=2e-2),
                                       scheduler_params={"step_size":50, "gamma":0.9}, scheduler_fn=torch.optim.lr_scheduler.StepLR,
                                       cat_emb_dim=1, mask_type=mask_type, verbose=verbose, device_name=device_name, seed=seed)
    self.classifier = TabNetClassifier(cat_idxs=cat_idxs, cat_dims=cat_dims, optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=2e-2),
                                       scheduler_params={"step_size":50, "gamma":0.9}, scheduler_fn=torch.optim.lr_scheduler.StepLR,
                                       cat_emb_dim=1, mask_type=mask_type, verbose=verbose, device_name=device_name, seed=seed)
    self.torch = torch  # Store for later use
    self.pretraining_ratio = pretraining_ratio
    self.max_epochs = max_epochs
    self.patience = patience
    self.weights = int(class_weight=='balanced')
    self.verbose = bool(verbose)
    self.num_workers = num_workers

  def fit(self, x, y, x_vl=None, y_vl=None, eval_metric=None):
    if eval_metric is None:
      eval_metric = ['auc']
    if x is None or len(x) == 0:
      raise ValueError('x must contain at least one sample')

    if x_vl is not None and len(x_vl) == 0:
      x_vl, y_vl = None, None

    eval_set_pre = [x] if x_vl is None else [x, x_vl]
    eval_set = [(x, y)] if x_vl is None else [(x, y), (x_vl, y_vl)]
    eval_name = ['train'] if x_vl is None else ['train', 'validation']

    effective_n = int(len(x)) if x_vl is None else int(min(len(x), len(x_vl)))
    if x_vl is not None and effective_n <= 1:
      eval_set_pre = [x]
      eval_set = [(x, y)]
      eval_name = ['train']
      effective_n = int(len(x))

    batch_size = min(1024, effective_n)
    batch_size = max(1, batch_size)
    virtual_batch_size = min(128, batch_size)

    if self.verbose:
      self.pretrainer.fit(X_train=x, eval_set=eval_set_pre, eval_name=eval_name,
                          pretraining_ratio=self.pretraining_ratio, max_epochs=self.max_epochs, patience=self.patience,
                          batch_size=batch_size, virtual_batch_size=virtual_batch_size, num_workers=self.num_workers)
      self.classifier.fit(X_train=x, y_train=y, eval_set=eval_set, eval_name=eval_name, eval_metric=eval_metric,
                          max_epochs=self.max_epochs, patience=self.patience, weights=self.weights,
                          from_unsupervised=self.pretrainer,
                          batch_size=batch_size, virtual_batch_size=virtual_batch_size, num_workers=self.num_workers)
    else:
      with self.redirect_stdout(open(self.os.devnull, 'w')):
        self.pretrainer.fit(X_train=x, eval_set=eval_set_pre, eval_name=eval_name,
                            pretraining_ratio=self.pretraining_ratio, max_epochs=self.max_epochs, patience=self.patience,
                            batch_size=batch_size, virtual_batch_size=virtual_batch_size, num_workers=self.num_workers)
        self.classifier.fit(X_train=x, y_train=y, eval_set=eval_set, eval_name=eval_name, eval_metric=eval_metric,
                            max_epochs=self.max_epochs, patience=self.patience, weights=self.weights,
                            from_unsupervised=self.pretrainer,
                            batch_size=batch_size, virtual_batch_size=virtual_batch_size, num_workers=self.num_workers)
    return self

  def predict(self, x):
    return self.classifier.predict(x)

  def predict_proba(self, x):
    return self.classifier.predict_proba(x)

  def score(self, x, y):
    return (y==self.predict(x)).mean()

  def __getstate__(self):
    state = self.__dict__.copy()
    state.pop('os', None)
    state.pop('redirect_stdout', None)
    state.pop('torch', None)
    return state

  def __setstate__(self, state):
    self.__dict__.update(state)
    import os
    import torch
    from contextlib import redirect_stdout
    self.os = os
    self.redirect_stdout = redirect_stdout
    self.torch = torch

class CompactArrayEncoder(json.JSONEncoder):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.array_regex = re.compile(r'\[\s*\n\s*(.*?)\n\s*]', re.DOTALL)

  def encode(self, o):
    encoded_string = super().encode(o)
    def remove_inner_newlines_and_spaces(match):
      content = match.group(1).strip()
      condensed_content = content.replace('\n', '').replace(' ', '').replace(',', ', ')
      return '[' + condensed_content + ']'
    return self.array_regex.sub(remove_inner_newlines_and_spaces, encoded_string)

class CDF:
  def __init__(self, dataset, model, fold, max_candidates=50):
    import os
    import pandas as pd
    from scipy.interpolate import interp1d
    from scipy.stats import gaussian_kde as kde
    def generate_grid(x_feature, feature_type='C'):
      if feature_type == 'B':
        return np.array([0, 1])

      x_min = x_feature.min()
      x_max = x_feature.max()

      if feature_type == 'I':
        return np.arange(x_min, x_max + 1, 1)

      step = (x_max - x_min) / max_candidates
      return np.arange(x_min, x_max + step, step)
    def compute_cdf_function(grid_points, x_feature, l_buff=1e-6, r_buff=1e-6):
      kde_estimator = kde(x_feature)
      pdf = kde_estimator(grid_points)
      cdf_raw = np.cumsum(pdf)
      total = cdf_raw[-1] + l_buff + r_buff
      cdf = (l_buff + cdf_raw) / total
      return interp1d(
        x=grid_points,
        y=cdf,
        copy=False,
        fill_value=(l_buff, 1.0 - r_buff),
        bounds_error=False,
        assume_sorted=False
      )
    def compute_value_cdf_kde(cdf_fn, sorted_unique_values, feature_type='C'):
      lookup = {}
      for val in sorted_unique_values:
        key = str(float(val)) if feature_type == 'C' else str(int(val))
        lookup[key] = float(cdf_fn(val))
      return lookup
    self.dataset = dataset
    self.model = model
    self.fold = fold
    model_dir = os.path.join(base_dir, dataset, model, f'f{fold}')
    context_file = os.path.join(base_dir, dataset, 'context.json')
    data_file = os.path.join(model_dir, 'train_data.csv')
    context = json.load(open(context_file, 'r'))
    df = pd.read_csv(data_file)
    self.value_cdf_cache = {}
    atomic_features = context.get('atomic_features', {})
    for atomic_id, atomic_data in atomic_features.items():
      if not atomic_data['mutable']:
        continue
      atomic_name = atomic_data['description']
      original_feature_idx = atomic_data['original_feature']
      column_values = df.iloc[:, original_feature_idx].to_numpy()
      # Get unique values and sort
      unique_values = np.unique(column_values)
      grid = generate_grid(unique_values, feature_type='B')
      cdf_func = compute_cdf_function(grid, column_values)
      cdf_dict = compute_value_cdf_kde(
        cdf_func,
        unique_values,
        feature_type='B'
      )
      self.value_cdf_cache[atomic_name] = {
        'original_feature': original_feature_idx,
        'subtype': 'atomic',
        'values_type': atomic_data['values_type'],
        'cdf_lookup': cdf_dict,
        'mps_cost': abs(cdf_dict['0'] - cdf_dict['1']),
        'tlps_cost': abs(np.log2((1 - cdf_dict['1']) / (1 - cdf_dict['0']))),
        'cdf_func': cdf_func
      }
    feature_groups = context.get('feature_groups', {})
    for group_name, group_data in feature_groups.items():
      if not group_data['mutable']:
        continue
      kind = group_data['subtype']

      if kind == 'categorical':
        original_feature_indices = group_data['original_features']
        # this for precomputed mps costs
        precomputed_mps_costs = group_data.get('mps_cost', None)
        for enum_idx, idx in enumerate(original_feature_indices):
          column_name = df.columns[idx]
          column_values = df.iloc[:, idx].to_numpy()
          unique_values = np.unique(column_values)
          grid = generate_grid(column_values, feature_type='B')
          cdf_func = compute_cdf_function(grid, column_values)
          cdf_dict = compute_value_cdf_kde(
            cdf_func,
            unique_values,
            feature_type='B'
          )
          # Use precomputed mps_cost if available, otherwise compute it
          if precomputed_mps_costs is not None and enum_idx < len(precomputed_mps_costs):
            mps_cost = precomputed_mps_costs[enum_idx]
          else:
            mps_cost = abs(cdf_dict['0'] - cdf_dict['1'])
          self.value_cdf_cache[column_name] = {
            'original_feature': idx,
            'subtype': 'categorical',
            'values_type': group_data['values_type'],
            'cdf_lookup': cdf_dict,
            'mps_cost': mps_cost, # abs(cdf_dict['0'] - cdf_dict['1']),
            'tlps_cost': abs(np.log2((1 - cdf_dict['1']) / (1 - cdf_dict['0']))),
            'cdf_func': cdf_func
          }
      else:
        original_feature_idx = group_data['original_feature']
        column_values = df.iloc[:, original_feature_idx].to_numpy()
        unique_values = np.unique(column_values)
        values_type = group_data['values_type']
        kind = 'I' if values_type == 'integer' else 'C'
        grid = generate_grid(column_values, feature_type=kind)
        cdf_func = compute_cdf_function(grid, column_values)
        cdf_dict = compute_value_cdf_kde(
          cdf_func,
          unique_values,
          feature_type=kind
        )
        if values_type == 'integer':
          min_val = int(unique_values.min())
          max_val = int(unique_values.max())
        else:
          min_val = float(unique_values.min())
          max_val = float(unique_values.max())
        cache_entry = {
          'original_feature': original_feature_idx,
          'subtype': 'ordered',
          'values_type': values_type,
          'cdf_lookup': cdf_dict,
          'min_value': min_val,
          'max_value': max_val,
          'num_unique_values': len(unique_values),
          'grid': grid.tolist(),
          'cdf_func': cdf_func
        }
        self.value_cdf_cache[group_name] = cache_entry
    # Write cache after all features processed - exclude cdf_func (not JSON serializable)
    # for debug using query.py
    # output_file = os.path.join(model_dir, 'value_cdf_cache.json')
    # serializable_cache = {k: {kk: vv for kk, vv in v.items() if kk != 'cdf_func'} for k, v in self.value_cdf_cache.items()}
    # open(output_file, 'w').write(json.dumps(serializable_cache, cls=CompactArrayEncoder, indent=2))

  def cost(self, feature_name, current_value, target_value, method='MPS'):
    cache_entry = self.value_cdf_cache[feature_name]
    values_type = cache_entry['values_type']

    if values_type == 'binary':
      cost = cache_entry['mps_cost'] if method == 'MPS' else cache_entry['tlps_cost']
      return cost, target_value

    cdf_lookup = cache_entry['cdf_lookup']
    current_cdf = cdf_lookup.get(str(current_value))

    if current_cdf is None:
      interp_func = cache_entry['cdf_func']
      current_cdf = interp_func(current_value)

    clamped_target = target_value
    target_cdf = cdf_lookup.get(str(target_value))
    if target_cdf is None:
      min_value = cache_entry['min_value']
      max_value = cache_entry['max_value']
      if target_value > max_value:
        clamped_target = max_value
        target_cdf = 1 - 1e-6
      elif target_value < min_value:
        clamped_target = min_value
        target_cdf = 1e-6
      else:
        interp_func = cache_entry['cdf_func']
        target_cdf = interp_func(target_value)

    cost = abs(current_cdf - target_cdf) if method == 'MPS' else abs(np.log2((1 - target_cdf) / (1 - current_cdf)))
    return cost, clamped_target

  def mps(self, feature_name, current_value, target_value):
    return self.cost(feature_name, current_value, target_value, method='MPS')

  def tlps(self, feature_name, current_value, target_value):
    return self.cost(feature_name, current_value, target_value, method='TLPS')





