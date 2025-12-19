import numpy as np
import json
import re


base_dir = 'sogar'

def loss(proba, loss_type='01', target=0, dtype=np.float32):
  """
  Compute loss for single instance or batch.
  proba: probability array - shape [2] for single instance, or [n, 2] for batch
  loss_type: 01, proba, hinge, log, smooth_hinge, huber_style_hinge, exponential
  target: 0 (want class 0) or 1 (want class 1)
  dtype: output dtype (default: np.float32)
  """
  proba = np.asarray(proba)
  prob_1 = proba[:, 1] if proba.ndim == 2 else proba[1]

  if loss_type == '01':
    if target == 0:
      return (prob_1 >= 0.5).astype(dtype)
    return (prob_1 < 0.5).astype(dtype)

  if loss_type == 'proba':
    if target == 0:
      return np.asarray(prob_1, dtype=dtype)
    return np.asarray(1 - prob_1, dtype=dtype)

  prob_1 = np.clip(prob_1, 1e-7, 1 - 1e-7)

  # log loss (cross entropy loss, negative log-likelihood)
  if loss_type == 'logloss':
    if target == 1:
      return (-np.log(prob_1)).astype(dtype)
    return (-np.log(1 - prob_1)).astype(dtype)

  # Convert to log-odds
  raw_score = np.log(prob_1 / (1 - prob_1))
  y = +1 if target == 1 else -1
  margin = 1.0 - y * raw_score

  if loss_type == 'hinge':
    return np.maximum(0.0, margin).astype(dtype)

  if loss_type == 'smooth_hinge':
    return (np.maximum(0.0, margin) ** 2).astype(dtype)

  if loss_type == 'huber_style_hinge':
    return (np.maximum(0.0, margin) + 0.5 * margin ** 2).astype(dtype)

  # exponential
  return np.exp(-y * raw_score).astype(dtype)

def loss_hinge(logits, loss_type='hinge', target=0, dtype=np.float32):
  """
  Compute hinge loss from raw logits (raw_score).
  logits: raw score array - shape [n] for batch or scalar for single instance
  target: 0 (want class 0) or 1 (want class 1)
  dtype: output dtype (default: np.float32)
  """
  logits = np.asarray(logits)
  y = +1 if target == 1 else -1
  margin = 1.0 - y * logits
  if loss_type == 'hinge':
    return np.maximum(0.0, margin).astype(dtype)
  if loss_type == 'smooth_hinge':
    return (np.maximum(0.0, margin) ** 2).astype(dtype)
  if loss_type == 'huber_style_hinge':
    return (np.maximum(0.0, margin) + 0.5 * margin ** 2).astype(dtype)
  # exponential
  return np.exp(-y * logits).astype(dtype)

def loss_proba(proba_array, loss_type='proba', target=0, dtype=np.float32):
  """
  Compute loss for batch.
  proba: probability array - shape [n, 2]
  loss_type: proba or log
  target: 0 (want class 0) or 1 (want class 1)
  dtype: output dtype (default: np.float32)
  """
  proba = np.asarray(proba_array)
  prob_1 = proba[:, 1]

  if loss_type == 'proba':
    if target == 0:
      return np.asarray(prob_1, dtype=dtype)
    return np.asarray(1 - prob_1, dtype=dtype)

  # log loss
  prob_1 = np.clip(prob_1, 1e-7, 1 - 1e-7)
  if target == 1:
    return (-np.log(prob_1)).astype(dtype)
  return (-np.log(1 - prob_1)).astype(dtype)

def apply_action(instance_features, action, cdf, method='MPS'):
  modified = instance_features.copy()
  action_type = action['type']

  if action_type == 'atomic':
    target_value = action['value']
    original_feature_idx = action['original_feature']
    if modified[original_feature_idx] == target_value:
      return modified, 0.0 # not modified
    modified[original_feature_idx] = target_value
    if method == 'MPS':
      cost, _ = cdf.mps(action['original_feature_name'], modified[original_feature_idx], target_value)
      return modified, cost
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

    # Find the target category (0→1 transition) and get its cost
    # For categorical: exactly one column changes 0→1 (target), others may change 1→0 (free)
    target_cost = 0.0
    for original_idx, target_val in zip(original_features, values):
      current_val = modified[original_idx]
      # For categorical: only 0→1 (turning ON target) has cost, 1→0 (turning OFF old) is free
      if method == 'TLPS' and current_val != target_val:
        target_cost += cdf.tlps(action['original_feature_name'], current_val, target_val)[0]
      else:
        if current_val == 0 and target_val == 1:
          if method == 'MPS':
            target_cost, _ = cdf.mps(action['original_feature_name'], current_val, target_val)
      modified[original_idx] = target_val
    return modified, target_cost

  elif action_type == 'relative':
    # Use original_feature index directly
    original_feature_idx = action['original_feature']
    current_value = modified[original_feature_idx]
    target_value = current_value + action['step']
    if target_value == current_value:
      return modified, 0.0
    cost, target_value = cdf.cost(action['original_feature_name'], current_value, target_value, method=method)
    if cost > 0:
      modified[original_feature_idx] = target_value
    return modified, cost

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

    # Find the target category (0→1 transition) and get its cost
    # For categorical: exactly one column changes 0→1 (target), others may change 1→0 (free)
    target_cost = 0.0
    for original_idx, target_val in zip(original_features, values):
      current_val = modified[original_idx]
      # For categorical: only 0→1 (turning ON target) has cost, 1→0 (turning OFF old) is free
      if method == 'TLPS' and current_val != target_val:
        target_cost += value_cdf_cache[action['original_feature_name']]['tlps_cost']
      else:
        if current_val == 0 and target_val == 1:
          if method == 'MPS':
            target_cost = value_cdf_cache[action['original_feature_name']]['mps_cost']
      modified[original_idx] = target_val
    return modified, target_cost

  elif action_type == 'relative':
    # Use original_feature index directly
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
    # Convert current_value to string key based on values_type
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

    # Get current CDF (may not exist if value is from test data not in training)
    current_cdf = cdf_lookup.get(current_key)

    # If current value not in lookup, use interpolation
    if current_cdf is None:
      interp_func = interpolation_cache.get(action['original_feature_name'])
      if interp_func is not None:
        current_cdf = float(interp_func(current_value))
      else:
        # Fallback: estimate based on position in range
        if current_value <= min_value:
          current_cdf = 1e-6
        elif current_value >= max_value:
          current_cdf = 1 - 1e-6
        else:
          # Linear interpolation between min and max
          current_cdf = (current_value - min_value) / (max_value - min_value)

    if target_cdf is not None:
      modified[original_feature_idx] = target_value
      if method == 'MPS':
        cost = abs(current_cdf - target_cdf)
      elif method == 'TLPS':
        cost = abs(np.log2((1 - target_cdf) / (1 - current_cdf)))
      return modified, cost
    else:
      # Get target CDF (may not exist if target is outside observed range)
      target_cdf = cdf_lookup.get(target_key)

      if target_cdf is not None:
        # Both values in lookup - use precomputed CDF difference
        if method == 'MPS':
          cost = abs(current_cdf - target_cdf)
        elif method == 'TLPS':
          cost = abs(np.log2((1 - target_cdf) / (1 - current_cdf)))
      else:
        cost = calculate_cdf_cost_value_level(current_value, target_value, cache_entry, interpolation_cache[action['original_feature_name']], method=method)
      # if cost is None:
      #     print(action, current_value, target_value)
      #     cost = 0.0
      if cost > 0:
        modified[original_feature_idx] = target_value

      return modified, cost

def calculate_cdf_cost_value_level(current_value, target_value, cache_entry, interp_func, method='MPS'):
  """
  Calculate cost based on value-level CDF difference for ORDERED features only.
  Uses precomputed CDF lookup for exact values, or interpolates for interval features.
  NOTE: This function should NEVER be called for atomic or categorical features.
  Those types read cdf_cost directly from the cache in their action handlers.
  Args:
      current_value: Current value in the instance
      target_value: Target value after applying action
      cache_entry: Cache entry for the feature group
      interp_func: Interpolation function for interval features
      method: 'MPS' or 'TLPS'
  Returns:
      float: Cost based on CDF difference
  """

  cdf_lookup = cache_entry.get('cdf_lookup', {})
  values_type = cache_entry['values_type']

  # First, try direct lookup (works for small grids where all values are precomputed)
  if values_type == 'integer':
    current_key = str(int(current_value))
    target_key = str(int(target_value))
  else:
    current_key = str(float(current_value))
    target_key = str(float(target_value))

  current_cdf = cdf_lookup.get(current_key)
  target_cdf = cdf_lookup.get(target_key)

  # If current value not in lookup, use interpolation
  if current_cdf is None:
    current_cdf = float(interp_func(current_value))

  # If target value not in lookup, use interpolation
  if target_cdf is None:
    target_cdf = float(interp_func(target_value))

  if method == 'MPS':
    return abs(current_cdf - target_cdf)
  elif method == 'TLPS':
    return abs(np.log2((1 - target_cdf) / (1 - current_cdf)))

class MyTabNetClassifier():
  def __init__(self, feature_types, pretraining_ratio=0.5, max_epochs=1000, patience=50, class_weight='uniform', verbose=0, device_name='auto'):
    # Lazy imports to avoid loading torch/tabnet when only using loss function
    import os
    import torch
    from pytorch_tabnet.pretraining import TabNetPretrainer
    from pytorch_tabnet.tab_model import TabNetClassifier
    from contextlib import redirect_stdout
    
    self.os = os
    self.redirect_stdout = redirect_stdout
    # device_name: 'auto' (auto-detect), 'cuda', 'cuda:0', 'cuda:1', 'cpu', etc.
    if device_name == 'auto':
      device_name = 'cuda' if torch.cuda.is_available() else 'cpu'
    # print(f"tabnet device: {device_name}, torch.cuda.is_available(): {torch.cuda.is_available()}")
    cat_idxs = [d for d in range(len(feature_types)) if feature_types[d]=='B']
    cat_dims = [2] * len(cat_idxs)
    self.pretrainer = TabNetPretrainer(cat_idxs=cat_idxs, cat_dims=cat_dims, optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=2e-2),
                                       scheduler_params={"step_size":50, "gamma":0.9}, scheduler_fn=torch.optim.lr_scheduler.StepLR,
                                       cat_emb_dim=1, mask_type='sparsemax', verbose=verbose, device_name=device_name)
    self.classifier = TabNetClassifier(cat_idxs=cat_idxs, cat_dims=cat_dims, optimizer_fn=torch.optim.Adam, optimizer_params=dict(lr=2e-2),
                                       scheduler_params={"step_size":50, "gamma":0.9}, scheduler_fn=torch.optim.lr_scheduler.StepLR,
                                       cat_emb_dim=1, mask_type='sparsemax', verbose=verbose, device_name=device_name)
    self.torch = torch  # Store for later use
    self.pretraining_ratio = pretraining_ratio
    self.max_epochs = max_epochs
    self.patience = patience
    self.weights = int(class_weight=='balanced')
    self.verbose = bool(verbose)

  def fit(self, X, y, X_vl=None, y_vl=None, eval_metric=['auc']):
    eval_set_pre = [X] if X_vl is None else [X, X_vl]
    eval_set = [(X, y)] if X_vl is None else [(X, y), (X_vl, y_vl)]
    eval_name = ['train'] if X_vl is None else ['train', 'validation']

    if(self.verbose):
      self.pretrainer.fit(X_train=X, eval_set=eval_set_pre, eval_name=eval_name,
                          pretraining_ratio=self.pretraining_ratio, max_epochs=self.max_epochs, patience=self.patience,
                          batch_size=1024, virtual_batch_size=128)
      self.classifier.fit(X_train=X, y_train=y, eval_set=eval_set, eval_name=eval_name, eval_metric=eval_metric,
                          max_epochs=self.max_epochs, patience=self.patience, weights=self.weights,
                          from_unsupervised=self.pretrainer,
                          batch_size=1024, virtual_batch_size=128)
    else:
      with self.redirect_stdout(open(self.os.devnull, 'w')):
        self.pretrainer.fit(X_train=X, eval_set=eval_set_pre, eval_name=eval_name,
                            pretraining_ratio=self.pretraining_ratio, max_epochs=self.max_epochs, patience=self.patience,
                            batch_size=1024, virtual_batch_size=128)
        self.classifier.fit(X_train=X, y_train=y, eval_set=eval_set, eval_name=eval_name, eval_metric=eval_metric,
                            max_epochs=self.max_epochs, patience=self.patience, weights=self.weights,
                            from_unsupervised=self.pretrainer,
                            batch_size=1024, virtual_batch_size=128)
    return self

  def predict(self, X):
    return self.classifier.predict(X)

  def predict_proba(self, X):
    return self.classifier.predict_proba(X)

  def score(self, X, y):
    return (y==self.predict(X)).mean()

  def __getstate__(self):
    """Remove unpicklable module references for serialization."""
    state = self.__dict__.copy()
    # Remove module references that can't be pickled
    state.pop('os', None)
    state.pop('redirect_stdout', None)
    state.pop('torch', None)
    return state

  def __setstate__(self, state):
    """Restore module references after deserialization."""
    self.__dict__.update(state)
    # Restore module references
    import os
    import torch
    from contextlib import redirect_stdout
    self.os = os
    self.redirect_stdout = redirect_stdout
    self.torch = torch

class CompactArrayEncoder(json.JSONEncoder):
  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self.array_regex = re.compile(r'\[\s*\n\s*(.*?)\n\s*\]', re.DOTALL)

  def encode(self, o):
    encoded_string = super().encode(o)
    def remove_inner_newlines_and_spaces(match):
      content = match.group(1).strip()
      condensed_content = content.replace('\n', '').replace(' ', '').replace(',', ', ')
      return '[' + condensed_content + ']'
    return self.array_regex.sub(remove_inner_newlines_and_spaces, encoded_string)

class CDF():
  def __init__(self, dataset, model, fold, max_candidates=50):
    import os
    import pandas as pd
    from scipy.interpolate import interp1d
    from scipy.stats import gaussian_kde as kde
    def generate_grid(X_feature, feature_type='C'):
      if feature_type == 'B':
        # binary (0, 1)
        return np.array([0, 1])

      X_min = X_feature.min()
      X_max = X_feature.max()

      if feature_type == 'I':
        # integer
        return np.arange(X_min, X_max + 1, 1)

      # continuous
      step = (X_max - X_min) / max_candidates
      return np.arange(X_min, X_max + step, step)
    def compute_cdf_function(grid, X_feature, l_buff=1e-6, r_buff=1e-6):
      # Step 1: Estimate PDF using Gaussian KDE
      kde_estimator = kde(X_feature)
      pdf = kde_estimator(grid)
      # Step 2: Compute raw CDF via cumulative sum
      cdf_raw = np.cumsum(pdf)
      # Step 3: Normalize CDF to [0, 1] with buffers
      total = cdf_raw[-1] + l_buff + r_buff
      cdf = (l_buff + cdf_raw) / total
      # Step 4: Create interpolation function
      return interp1d(
        x=grid,
        y=cdf,
        copy=False,
        fill_value=(l_buff, 1.0 - r_buff),
        bounds_error=False,
        assume_sorted=False
      )
    def compute_value_cdf_kde(cdf_func, sorted_unique_values, feature_type='C'):
      cdf_dict = {}
      for val in sorted_unique_values:
        key = str(float(val)) if feature_type == 'C' else str(int(val))
        cdf_dict[key] = float(cdf_func(val))
      return cdf_dict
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
      column_values = df.iloc[:, original_feature_idx].values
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
      feature_type = group_data['subtype']

      if feature_type == 'categorical':
        # Categorical feature (multiple binary columns)
        # Each binary column becomes a separate entry in the cache
        original_feature_indices = group_data['original_features']
        # For categorical features, each binary column has values 0 or 1
        # We create a separate cache entry for each binary column
        for idx in original_feature_indices:
          # Get the column name from the CSV
          column_name = df.columns[idx]
          column_values = df.iloc[:, idx].values
          # Binary features should only have values 0 and 1
          unique_values = np.unique(column_values)
          grid = generate_grid(column_values, feature_type='B')
          cdf_func = compute_cdf_function(grid, column_values)
          cdf_dict = compute_value_cdf_kde(
            cdf_func,
            unique_values,
            feature_type='B'
          )
          self.value_cdf_cache[column_name] = {
            'original_feature': idx,
            'subtype': 'categorical',
            'values_type': group_data['values_type'],
            'cdf_lookup': cdf_dict,
            'mps_cost': abs(cdf_dict['0'] - cdf_dict['1']),
            'tlps_cost': abs(np.log2((1 - cdf_dict['1']) / (1 - cdf_dict['0']))),
            'cdf_func': cdf_func
          }
      else:
        original_feature_idx = group_data['original_feature']
        column_values = df.iloc[:, original_feature_idx].values
        unique_values = np.unique(column_values)
        # Get feature metadata from context
        values_type = group_data['values_type']
        feature_type = 'I' if values_type == 'integer' else 'C'
        grid = generate_grid(column_values, feature_type=feature_type)
        cdf_func = compute_cdf_function(grid, column_values)
        cdf_dict = compute_value_cdf_kde(
          cdf_func,
          unique_values,
          feature_type=feature_type
        )
        # Store min/max as integer or float based on values_type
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
    output_file = os.path.join(model_dir, 'value_cdf_cache.json')
    serializable_cache = {k: {kk: vv for kk, vv in v.items() if kk != 'cdf_func'} for k, v in self.value_cdf_cache.items()}
    open(output_file, 'w').write(json.dumps(serializable_cache, cls=CompactArrayEncoder, indent=2))

  def cost(self, feature_name, current_value, target_value, method='MPS'):
    cache_entry = self.value_cdf_cache[feature_name]
    values_type = cache_entry['values_type']

    if values_type == 'binary':
      cost = cache_entry['mps_cost'] if method == 'MPS' else cache_entry['tlps_cost']
      return cost, target_value

    cdf_lookup = cache_entry['cdf_lookup']
    current_cdf = cdf_lookup.get(str(current_value))

    # If current value not in lookup, use interpolation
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





