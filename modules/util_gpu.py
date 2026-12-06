import contextlib
import warnings
import util as _util
from util import *  # noqa: F401,F403
from typing import Optional

try:
    # noinspection PyPackageRequirements
    import cupy as _cp
except ImportError:
    _cp = None

_KDE_CHUNK_ELEMS = 50_000_000
_numpy_kde = False  # True inside numpy_kde(): the KDE in NumPy although CuPy is there


@contextlib.contextmanager
def numpy_kde():
    # the CDF's KDE in NumPy on the CPU, also when CuPy is installed (cache_cpu.py: CuPy may be there without a usable
    # GPU; cache_metal.py: no CUDA): the KDE leaves CuPy alone for the block
    global _numpy_kde
    saved, _numpy_kde = _numpy_kde, True
    try:
        yield
    finally:
        _numpy_kde = saved


def _kde_pdf_on_grid(x_feature, grid):
    from scipy.stats import gaussian_kde as kde
    x_feature = np.asarray(x_feature, dtype=np.float64)
    k = kde(x_feature)
    var = float(k.covariance[0, 0])
    n = x_feature.shape[0]
    uniq, counts = np.unique(x_feature, return_counts=True)
    grid = np.asarray(grid, dtype=np.float64)
    norm = 1.0 / (n * np.sqrt(2.0 * np.pi * var))
    inv2v = -0.5 / var
    step = max(1, _KDE_CHUNK_ELEMS // max(1, len(uniq)))
    if _cp is not None and not _numpy_kde:
        u = _cp.asarray(uniq)
        c = _cp.asarray(counts.astype(np.float64))
        g_all = _cp.asarray(grid)
        out = _cp.empty(len(grid), dtype=_cp.float64)
        for s in range(0, len(grid), step):
            g = g_all[s:s + step]
            d = g[:, None] - u[None, :]
            out[s:s + step] = (_cp.exp(d * d * inv2v) * c[None, :]).sum(axis=1)
        return _cp.asnumpy(out) * norm
    out = np.empty(len(grid), dtype=np.float64)
    for s in range(0, len(grid), step):
        g = grid[s:s + step]
        d = g[:, None] - uniq[None, :]
        out[s:s + step] = (np.exp(d * d * inv2v) * counts[None, :]).sum(axis=1)
    return out * norm


class MyTabNetClassifier(_util.MyTabNetClassifier):
  def __init__(self, *args, batch_size=8192, virtual_batch_size=1024, **kwargs):
    super().__init__(*args, **kwargs)
    self.batch_size = batch_size
    self.virtual_batch_size = virtual_batch_size

  def fit(self, x: np.ndarray, y, x_vl=None, y_vl=None, eval_metric=None):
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

    batch_size = max(1, min(self.batch_size, effective_n))
    virtual_batch_size = max(1, min(self.virtual_batch_size, batch_size))

    def run():
      self.pretrainer.fit(X_train=x, eval_set=eval_set_pre, eval_name=eval_name,
                          pretraining_ratio=self.pretraining_ratio, max_epochs=self.max_epochs, patience=self.patience,
                          batch_size=batch_size, virtual_batch_size=virtual_batch_size, num_workers=self.num_workers)
      self.classifier.fit(X_train=x, y_train=y, eval_set=eval_set, eval_name=eval_name, eval_metric=eval_metric,
                          max_epochs=self.max_epochs, patience=self.patience, weights=self.weights,
                          from_unsupervised=self.pretrainer,
                          batch_size=batch_size, virtual_batch_size=virtual_batch_size, num_workers=self.num_workers)

    with warnings.catch_warnings(record=False):
      # informational messages emitted by pytorch_tabnet on every fit
      warnings.filterwarnings('ignore', message='Best weights from best epoch are automatically used!')
      warnings.filterwarnings('ignore', message='Loading weights from unsupervised pretraining')
      if self.verbose:
        run()
      else:
        with self.redirect_stdout(open(self.os.devnull, 'w')):
          run()
    return self


class CDF(_util.CDF):
  def __init__(self, dataset, model, fold, max_candidates=50):
    import pandas as pd
    from scipy.interpolate import interp1d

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
      pdf = _kde_pdf_on_grid(x_feature, grid_points)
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
      values = np.asarray(cdf_fn(sorted_unique_values), dtype=np.float64)
      if feature_type == 'C':
        keys = [str(float(v)) for v in sorted_unique_values]
      else:
        keys = [str(int(v)) for v in sorted_unique_values]
      return {k: float(v) for k, v in zip(keys, values)}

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
      unique_values = np.unique(column_values)
      grid = generate_grid(unique_values, feature_type='B')
      cdf_func = compute_cdf_function(grid, column_values)
      cdf_dict = compute_value_cdf_kde(cdf_func, unique_values, feature_type='B')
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
      subtype = group_data['subtype']
      if subtype == 'categorical':
        original_feature_indices = group_data['original_features']
        precomputed_mps_costs = group_data.get('mps_cost', None)
        for enum_idx, idx in enumerate(original_feature_indices):
          column_name = df.columns[idx]
          column_values = df.iloc[:, idx].to_numpy()
          unique_values = np.unique(column_values)
          grid = generate_grid(column_values, feature_type='B')
          cdf_func = compute_cdf_function(grid, column_values)
          cdf_dict = compute_value_cdf_kde(cdf_func, unique_values, feature_type='B')
          if precomputed_mps_costs is not None and enum_idx < len(precomputed_mps_costs):
            mps_cost = precomputed_mps_costs[enum_idx]
          else:
            mps_cost = abs(cdf_dict['0'] - cdf_dict['1'])
          self.value_cdf_cache[column_name] = {
            'original_feature': idx,
            'subtype': 'categorical',
            'values_type': group_data['values_type'],
            'cdf_lookup': cdf_dict,
            'mps_cost': mps_cost,
            'tlps_cost': abs(np.log2((1 - cdf_dict['1']) / (1 - cdf_dict['0']))),
            'cdf_func': cdf_func
          }
      else:
        original_feature_idx = group_data['original_feature']
        column_values = df.iloc[:, original_feature_idx].to_numpy()
        unique_values = np.unique(column_values)
        values_type = group_data['values_type']
        grid_type = 'I' if values_type == 'integer' else 'C'
        grid = generate_grid(column_values, feature_type=grid_type)
        cdf_func = compute_cdf_function(grid, column_values)
        cdf_dict = compute_value_cdf_kde(cdf_func, unique_values, feature_type=grid_type)
        if values_type == 'integer':
          min_val = int(unique_values.min())
          max_val = int(unique_values.max())
        else:
          min_val = float(unique_values.min())
          max_val = float(unique_values.max())
        self.value_cdf_cache[group_name] = {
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
    # for debug using query.py
    # output_file = os.path.join(model_dir, 'value_cdf_cache.json')
    # serializable_cache = {k: {kk: vv for kk, vv in v.items() if kk != 'cdf_func'} for k, v in self.value_cdf_cache.items()}
    # open(output_file, 'w').write(json.dumps(serializable_cache, cls=CompactArrayEncoder, indent=2))

  @staticmethod
  def _lookup(cdf_lookup, value, values_type) -> Optional[float]:
    v = cdf_lookup.get(str(value))
    if v is None and values_type == 'integer':
      fv = float(value)
      if fv.is_integer():
        v = cdf_lookup.get(str(int(fv)))
    return None if v is None else float(v)

  def cost(self, feature_name, current_value, target_value, method='MPS'):
    cache_entry = self.value_cdf_cache[feature_name]
    values_type = cache_entry['values_type']

    if values_type == 'binary':
      cost = cache_entry['mps_cost'] if method == 'MPS' else cache_entry['tlps_cost']
      return cost, target_value

    cdf_lookup = cache_entry['cdf_lookup']
    looked_up = self._lookup(cdf_lookup, current_value, values_type)
    current_cdf = looked_up if looked_up is not None else float(cache_entry['cdf_func'](current_value))

    clamped_target = target_value
    looked_up = self._lookup(cdf_lookup, target_value, values_type)
    if looked_up is not None:
      target_cdf = looked_up
    else:
      min_value = cache_entry['min_value']
      max_value = cache_entry['max_value']
      if target_value > max_value:
        clamped_target = max_value
        target_cdf = 1 - 1e-6
      elif target_value < min_value:
        clamped_target = min_value
        target_cdf = 1e-6
      else:
        target_cdf = float(cache_entry['cdf_func'](target_value))

    cost = abs(current_cdf - target_cdf) if method == 'MPS' else abs(np.log2((1 - target_cdf) / (1 - current_cdf)))
    return cost, clamped_target
