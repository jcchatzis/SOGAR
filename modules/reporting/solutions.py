import json
import math
import os

# solutions.json: a STreeD run's solutions (written by streed.run_recourse into the result folder), the input of the
# report (top_10_solutions.md, results.md with WRITE_RESULTS_MD), the plots and stats.py. Per solution, as cstreed.solve_recourse returns
# them: depth, num_nodes, train_score and test_score (total cost + flip failures over the instances), average_path_length,
# tree (the tree string), and per leaf from left to right (leaf_costs on the train data, test_leaf_costs on the test
# data) its action_id, cost (summed over the leaf's instances), flip (the number of flip failures) and num_instances
SOLUTIONS_FILE = 'solutions.json'
FORMAT = 1


def solutions_record(result, **run):
    """The solutions.json content of a cstreed.solve_recourse result; run: what identifies the run (dataset, model,
    fold, task, max_depth, ...), stored as given"""
    solutions = []
    for i, sol in enumerate(result['solutions']):
        solutions.append({
            'id': i,
            'depth': sol['depth'],
            'num_nodes': sol['num_nodes'],
            'train_score': sol['train_score'],
            'test_score': sol['test_score'],
            'average_path_length': sol['average_path_length'],
            'tree': sol['tree_string'],
            'leaf_costs': [_leaf(leaf) for leaf in sol['leaf_costs']],
            'test_leaf_costs': [_leaf(leaf) for leaf in sol['test_leaf_costs']],
        })
    return {
        'format': FORMAT,
        **run,
        'n_train': result['n_train'],
        'n_test': result['n_test'],
        'time': result['time'],
        'clocks_for_solve': result['clocks_for_solve'],
        'is_optimal': result['is_optimal'],
        'best_index': result['best_index'],
        'solutions': solutions,
    }


def _leaf(leaf):
    return {'action_id': leaf['action_id'], 'cost': leaf['cost'], 'flip': leaf['flip'],
            'num_instances': leaf['num_instances']}


def write_solutions(path, record):
    # strict JSON: a non-finite number would be written as NaN/Infinity, which other JSON readers reject
    with open(path + '.tmp', 'w') as f:
        json.dump(record, f, indent=1, allow_nan=False)
        f.write('\n')
    os.replace(path + '.tmp', path)


def load_solutions(path):
    with open(path) as f:
        record = json.load(f)
    if record.get('format') != FORMAT:
        raise ValueError(f"{path}: format {record.get('format')}, expected {FORMAT}")
    return record


def leaf_rates(leaves):
    """Per leaf (same order) the averages over its instances, for the tree drawings: cost and flip_failure_rate per
    instance (NaN for a leaf without instances)"""
    rates = []
    for leaf in leaves:
        n = leaf['num_instances']
        rates.append({'action_id': leaf['action_id'],
                      'cost': leaf['cost'] / n if n else math.nan,
                      'flip_failure_rate': leaf['flip'] / n if n else math.nan,
                      'num_instances': n})
    return rates


def _averages(leaves):
    # cost and flip failure per instance over all leaves, None without instances
    n = sum(leaf['num_instances'] for leaf in leaves)
    if n == 0:
        return None, None, None
    cost = sum(leaf['cost'] for leaf in leaves) / n
    flip = sum(leaf['flip'] for leaf in leaves) / n
    return cost, flip, cost + flip


def solution_metrics(sol):
    """A solution's averages per instance: train_cost, train_flip, train_invalidity (cost + flip failure) and the same
    on the test data; None where there are no instances (all train values None also without train leaves)"""
    train_cost, train_flip, train_invalidity = _averages(sol['leaf_costs'])
    if sol['leaf_costs'] and train_cost is None:
        train_cost = train_flip = train_invalidity = 0.0
    test_cost, test_flip, test_invalidity = _averages(sol['test_leaf_costs'])
    return {'id': sol['id'], 'depth': sol['depth'], 'nodes': sol['num_nodes'],
            'avg_path_length': sol['average_path_length'],
            'train_cost': train_cost, 'train_flip': train_flip, 'train_invalidity': train_invalidity,
            'test_cost': test_cost, 'test_flip': test_flip, 'test_invalidity': test_invalidity}


def record_metrics(record):
    """solution_metrics of the solutions with train values, in solution order"""
    metrics = [solution_metrics(sol) for sol in record['solutions']]
    return [m for m in metrics if m['train_invalidity'] is not None]


def rank_by_train_invalidity(metrics):
    """Best train invalidity first (ties: the given order)"""
    return sorted(metrics, key=lambda m: m['train_invalidity'])
