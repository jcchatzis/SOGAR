import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import graphviz
import pandas as pd
from reporting.solutions import leaf_rates, rank_by_train_invalidity, record_metrics, solution_metrics as metrics_of_solution

# results.md with every solution (several MB per fold) is built but not written; True writes it again.
# top_10_solutions.md is cut out of the same text and is always written.
WRITE_RESULTS_MD = False

# The tree plots (graphviz `dot`, ~0.22 s each) all start before the text is written and run in parallel; each
# section then waits for its own plot and writes the same text as before. SOGAR_PARALLEL_TREES=0: one after another
# inside the loop (attrition fold 8: 10 plots 2.2 s one after another, 2026-11-10)
PARALLEL_TREES = os.environ.get('SOGAR_PARALLEL_TREES', '1') != '0'

def load_actions(actions_file):
    with open(actions_file, 'r') as f:
        actions_data = json.load(f)
    actions = {}
    for idx in sorted(actions_data.keys(), key=lambda x: int(x) if x.isdigit() else 0):
        actions[int(idx)] = actions_data[idx]
    return actions

DATASETS_FILE = os.path.join(os.path.dirname(str(__file__)), '..', '..', 'metadata', 'datasets.json')

def n_folds(dataset_name):
    # the configured fold count, not the f<k> folders that happen to exist yet
    with open(DATASETS_FILE, 'r') as f:
        return json.load(f)[dataset_name]['n_folds']

def load_context(context_file):
    with open(context_file, 'r') as f:
        return json.load(f)

def get_dataset_statistics_from_train_log(train_log_path):
    with open(train_log_path, 'r') as f:
        log_text = f.read()
    def _find_int(patterns):
        for pat in patterns:
            m = re.search(pat, log_text, re.IGNORECASE | re.MULTILINE)
            if m:
                try:
                    return int(m.group(1))
                except ValueError:
                    continue
        return None

    def _find_float(patterns):
        for pat in patterns:
            m = re.search(pat, log_text, re.IGNORECASE | re.MULTILINE)
            if m:
                try:
                    val = float(m.group(1))
                    if val > 1.0:
                        val = val / 100.0
                    return val
                except ValueError:
                    continue
        return None

    stats = {
        'num_rows': None,
        'num_features': None,
        'target_name': None,
        'target_0_count': None,
        'target_1_count': None,
        'train_size': None,
        'test_size': None,
        'train_size_pct': None,
        'test_size_pct': None,
        'train_accuracy': None,
        'test_accuracy': None,
        'train_predicted_1': None,
        'test_predicted_1': None,
    }

    dataset_dims_match = re.search(
        r'^\s*Dataset\s*:\s*([A-Za-z0-9_\-]+)\s*\(\s*(\d+)\s*[x×]\s*(\d+)\s*\)\s*$',
        log_text,
        re.IGNORECASE | re.MULTILINE,
    )
    if dataset_dims_match:
        stats['num_rows'] = int(dataset_dims_match.group(2))
        stats['num_features'] = int(dataset_dims_match.group(3))

    target_match = re.search(
        r'^\s*Target\s*:\s*([A-Za-z0-9_\-]+)\s*\(\s*0\s*=\s*(\d+)\s*,\s*1\s*=\s*(\d+)\s*\)\s*$',
        log_text,
        re.IGNORECASE | re.MULTILINE,
    )
    if target_match:
        stats['target_name'] = target_match.group(1).strip()
        stats['target_0_count'] = int(target_match.group(2))
        stats['target_1_count'] = int(target_match.group(3))

    stats['train_size'] = _find_int([
        r'^\s*Train\s*size\s*:\s*(\d+)\s*$',
        r'^\s*Train\s*samples\s*:\s*(\d+)\s*$',
        r'\btrain\b\s*[:=]\s*(\d+)\s*(?:rows|samples)\b',
    ])

    train_size_pct_match = re.search(
        r'^\s*Train\s*size\s*:\s*(\d+)\s*\(\s*([0-9]*\.?[0-9]+)\s*%\s*\)\s*$',
        log_text,
        re.IGNORECASE | re.MULTILINE,
    )
    if train_size_pct_match:
        stats['train_size'] = int(train_size_pct_match.group(1))
        stats['train_size_pct'] = float(train_size_pct_match.group(2))

    stats['test_size'] = _find_int([
        r'^\s*Test\s*size\s*:\s*(\d+)\s*$',
        r'^\s*Test\s*samples\s*:\s*(\d+)\s*$',
        r'\btest\b\s*[:=]\s*(\d+)\s*(?:rows|samples)\b',
    ])

    test_size_pct_match = re.search(
        r'^\s*Test\s*size\s*:\s*(\d+)\s*\(\s*([0-9]*\.?[0-9]+)\s*%\s*\)\s*$',
        log_text,
        re.IGNORECASE | re.MULTILINE,
    )
    if test_size_pct_match:
        stats['test_size'] = int(test_size_pct_match.group(1))
        stats['test_size_pct'] = float(test_size_pct_match.group(2))

    stats['train_accuracy'] = _find_float([
        r'^\s*Train\s*accuracy\s*[:=]\s*([0-9]*\.?[0-9]+)\s*%?\s*$',
        r'^\s*Train\s*acc(?:uracy)?\s*[:=]\s*([0-9]*\.?[0-9]+)\s*%?\s*$',
        r'\btrain\s*acc(?:uracy)?\b\s*[:=]\s*([0-9]*\.?[0-9]+)\s*%?\b',
    ])

    stats['test_accuracy'] = _find_float([
        r'^\s*Test\s*accuracy\s*[:=]\s*([0-9]*\.?[0-9]+)\s*%?\s*$',
        r'^\s*Test\s*acc(?:uracy)?\s*[:=]\s*([0-9]*\.?[0-9]+)\s*%?\s*$',
        r'\btest\s*acc(?:uracy)?\b\s*[:=]\s*([0-9]*\.?[0-9]+)\s*%?\b',
    ])

    stats['train_predicted_1'] = _find_int([
        r'^\s*Train\s+predicted\s*=\s*1\s*:\s*(\d+)\s*$',
        r'^\s*Train\s+predicted=1\s*:\s*(\d+)\s*$',
    ])

    stats['test_predicted_1'] = _find_int([
        r'^\s*Test\s+predicted\s*=\s*1\s*:\s*(\d+)\s*$',
        r'^\s*Test\s+predicted=1\s*:\s*(\d+)\s*$',
    ])
    if all(v is None for v in stats.values()):
        return None
    return stats

def build_feature_name_map(context, dataset_dir=None):
    feature_names = {}
    for group_name, group_data in context.get('feature_groups', {}).items():
        features = group_data.get('features', [])
        descriptions = group_data.get('description', [])
        
        for feat_idx, desc in zip(features, descriptions):
            feature_names[feat_idx] = desc
    for feat_idx_key, feat_data in context.get('atomic_features', {}).items():
        desc = feat_data.get('description', '')
        feat_idx = feat_data.get('feature', int(feat_idx_key))
        feature_names[feat_idx] = desc
    binarized_csv = os.path.join(dataset_dir, 'binarized.csv')
    df = pd.read_csv(binarized_csv, nrows=0)
    columns = df.columns.tolist()
    for idx, col_name in enumerate(columns):
        if col_name.lower() not in ['attrition', 'target']:
            if idx not in feature_names:
                feature_names[idx] = col_name
    return feature_names

class TreeNode:
    def __init__(self, node_id, is_leaf=True):
        self.node_id = node_id
        self.is_leaf = is_leaf
        self.left = None
        self.right = None
        self.leaf_index = None  # leaves: position from the left (number_leaves), the key of the leaf costs

def escape_html(text):
    text = (text or '')
    text = text.replace('&', '&amp;')
    text = text.replace('<', '&lt;')
    text = text.replace('>', '&gt;')
    text = text.replace('[', '&#91;')
    text = text.replace(']', '&#93;')
    text = text.replace('"', '&quot;')
    return text

def split_on_and(text):
    parts = [p.strip() for p in re.split(r'\b(?:AND|and)\b', text or '') if p.strip()]
    return parts if parts else [text or '']

def expand_action_text(action_text, step_sizes):
    pattern1 = r'([A-Za-z0-9_]+)\s*([+\-]{1,2})\s*(\d+)\b'
    def repl1(m):
        fname = m.group(1)
        op = m.group(2)
        steps = int(m.group(3))
        size = step_sizes.get(fname, 1.0)
        return f'{fname} {op}{(steps * size):.4g}'
    s = re.sub(pattern1, repl1, action_text or '')
    if s == (action_text or ''):
        for feat, sz in (step_sizes or {}).items():
            if feat in (action_text or ''):
                def repl2(m):
                    return f'{m.group(1)}{(int(m.group(2)) * sz):.4g}'
                s = re.sub(r'([+\-])\s*(\d+)\b', repl2, s, count=1)
                break
    return s

def extract_step_sizes_from_context(context):
    step_sizes = {}
    if not isinstance(context, dict):
        return step_sizes
    top = context.get('step_size')
    if isinstance(top, dict):
        for k, v in top.items():
            if isinstance(v, (int, float)):
                step_sizes[k] = float(v)
        return step_sizes
    for key, val in context.items():
        if isinstance(val, dict) and 'step_size' in val:
            ss = val.get('step_size')
            if isinstance(ss, (int, float)):
                step_sizes[key] = float(ss)
    return step_sizes

def add_node_to_graph(dot, node, node_counter, actions, feature_names=None, leaf_costs=None, test_leaf_costs=None, step_sizes=None):
    if feature_names is None:
        feature_names = {}
    if leaf_costs is None:
        leaf_costs = {}
    if test_leaf_costs is None:
        test_leaf_costs = {}
    if step_sizes is None:
        step_sizes = {}
    if node is None:
        return node_counter
    current_id = node_counter[0]
    node_counter[0] += 1
    if node.is_leaf:
        action_name = actions.get(node.node_id, {}).get('name', f'Action_{node.node_id}')
        action_name = action_name.replace(' -> ', ' → ')
        expanded_text = expand_action_text(action_name, step_sizes)
        action_parts = split_on_and(expanded_text)
        action_text = '<BR/>'.join(escape_html(part) for part in action_parts)
        label_parts = [f"<B>Action {node.node_id}</B>", f"<I>{action_text}</I>"]
        if node.leaf_index in leaf_costs:
            cost = leaf_costs[node.leaf_index]['cost']
            flip_rate = leaf_costs[node.leaf_index]['flip_failure_rate']
            num_inst = leaf_costs[node.leaf_index].get('num_instances', 0)
            label_parts.append(
                f"<FONT POINT-SIZE='9' COLOR='#0066CC'>train: c={cost:.4f}, f={flip_rate:.4f}, n={num_inst}</FONT>"
            )
        if node.leaf_index in test_leaf_costs:
            test_cost = test_leaf_costs[node.leaf_index]['cost']
            test_flip_rate = test_leaf_costs[node.leaf_index]['flip_failure_rate']
            test_num_inst = test_leaf_costs[node.leaf_index].get('num_instances', 0)
            label_parts.append(
                f"<FONT POINT-SIZE='9' COLOR='#CC0000'>test: c={test_cost:.4f}, f={test_flip_rate:.4f}, n={test_num_inst}</FONT>"
            )
        label = '<BR/>'.join(label_parts)
        dot.node(
            str(current_id),
            f"<{label}>",
            shape='box',
            style='rounded,filled',
            fillcolor='#E8F5E9',
            color='#2E7D32',
            penwidth='2.0',
            fontname='Arial',
            fontsize='10',
        )
    else:
        feature_name = feature_names.get(node.node_id, f'Feature_{node.node_id}')
        feature_parts = split_on_and(feature_name)
        feature_label = '<BR/>'.join(escape_html(part) for part in feature_parts)
        label = f"<B>Feature {node.node_id}</B><BR/>{feature_label}"
        dot.node(
            str(current_id),
            f"<{label}>",
            shape='box',
            style='rounded,filled',
            fillcolor='#E3F2FD',
            color='#1565C0',
            penwidth='2.0',
            fontname='Arial',
            fontsize='11',
        )

        if node.left:
            left_id = node_counter[0]
            node_counter = add_node_to_graph(
                dot,
                node.left,
                node_counter,
                actions,
                feature_names=feature_names,
                leaf_costs=leaf_costs,
                test_leaf_costs=test_leaf_costs,
                step_sizes=step_sizes,
            )
            dot.edge(
                str(current_id),
                str(left_id),
                label='  0  ',
                color='#D32F2F',
                fontcolor='#D32F2F',
                fontsize='10',
                fontname='Arial Bold',
                penwidth='1.5',
            )

        if node.right:
            right_id = node_counter[0]
            node_counter = add_node_to_graph(
                dot,
                node.right,
                node_counter,
                actions,
                feature_names=feature_names,
                leaf_costs=leaf_costs,
                test_leaf_costs=test_leaf_costs,
                step_sizes=step_sizes,
            )
            dot.edge(
                str(current_id),
                str(right_id),
                label='  1  ',
                color='#388E3C',
                fontcolor='#388E3C',
                fontsize='10',
                fontname='Arial Bold',
                penwidth='1.5',
            )

    return node_counter


def extract_leaf_action_ids(node):
    if node is None:
        return []
    if node.is_leaf:
        return [node.node_id]
    leaf_ids = []
    if node.left:
        leaf_ids.extend(extract_leaf_action_ids(node.left))
    if node.right:
        leaf_ids.extend(extract_leaf_action_ids(node.right))
    return leaf_ids

def extract_decision_feature_ids(node):
    if node is None or node.is_leaf:
        return []
    feature_ids = [node.node_id]
    if node.left:
        feature_ids.extend(extract_decision_feature_ids(node.left))
    if node.right:
        feature_ids.extend(extract_decision_feature_ids(node.right))
    return feature_ids

def parse_tree_to_structure(tree_str):
    tree_str = tree_str.strip()
    if ',' not in tree_str:
        node_id = int(tree_str.strip('[]'))
        return TreeNode(node_id, is_leaf=True)
    match = re.match(r'\[(\d+),(.+)]$', tree_str)
    if not match:
        return None
    root_id = int(match.group(1))
    remaining = match.group(2)
    bracket_count = 0
    split_pos = -1
    for i, char in enumerate(remaining):
        if char == '[':
            bracket_count += 1
        elif char == ']':
            bracket_count -= 1
        elif char == ',' and bracket_count == 0:
            split_pos = i
            break
    if split_pos == -1:
        return None
    left_str = remaining[:split_pos].strip()
    right_str = remaining[split_pos+1:].strip()
    root = TreeNode(root_id, is_leaf=False)
    root.left = parse_tree_to_structure(left_str)
    root.right = parse_tree_to_structure(right_str)
    return root

def number_leaves(node, next_index=0):
    """Sets leaf_index on the leaves, left to right (the order of a solution's leaf_costs); returns the leaf count"""
    if node is None:
        return next_index
    if node.is_leaf:
        node.leaf_index = next_index
        return next_index + 1
    return number_leaves(node.right, number_leaves(node.left, next_index))

def generate_ascii_tree(node, actions, prefix="", is_left=True, is_root=True, feature_names=None, leaf_costs=None, test_leaf_costs=None):
    if node is None:
        return ""
    if feature_names is None:
        feature_names = {}
    if leaf_costs is None:
        leaf_costs = {}
    if test_leaf_costs is None:
        test_leaf_costs = {}
    result = ""
    if is_root:
        connector = ""
        node_prefix = ""
    else:
        connector = "├── " if is_left else "└── "
        node_prefix = prefix
    if node.is_leaf:
        action_name = actions.get(node.node_id, {}).get('name', f'Action_{node.node_id}')
        action_name = action_name.replace(' -> ', ' → ')
        result += f"{node_prefix}{connector}🎯 Action {node.node_id}: {action_name}\n"
        info_prefix = node_prefix + ("│   " if is_left and not is_root else "    ")
        if node.leaf_index in leaf_costs:
            cost = leaf_costs[node.leaf_index]['cost']
            flip_rate = leaf_costs[node.leaf_index]['flip_failure_rate']
            num_inst = leaf_costs[node.leaf_index].get('num_instances', 0)
            result += f"{info_prefix}    train c={cost:.4f}, f={flip_rate:.4f}, n={num_inst}\n"
        if node.leaf_index in test_leaf_costs:
            test_cost = test_leaf_costs[node.leaf_index]['cost']
            test_flip_rate = test_leaf_costs[node.leaf_index]['flip_failure_rate']
            test_num_inst = test_leaf_costs[node.leaf_index].get('num_instances', 0)
            result += f"{info_prefix}    test  c={test_cost:.4f}, f={test_flip_rate:.4f}, n={test_num_inst}\n"
    else:
        feature_name = feature_names.get(node.node_id, f'Feature_{node.node_id}')
        result += f"{node_prefix}{connector}🔀 Feature {node.node_id}: {feature_name}\n"
        if is_root:
            child_prefix = ""
        else:
            child_prefix = prefix + ("│   " if is_left else "    ")
        if node.left:
            result += generate_ascii_tree(node.left, actions, child_prefix, True, False, feature_names, leaf_costs, test_leaf_costs)
        if node.right:
            result += generate_ascii_tree(node.right, actions, child_prefix, False, False, feature_names, leaf_costs, test_leaf_costs)
    return result

def generate_graphviz_tree(node, actions, feature_names=None, leaf_costs=None, test_leaf_costs=None, step_sizes=None, dataset_name=None, model_name=None, fold=None, solution_id=None):
    if feature_names is None:
        feature_names = {}
    if leaf_costs is None:
        leaf_costs = {}
    if test_leaf_costs is None:
        test_leaf_costs = {}
    if step_sizes is None:
        step_sizes = {}
    dot = graphviz.Digraph(comment=f'Solution {solution_id}' if solution_id is not None else 'Decision Tree')
    dot.attr(rankdir='TB')
    dot.attr(
        'graph',
        bgcolor='white',
        dpi='300',
        fontname='Arial',
        fontsize='14',
        label=(
            f"Solution {solution_id} - Decision Tree\n{dataset_name} | {model_name} | fold={fold}"
            if solution_id is not None and dataset_name is not None and model_name is not None and fold is not None
            else ''
        ),
        labelloc='t',
        labeljust='c',
        pad='0.5',
        ranksep='0.75',
        nodesep='0.5',
    )
    dot.attr('node', fontname='Arial', fontsize='10', margin='0.2,0.1')
    node_counter = [0]
    add_node_to_graph(
        dot,
        node,
        node_counter,
        actions,
        feature_names=feature_names,
        leaf_costs=leaf_costs,
        test_leaf_costs=test_leaf_costs,
        step_sizes=step_sizes,
    )
    return dot

def generate_markdown_report(output_file: str, record, actions, context, dataset_name, model_name=None, dataset_dir=None, streed_params=None, fold=1):
    """Builds results.md from a solutions record (reporting.solutions), written only with WRITE_RESULTS_MD; returns
    the header (everything before the solutions) and per solution id its section, for top_10_solutions.md"""
    feature_names = build_feature_name_map(context, dataset_dir=dataset_dir)
    train_log_path = os.path.join(dataset_dir, model_name, f'f{fold}', 'train.log')
    dataset_stats = get_dataset_statistics_from_train_log(train_log_path)
    if dataset_stats is None:
        raise RuntimeError(f"No dataset statistics found in {train_log_path}")
    def _fmt(v, spec):
        return 'n/a' if v is None else format(v, spec)
    with io.StringIO() as f:
        f.write(f"# SOGAR Actionable Recourse Optimization Results\n\n")
        f.write(f"**Dataset**: {dataset_name} ({dataset_stats['num_rows']} x {dataset_stats['num_features']})\n\n")
        f.write(f"**Target**: {dataset_stats['target_name']} (0 = {dataset_stats['target_0_count']}, 1 = {dataset_stats['target_1_count']})\n\n")
        f.write(f"**Train size**: {dataset_stats['train_size']} ({_fmt(dataset_stats['train_size_pct'], '.1f')}%)\n\n")
        f.write(f"**Test size**: {dataset_stats['test_size']} ({_fmt(dataset_stats['test_size_pct'], '.1f')}%)\n\n")
        f.write(f"**Train accuracy**: {_fmt(dataset_stats['train_accuracy'], '.4f')}\n\n")
        f.write(f"**Test accuracy**: {_fmt(dataset_stats['test_accuracy'], '.4f')}\n\n")
        f.write(f"**Train predicted=1**: {dataset_stats['train_predicted_1']}\n\n")
        f.write(f"**Test predicted=1**: {dataset_stats['test_predicted_1']}\n\n")
        f.write(f"**Actions**: {len(actions):,}\n\n")
        f.write(f"**Model**: {model_name}\n\n")
        f.write(f"**Fold**: {fold} from {n_folds(dataset_name)}\n\n")
        if streed_params:
            f.write("## STREED Parameters\n\n")
            f.write("| Parameter | Value |\n")
            f.write("|-----------|-------|\n")
            f.write(f"| Task | {streed_params['task']} |\n")
            f.write(f"| Max Depth | {streed_params['max_depth']} |\n")
            f.write(f"| Max Nodes | {streed_params['max_nodes']} |\n")
            f.write(f"| Min Leaf Node Size | {streed_params['min_leaf_node_size']} |\n")
            f.write(f"| Train File | {streed_params['train_file']} |\n")
            f.write(f"| Test File | {streed_params['test_file']} |\n")
            f.write(f"| Train Dataset Size | {streed_params['train_instances']} instances × {streed_params['n_features']} features |\n")
            f.write(f"| Test Dataset Size | {streed_params['test_instances']} instances × {streed_params['n_features']} features |\n")
            total_instances = streed_params['train_instances'] + streed_params['test_instances']
            f.write(f"| Cache Size | {streed_params['cache_entries']:,} entries ({streed_params['n_actions']:,} actions × {total_instances} instances) |\n")
            cache_mb = streed_params['cache_memory_mb']
            f.write(f"| Cache Memory | ~{cache_mb:.0f} MiB |\n\n")
        f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        f.write("## Summary\n\n")
        f.write(f"- **Solve Time**: {record['time']:.2f} seconds\n")
        f.write(f"- **Solutions Found**: {len(record['solutions'])}\n")
        f.write("<a id=\"rankings\" name=\"rankings\"></a>\n")
        f.write("### Rankings\n\n")
        all_metrics = {sol['id']: metrics_of_solution(sol) for sol in record['solutions']}
        solution_metrics = []
        for m in all_metrics.values():
            if m['train_invalidity'] is None:
                continue
            metrics = {'id': m['id'], 'train_cost': m['train_cost'], 'train_flip': m['train_flip'],
                       'train_combined': m['train_invalidity']}
            if m['test_invalidity'] is not None:
                metrics.update(test_cost=m['test_cost'], test_flip=m['test_flip'], test_combined=m['test_invalidity'])
            solution_metrics.append(metrics)
        
        by_train_cost = sorted(solution_metrics, key=lambda x: x.get('train_cost', float('inf')))
        by_train_flip = sorted(solution_metrics, key=lambda x: x.get('train_flip', float('inf')))
        by_train_combined = sorted(solution_metrics, key=lambda x: x.get('train_combined', float('inf')))

        by_test_cost = sorted(solution_metrics, key=lambda x: x.get('test_cost', float('inf')))
        by_test_flip = sorted(solution_metrics, key=lambda x: x.get('test_flip', float('inf')))
        by_test_combined = sorted(solution_metrics, key=lambda x: x.get('test_combined', float('inf')))

        f.write("| Rank | Train | | | | | | Test | | | | | |\n")
        f.write("|:----:|:-----:|:-----:|:-----:|:-----:|:-----:|:-----:|:----:|:----:|:----:|:----:|:----:|:----:|\n")
        f.write("| | **🔹** | **Cost** | **🔹** | **Flip** | **🔹** | **Combined** | **🔹** | **Cost** | **🔹** | **Flip** | **🔹** | **Combined** |\n")

        max_rows = min(10, len(solution_metrics))
        for i in range(max_rows):
            rank = i + 1
            train_cost_sol = f"[{by_train_cost[i]['id']}](#solution-{by_train_cost[i]['id']})" if i < len(by_train_cost) else "-"
            train_cost_val = f"{by_train_cost[i]['train_cost']:.4f}" if i < len(by_train_cost) else "-"
            train_flip_sol = f"[{by_train_flip[i]['id']}](#solution-{by_train_flip[i]['id']})" if i < len(by_train_flip) else "-"
            train_flip_val = f"{by_train_flip[i]['train_flip']:.4f}" if i < len(by_train_flip) else "-"
            train_combined_sol = f"[{by_train_combined[i]['id']}](#solution-{by_train_combined[i]['id']})" if i < len(by_train_combined) else "-"
            train_combined_val = f"{by_train_combined[i]['train_combined']:.4f}" if i < len(by_train_combined) else "-"
            test_cost_sol = f"[{by_test_cost[i]['id']}](#solution-{by_test_cost[i]['id']})" if i < len(by_test_cost) and 'test_cost' in by_test_cost[i] else "-"
            test_cost_val = f"{by_test_cost[i].get('test_cost', 0):.4f}" if i < len(by_test_cost) and 'test_cost' in by_test_cost[i] else "-"
            test_flip_sol = f"[{by_test_flip[i]['id']}](#solution-{by_test_flip[i]['id']})" if i < len(by_test_flip) and 'test_flip' in by_test_flip[i] else "-"
            test_flip_val = f"{by_test_flip[i].get('test_flip', 0):.4f}" if i < len(by_test_flip) and 'test_flip' in by_test_flip[i] else "-"
            test_combined_sol = f"[{by_test_combined[i]['id']}](#solution-{by_test_combined[i]['id']})" if i < len(by_test_combined) and 'test_combined' in by_test_combined[i] else "-"
            test_combined_val = f"{by_test_combined[i].get('test_combined', 0):.4f}" if i < len(by_test_combined) and 'test_combined' in by_test_combined[i] else "-"
            f.write(f"| {rank} | {train_cost_sol} | {train_cost_val} | {train_flip_sol} | {train_flip_val} | {train_combined_sol} | {train_combined_val} | {test_cost_sol} | {test_cost_val} | {test_flip_sol} | {test_flip_val} | {test_combined_sol} | {test_combined_val} |\n")
        f.write("\n")
        f.write("---\n\n")
        header_end = f.tell()
        f.write("## Optimization Solutions\n\n")
        f.write("Solutions are ordered by score.\n\n")
        max_tree_plots = 10
        section_bounds = []
        pool = ThreadPoolExecutor(max_workers=max_tree_plots) if PARALLEL_TREES else None
        tree_jobs = {}
        if pool is not None:
            for sol_idx, sol in enumerate(record['solutions'][:max_tree_plots]):
                tree_jobs[sol_idx] = start_tree_plot(pool, sol, output_file, actions, context, feature_names,
                                                     dataset_name, model_name, fold)
        try:
            write_solution_sections(f, record, all_metrics, actions, context, feature_names, dataset_name, model_name,
                                    fold, output_file, max_tree_plots, section_bounds, tree_jobs if pool is not None else None)
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        text = f.getvalue()
    if WRITE_RESULTS_MD:
        with open(output_file, 'w') as out:
            out.write(text)
    return text[:header_end], {sol_id: text[start:end] for sol_id, start, end in section_bounds}


def solution_tree(sol):
    # the parsed tree with its leaves numbered, and the leaf rates by position (train; test leaves with instances)
    tree_node = parse_tree_to_structure(sol['tree'])
    number_leaves(tree_node)
    leaf_costs = dict(enumerate(leaf_rates(sol['leaf_costs'])))
    test_leaf_costs = {i: leaf for i, leaf in enumerate(leaf_rates(sol['test_leaf_costs'])) if leaf['num_instances'] > 0}
    return tree_node, leaf_costs, test_leaf_costs


def start_tree_plot(pool, sol, output_file, actions, context, feature_names, dataset_name, model_name, fold):
    # starts a solution's tree plot in the pool: ('ok', future, file base), ('none',) without a graph, or ('err', e)
    # for an error before the drawing (the sequential code writes the same note for both kinds of error)
    plots_dir = os.path.join(os.path.dirname(output_file), "plots")
    try:
        tree_node, leaf_costs, test_leaf_costs = solution_tree(sol)
        step_sizes = extract_step_sizes_from_context(context)
        graph = generate_graphviz_tree(tree_node, actions, feature_names=feature_names, leaf_costs=leaf_costs,
                                       test_leaf_costs=test_leaf_costs, step_sizes=step_sizes, dataset_name=dataset_name,
                                       model_name=model_name, fold=fold, solution_id=sol['id'])
        if not graph:
            return ('none',)
        os.makedirs(plots_dir, exist_ok=True)
        img_filename_base = f"tree_solution_{sol['id']}"
        img_path = os.path.join(plots_dir, img_filename_base)
        return ('ok', pool.submit(graph.render, img_path, format='png', cleanup=True), img_filename_base)
    except Exception as e:
        return ('err', e)


def write_solution_sections(f, record, all_metrics, actions, context, feature_names, dataset_name, model_name, fold,
                            output_file, max_tree_plots, section_bounds, tree_jobs):
    # the solutions' sections of results.md; tree_jobs: the started tree plots by solution index (start_tree_plot), or
    # None to draw them here one after another
    for sol_idx, sol in enumerate(record['solutions']):
        section_start = f.tell()
        f.write(f"<a id=\"solution-{sol['id']}\" name=\"solution-{sol['id']}\"></a>\n")
        f.write(f"**Solution {sol['id']}**\n\n")
        f.write("[↑](#rankings)\n\n")
        f.write("**Metrics:**\n\n")
        f.write(f"- **Depth**: {sol['depth']}\n")
        f.write(f"- **Nodes**: {sol['num_nodes']}\n")
        # leaf drawings: averages per instance by leaf position (a tree can give two leaves the same action), test
        # leaves without instances left out
        solution_leaf_costs_dict = dict(enumerate(leaf_rates(sol['leaf_costs'])))
        solution_test_leaf_costs_dict = {i: leaf for i, leaf in enumerate(leaf_rates(sol['test_leaf_costs']))
                                         if leaf['num_instances'] > 0}
        m = all_metrics[sol['id']]
        if m['train_invalidity'] is not None:
            f.write(f"- **Total Train Cost**: {m['train_cost']:.4f}\n")
            f.write(f"- **Total Train Flip Failure**: {m['train_flip']:.4f}\n")
            f.write(f"- **Total Train Invalidity**: {m['train_invalidity']:.4f} (Cost + Flip Failure)\n")
        if m['test_invalidity'] is not None:
            f.write(f"- **Total Test Cost**: {m['test_cost']:.4f}\n")
            f.write(f"- **Total Test Flip Failure**: {m['test_flip']:.4f}\n")
            f.write(f"- **Total Test Invalidity**: {m['test_invalidity']:.4f} (Cost + Flip Failure)\n")
        f.write("\n")
        tree_node = parse_tree_to_structure(sol['tree'])
        number_leaves(tree_node)
        f.write("**Tree Visualization:**\n\n")
        f.write("```\n")
        ascii_tree = generate_ascii_tree(tree_node, actions, feature_names=feature_names, leaf_costs=solution_leaf_costs_dict, test_leaf_costs=solution_test_leaf_costs_dict)
        f.write(ascii_tree)
        f.write("```\n\n")
        if sol_idx < max_tree_plots and tree_jobs is not None:
            job = tree_jobs[sol_idx]
            try:
                if job[0] == 'err':
                    raise job[1]
                if job[0] == 'ok':
                    job[1].result()
                    f.write(f"**Graphical Tree:**\n\n")
                    f.write(f"![Tree Diagram](plots/{job[2]}.png)\n\n")
            except Exception as e:
                f.write(f"*Note: Could not generate graphical tree: {e}*\n\n")
        elif sol_idx < max_tree_plots:
            plots_dir = os.path.join(os.path.dirname(output_file), "plots")
            try:
                step_sizes = extract_step_sizes_from_context(context)
                graph = generate_graphviz_tree(
                    tree_node,
                    actions,
                    feature_names=feature_names,
                    leaf_costs=solution_leaf_costs_dict,
                    test_leaf_costs=solution_test_leaf_costs_dict,
                    step_sizes=step_sizes,
                    dataset_name=dataset_name,
                    model_name=model_name,
                    fold=fold,
                    solution_id=sol['id'],
                )
                if graph:
                    os.makedirs(plots_dir, exist_ok=True)

                    img_filename_base = f"tree_solution_{sol['id']}"
                    img_path = os.path.join(plots_dir, img_filename_base)
                    graph.render(img_path, format='png', cleanup=True)

                    f.write(f"**Graphical Tree:**\n\n")
                    f.write(f"![Tree Diagram](plots/{img_filename_base}.png)\n\n")
            except Exception as e:
                f.write(f"*Note: Could not generate graphical tree: {e}*\n\n")
        f.write("---\n\n")
        section_bounds.append((sol['id'], section_start, f.tell()))


def main(dataset_dir, record, model_name=None, result_dir=None, streed_params=None, fold=1, top_n=10):
    """top_10_solutions.md (and results.md with WRITE_RESULTS_MD) in result_dir from a solutions record
    (reporting.solutions); returns the metrics of the solutions with train values, in solution order
    (reporting.solutions.record_metrics)"""
    actions_file = os.path.join(dataset_dir, 'actions.json')
    context_file = os.path.join(dataset_dir, 'context.json')
    actions = load_actions(actions_file)
    print(f" Loading {len(actions)} actions from {actions_file}...")
    print(f" Loading context from {context_file}...")
    context = load_context(context_file)
    dataset_name = os.path.basename(dataset_dir)
    os.makedirs(result_dir, exist_ok=True)
    output_file = os.path.join(result_dir, 'results.md')
    header, sections = generate_markdown_report(output_file, record, actions, context, dataset_name, model_name,
                                                dataset_dir, streed_params=streed_params, fold=fold)
    metrics = record_metrics(record)
    create_top_n_report(result_dir, header, sections, rank_by_train_invalidity(metrics), top_n=top_n)
    return metrics

def create_top_n_report(result_dir, header, sections, ranked, top_n=10):
    """top_<n>_solutions.md: results.md's header without the rankings, and the sections of the top_n solutions by
    train invalidity (ranked: reporting.solutions.rank_by_train_invalidity)"""
    top_solutions = ranked[:top_n]
    header = header.replace('## Summary', f'## Summary (Top {top_n} Solutions)')
    header = re.sub(
        r'- \*\*Solutions Found\*\*: \d+',
        f'- **Solutions Found**: {len(top_solutions)} (showing top {top_n} from {len(ranked)} total)',
        header
    )
    header = re.sub(
        r'\n<a id="rankings"[^>]*></a>\n### Rankings\n.*?\n---\n',
        "\n",
        header,
        flags=re.DOTALL
    )
    output = header
    output += "\n## Optimization Solutions (Top 10 by Train Invalidity)\n\n"
    output += "Solutions are ordered by train invalidity score (cost + flip failure).\n\n"
    for m in top_solutions:
        output += sections[m['id']]
    output += "\n---\n\n"
    output += f"*Top {top_n} solutions extracted from {len(ranked)} total solutions*\n\n"
    output_file = os.path.join(result_dir, f'top_{top_n}_solutions.md')
    with open(output_file, 'w') as f:
        f.write(output)
    return output_file
