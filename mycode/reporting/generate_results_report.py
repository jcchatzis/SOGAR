import json
import os
import re
from datetime import datetime
import graphviz
import pandas as pd

def load_actions(actions_file):
    with open(actions_file, 'r') as f:
        actions_data = json.load(f)
    actions = {}
    for idx in sorted(actions_data.keys(), key=lambda x: int(x) if x.isdigit() else 0):
        actions[int(idx)] = actions_data[idx]
    return actions

def count_folds(dataset_dir, model_name):
    model_dir = os.path.join(dataset_dir, model_name)
    fold_dirs = [
        d for d in os.listdir(model_dir)
        if os.path.isdir(os.path.join(model_dir, d)) and re.fullmatch(r'f\d+', d)
    ]
    return len(fold_dirs)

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
                except Exception:
                    continue
        return None

    def _find_float(patterns):
        for pat in patterns:
            m = re.search(pat, log_text, re.IGNORECASE | re.MULTILINE)
            if m:
                try:
                    val = float(m.group(1))
                    # Handle percent-style accuracies (e.g., 92.3 or 92.3%)
                    if val > 1.0:
                        val = val / 100.0
                    return val
                except Exception:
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
    # Add feature groups
    for group_name, group_data in context.get('feature_groups', {}).items():
        features = group_data.get('features', [])
        descriptions = group_data.get('description', [])
        
        for feat_idx, desc in zip(features, descriptions):
            feature_names[feat_idx] = desc
    # Add atomic features
    for feat_idx_key, feat_data in context.get('atomic_features', {}).items():
        desc = feat_data.get('description', '')
        feat_idx = feat_data.get('feature', int(feat_idx_key))
        feature_names[feat_idx] = desc
    # Optionally load binarized.csv column names as fallback for any missing indices
    binarized_csv = os.path.join(dataset_dir, 'binarized.csv')
    df = pd.read_csv(binarized_csv, nrows=0)  # Just read headers
    columns = df.columns.tolist()
    # Map column index to column name (excluding target column)
    for idx, col_name in enumerate(columns):
        if col_name.lower() not in ['attrition', 'target']:
            if idx not in feature_names:  # Only add if not already in context
                feature_names[idx] = col_name
    return feature_names

class TreeNode:
    def __init__(self, node_id, is_leaf=True):
        self.node_id = node_id
        self.is_leaf = is_leaf
        self.left = None
        self.right = None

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
        feat = m.group(1)
        op = m.group(2)
        steps = int(m.group(3))
        sz = step_sizes.get(feat, 1.0)
        return f'{feat} {op}{(steps * sz):.4g}'
    s = re.sub(pattern1, repl1, action_text or '')
    if s == (action_text or ''):
        for feat, sz in (step_sizes or {}).items():
            if feat in (action_text or ''):
                s = re.sub(
                    r'([+\-])\s*(\d+)\b',
                    lambda m: f'{m.group(1)}{(int(m.group(2)) * sz):.4g}',
                    s,
                    count=1,
                )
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
        label_parts = [f"<B>Action {node.node_id}</B>"]
        label_parts.append(f"<I>{action_text}</I>")
        if node.node_id in leaf_costs:
            cost = leaf_costs[node.node_id]['cost']
            flip_rate = leaf_costs[node.node_id]['flip_failure_rate']
            num_inst = leaf_costs[node.node_id].get('num_instances', 0)
            label_parts.append(
                f"<FONT POINT-SIZE='9' COLOR='#0066CC'>train: c={cost:.4f}, f={flip_rate:.4f}, n={num_inst}</FONT>"
            )
        if node.node_id in test_leaf_costs:
            test_cost = test_leaf_costs[node.node_id]['cost']
            test_flip_rate = test_leaf_costs[node.node_id]['flip_failure_rate']
            test_num_inst = test_leaf_costs[node.node_id].get('num_instances', 0)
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
    # Internal node - recurse on children
    leaf_ids = []
    if node.left:
        leaf_ids.extend(extract_leaf_action_ids(node.left))
    if node.right:
        leaf_ids.extend(extract_leaf_action_ids(node.right))
    return leaf_ids

def extract_decision_feature_ids(node):
    if node is None or node.is_leaf:
        return []
    # This is a decision node
    feature_ids = [node.node_id]
    # Recurse on children
    if node.left:
        feature_ids.extend(extract_decision_feature_ids(node.left))
    if node.right:
        feature_ids.extend(extract_decision_feature_ids(node.right))
    return feature_ids

def parse_tree_to_structure(tree_str):
    tree_str = tree_str.strip()
    # Base case: leaf node [number]
    if ',' not in tree_str:
        node_id = int(tree_str.strip('[]'))
        return TreeNode(node_id, is_leaf=True)
    # Decision node: [number, [left], [right]]
    # Find the root number and the two subtrees
    match = re.match(r'\[(\d+),(.+)\]$', tree_str)
    if not match:
        return None
    root_id = int(match.group(1))
    remaining = match.group(2)
    # Parse the two subtrees
    # Find matching brackets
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
    # Create decision node
    root = TreeNode(root_id, is_leaf=False)
    root.left = parse_tree_to_structure(left_str)
    root.right = parse_tree_to_structure(right_str)
    return root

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
    # Current node
    if is_root:
        connector = ""
        node_prefix = ""
    else:
        connector = "├── " if is_left else "└── "
        node_prefix = prefix
    if node.is_leaf:
        # Leaf node - show action
        action_name = actions.get(node.node_id, {}).get('name', f'Action_{node.node_id}')
        # Replace -> with → for better visual appearance
        action_name = action_name.replace(' -> ', ' → ')
        result += f"{node_prefix}{connector}🎯 Action {node.node_id}: {action_name}\n"
        # Add cost and flip failure rate if available
        info_prefix = node_prefix + ("│   " if is_left and not is_root else "    ")
        if node.node_id in leaf_costs:
            cost = leaf_costs[node.node_id]['cost']
            flip_rate = leaf_costs[node.node_id]['flip_failure_rate']
            num_inst = leaf_costs[node.node_id].get('num_instances', 0)
            result += f"{info_prefix}    train c={cost:.4f}, f={flip_rate:.4f}, n={num_inst}\n"
        if node.node_id in test_leaf_costs:
            test_cost = test_leaf_costs[node.node_id]['cost']
            test_flip_rate = test_leaf_costs[node.node_id]['flip_failure_rate']
            test_num_inst = test_leaf_costs[node.node_id].get('num_instances', 0)
            result += f"{info_prefix}    test  c={test_cost:.4f}, f={test_flip_rate:.4f}, n={test_num_inst}\n"
    else:
        # Decision node - show feature (use feature_names map, not actions)
        feature_name = feature_names.get(node.node_id, f'Feature_{node.node_id}')
        result += f"{node_prefix}{connector}🔀 Feature {node.node_id}: {feature_name}\n"
        # Add children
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

def parse_streed_output(output_text):
    solutions = []
    # Parse timing information
    time_match = re.search(r'TIME: ([\d.]+) seconds', output_text)
    solve_time = float(time_match.group(1)) if time_match else 0.0
    clocks_match = re.search(r'CLOCKS FOR SOLVE: ([\d.]+)', output_text)
    clocks_for_solve = float(clocks_match.group(1)) if clocks_match else 0.0
    # Parse instance counts (use \s+ to handle any whitespace variations)
    train_instances_match = re.search(r'Instances of Train Data\s+=\s+(\d+)', output_text)
    train_instances = int(train_instances_match.group(1)) if train_instances_match else 0
    test_instances_match = re.search(r'Instances of Test Data\s+=\s+(\d+)', output_text)
    test_instances = int(test_instances_match.group(1)) if test_instances_match else 0
    # Parse solutions - format: Solution X:  D N Train(Total) Test(Total) Avg.Path
    # Match only "Tree X:" (the mapped version), not "OriginalTree X:" (debug version)
    # Pattern looks for "Tree" NOT preceded by "Original"
    solution_pattern = r'Solution (\d+):\s+(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\n(?:OriginalTree \d+: .+\n)?Tree \d+: (.+)'
    # Parse LeafCosts for each solution (train)
    # Use word boundary to avoid matching "TestLeafCosts"
    leaf_costs_pattern = r'^LeafCosts (\d+): (.+)'
    leaf_costs_map = {}
    for match in re.finditer(leaf_costs_pattern, output_text, re.MULTILINE):
        sol_id = int(match.group(1))
        leaf_costs_str = match.group(2).strip()
        leaf_pattern = r'\[(\d+),c=([\d.]+),f=([\d.]+),n=(\d+)\]'
        leaf_costs = []
        for leaf_match in re.finditer(leaf_pattern, leaf_costs_str):
            action_id = int(leaf_match.group(1))
            cost = float(leaf_match.group(2))
            flip_rate = float(leaf_match.group(3))
            num_instances = int(leaf_match.group(4))
            leaf_costs.append({'action_id': action_id, 'cost': cost, 'flip_failure_rate': flip_rate, 'num_instances': num_instances})
        leaf_costs_map[sol_id] = leaf_costs

    test_leaf_costs_pattern = r'TestLeafCosts (\d+): (.+)'
    test_leaf_costs_map = {}
    for match in re.finditer(test_leaf_costs_pattern, output_text):
        sol_id = int(match.group(1))
        leaf_costs_str = match.group(2).strip()
        # Pattern now handles both numeric values and 'nan'
        leaf_pattern = r'\[(\d+),c=([\d.]+|nan),f=([\d.]+|nan),n=(\d+)\]'
        leaf_costs = []
        for leaf_match in re.finditer(leaf_pattern, leaf_costs_str):
            action_id = int(leaf_match.group(1))
            num_instances = int(leaf_match.group(4))
            # Skip leaves with 0 test instances (they have nan values and don't contribute to metrics)
            if num_instances == 0:
                continue
            cost_str = leaf_match.group(2)
            flip_str = leaf_match.group(3)
            cost = float(cost_str) if cost_str != 'nan' else 0.0
            flip_rate = float(flip_str) if flip_str != 'nan' else 0.0
            leaf_costs.append({'action_id': action_id, 'cost': cost, 'flip_failure_rate': flip_rate, 'num_instances': num_instances})
        test_leaf_costs_map[sol_id] = leaf_costs
    
    for match in re.finditer(solution_pattern, output_text):
        sol_id = int(match.group(1))
        train_total = float(match.group(4))
        test_total = float(match.group(5))
        solution = {
            'id': sol_id,
            'depth': int(match.group(2)),
            'nodes': int(match.group(3)),
            'train_cost': 0.0,  # Not in output, will compute from leaf costs
            'train_flip': 0.0,  # Not in output, will compute from leaf costs
            'train_score': train_total,
            'test_cost': 0.0,  # Not in output, will compute from leaf costs
            'test_flip': 0.0,  # Not in output, will compute from leaf costs
            'test_score': test_total,
            'avg_path_length': float(match.group(6)),
            'tree_structure': match.group(7).strip(),
            'leaf_costs': leaf_costs_map.get(sol_id, {}),
            'test_leaf_costs': test_leaf_costs_map.get(sol_id, {})
        }
        solutions.append(solution)
    return {
        'solve_time': solve_time,
        'clocks_for_solve': clocks_for_solve,
        'train_instances': train_instances,
        'test_instances': test_instances,
        'solutions': solutions
    }

def generate_markdown_report(output_file, results, actions, context, dataset_name, model_name=None, dataset_dir=None, streed_params=None, fold=1):
    feature_names = build_feature_name_map(context, dataset_dir=dataset_dir)
    train_log_path = os.path.join(dataset_dir, model_name, f'f{fold}', 'train.log')
    dataset_stats = get_dataset_statistics_from_train_log(train_log_path)
    with open(output_file, 'w') as f:
        # Header
        f.write(f"# SOGAR Actionable Recourse Optimization Results\n\n")
        # Dataset information with statistics
        f.write(f"**Dataset**: {dataset_name} ({dataset_stats['num_rows']} x {dataset_stats['num_features']})\n\n")
        f.write(f"**Target**: {dataset_stats['target_name']} (0 = {dataset_stats['target_0_count']}, 1 = {dataset_stats['target_1_count']})\n\n")
        f.write(f"**Train size**: {dataset_stats['train_size']} ({dataset_stats['train_size_pct']:.1f}%)\n\n")
        f.write(f"**Test size**: {dataset_stats['test_size']} ({dataset_stats['test_size_pct']:.1f}%)\n\n")
        f.write(f"**Train accuracy**: {dataset_stats['train_accuracy']:.4f}\n\n")
        f.write(f"**Test accuracy**: {dataset_stats['test_accuracy']:.4f}\n\n")
        f.write(f"**Train predicted=1**: {dataset_stats['train_predicted_1']}\n\n")
        f.write(f"**Test predicted=1**: {dataset_stats['test_predicted_1']}\n\n")
        f.write(f"**Actions**: {len(actions):,}\n\n")
        f.write(f"**Model**: {model_name}\n\n")
        f.write(f"**Fold**: {fold} from {count_folds(dataset_dir, model_name)}\n\n")
        # Add STREED parameters if provided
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
        # Summary
        f.write("## Summary\n\n")
        f.write(f"- **Solve Time**: {results['solve_time']:.2f} seconds\n")
        f.write(f"- **Solutions Found**: {len(results['solutions'])}\n")
        # Calculate total instances
        train_inst = results.get('train_instances', 0)
        test_inst = results.get('test_instances', 0)
        # Generate solution ranking table
        f.write("<a id=\"rankings\" name=\"rankings\"></a>\n")
        f.write("### Rankings\n\n")
        # Calculate metrics for each solution (both train and test)
        solution_metrics = []
        for sol in results['solutions']:
            metrics = {'id': sol['id']}
            # Train metrics - use actual instances covered by leaves
            solution_leaf_costs = sol.get('leaf_costs', [])
            if solution_leaf_costs:
                leaf_train_instances = sum(leaf.get('num_instances', 0) for leaf in solution_leaf_costs)
                if leaf_train_instances > 0:
                    metrics['train_cost'] = sum(leaf['cost'] * leaf.get('num_instances', 0) for leaf in solution_leaf_costs) / leaf_train_instances
                    metrics['train_flip'] = sum(leaf['flip_failure_rate'] * leaf.get('num_instances', 0) for leaf in solution_leaf_costs) / leaf_train_instances
                    metrics['train_combined'] = metrics['train_cost'] + metrics['train_flip']
            # Test metrics - use actual instances covered by leaves
            solution_test_leaf_costs = sol.get('test_leaf_costs', [])
            if solution_test_leaf_costs:
                leaf_test_instances = sum(leaf.get('num_instances', 0) for leaf in solution_test_leaf_costs)
                if leaf_test_instances > 0:
                    metrics['test_cost'] = sum(leaf['cost'] * leaf.get('num_instances', 0) for leaf in solution_test_leaf_costs) / leaf_test_instances
                    metrics['test_flip'] = sum(leaf['flip_failure_rate'] * leaf.get('num_instances', 0) for leaf in solution_test_leaf_costs) / leaf_test_instances
                    metrics['test_combined'] = metrics['test_cost'] + metrics['test_flip']
            if 'train_cost' in metrics:
                solution_metrics.append(metrics)
        
        # Sort by each metric (train)
        by_train_cost = sorted(solution_metrics, key=lambda x: x.get('train_cost', float('inf')))
        by_train_flip = sorted(solution_metrics, key=lambda x: x.get('train_flip', float('inf')))
        by_train_combined = sorted(solution_metrics, key=lambda x: x.get('train_combined', float('inf')))

        # Sort by each metric (test)
        by_test_cost = sorted(solution_metrics, key=lambda x: x.get('test_cost', float('inf')))
        by_test_flip = sorted(solution_metrics, key=lambda x: x.get('test_flip', float('inf')))
        by_test_combined = sorted(solution_metrics, key=lambda x: x.get('test_combined', float('inf')))

        # Create table with Train and Test sections
        f.write("| Rank | Train | | | | | | Test | | | | | |\n")
        f.write("|:----:|:-----:|:-----:|:-----:|:-----:|:-----:|:-----:|:----:|:----:|:----:|:----:|:----:|:----:|\n")
        f.write("| | **🔹** | **Cost** | **🔹** | **Flip** | **🔹** | **Combined** | **🔹** | **Cost** | **🔹** | **Flip** | **🔹** | **Combined** |\n")

        max_rows = min(10, len(solution_metrics))  # Show top 10
        for i in range(max_rows):
            rank = i + 1
            # Train columns - split into Sol and Value (with links)
            train_cost_sol = f"[{by_train_cost[i]['id']}](#solution-{by_train_cost[i]['id']})" if i < len(by_train_cost) else "-"
            train_cost_val = f"{by_train_cost[i]['train_cost']:.4f}" if i < len(by_train_cost) else "-"
            train_flip_sol = f"[{by_train_flip[i]['id']}](#solution-{by_train_flip[i]['id']})" if i < len(by_train_flip) else "-"
            train_flip_val = f"{by_train_flip[i]['train_flip']:.4f}" if i < len(by_train_flip) else "-"
            train_combined_sol = f"[{by_train_combined[i]['id']}](#solution-{by_train_combined[i]['id']})" if i < len(by_train_combined) else "-"
            train_combined_val = f"{by_train_combined[i]['train_combined']:.4f}" if i < len(by_train_combined) else "-"
            # Test columns - split into Sol and Value (with links)
            test_cost_sol = f"[{by_test_cost[i]['id']}](#solution-{by_test_cost[i]['id']})" if i < len(by_test_cost) and 'test_cost' in by_test_cost[i] else "-"
            test_cost_val = f"{by_test_cost[i].get('test_cost', 0):.4f}" if i < len(by_test_cost) and 'test_cost' in by_test_cost[i] else "-"
            test_flip_sol = f"[{by_test_flip[i]['id']}](#solution-{by_test_flip[i]['id']})" if i < len(by_test_flip) and 'test_flip' in by_test_flip[i] else "-"
            test_flip_val = f"{by_test_flip[i].get('test_flip', 0):.4f}" if i < len(by_test_flip) and 'test_flip' in by_test_flip[i] else "-"
            test_combined_sol = f"[{by_test_combined[i]['id']}](#solution-{by_test_combined[i]['id']})" if i < len(by_test_combined) and 'test_combined' in by_test_combined[i] else "-"
            test_combined_val = f"{by_test_combined[i].get('test_combined', 0):.4f}" if i < len(by_test_combined) and 'test_combined' in by_test_combined[i] else "-"
            f.write(f"| {rank} | {train_cost_sol} | {train_cost_val} | {train_flip_sol} | {train_flip_val} | {train_combined_sol} | {train_combined_val} | {test_cost_sol} | {test_cost_val} | {test_flip_sol} | {test_flip_val} | {test_combined_sol} | {test_combined_val} |\n")
        f.write("\n")
        f.write("---\n\n")
        # Solutions
        f.write("## Optimization Solutions\n\n")
        f.write("Solutions are ordered by score.\n\n")
        max_tree_plots = 10
        for sol_idx, sol in enumerate(results['solutions']):
            f.write(f"<a id=\"solution-{sol['id']}\" name=\"solution-{sol['id']}\"></a>\n")
            f.write(f"**Solution {sol['id']}**\n\n")
            f.write("[↑](#rankings)\n\n")
            # Solution metrics
            f.write("**Metrics:**\n\n")
            f.write(f"- **Depth**: {sol['depth']}\n")
            f.write(f"- **Nodes**: {sol['nodes']}\n")
            # Get leaf costs for this solution (as lists)
            solution_leaf_costs_list = sol.get('leaf_costs', [])
            solution_test_leaf_costs_list = sol.get('test_leaf_costs', [])
            # Convert lists to dictionaries keyed by action_id for tree visualization
            solution_leaf_costs_dict = {leaf['action_id']: leaf for leaf in solution_leaf_costs_list} if solution_leaf_costs_list else {}
            solution_test_leaf_costs_dict = {leaf['action_id']: leaf for leaf in solution_test_leaf_costs_list} if solution_test_leaf_costs_list else {}
            # Calculate total train cost and flip failure
            test_instances = results.get('test_instances', 0)
            if solution_leaf_costs_list:
                # Calculate total instances covered by leaves (not total dataset size)
                leaf_train_instances = sum(leaf.get('num_instances', 0) for leaf in solution_leaf_costs_list)
                if leaf_train_instances > 0:
                    total_train_cost = sum(leaf['cost'] * leaf.get('num_instances', 0) for leaf in solution_leaf_costs_list) / leaf_train_instances
                    total_train_flip = sum(leaf['flip_failure_rate'] * leaf.get('num_instances', 0) for leaf in solution_leaf_costs_list) / leaf_train_instances
                    total_train_invalidity = total_train_cost + total_train_flip
                else:
                    total_train_cost = 0.0
                    total_train_flip = 0.0
                    total_train_invalidity = 0.0
                f.write(f"- **Total Train Cost**: {total_train_cost:.4f}\n")
                f.write(f"- **Total Train Flip Failure**: {total_train_flip:.4f}\n")
                f.write(f"- **Total Train Invalidity**: {total_train_invalidity:.4f} (Cost + Flip Failure)\n")
            if solution_test_leaf_costs_list:
                # Calculate total test instances covered by leaves (not total dataset size)
                leaf_test_instances = sum(leaf.get('num_instances', 0) for leaf in solution_test_leaf_costs_list)
                if leaf_test_instances > 0:
                    total_test_cost = sum(leaf['cost'] * leaf.get('num_instances', 0) for leaf in solution_test_leaf_costs_list) / leaf_test_instances
                    total_test_flip = sum(leaf['flip_failure_rate'] * leaf.get('num_instances', 0) for leaf in solution_test_leaf_costs_list) / leaf_test_instances
                    total_test_invalidity = total_test_cost + total_test_flip
                    f.write(f"- **Total Test Cost**: {total_test_cost:.4f}\n")
                    f.write(f"- **Total Test Flip Failure**: {total_test_flip:.4f}\n")
                    f.write(f"- **Total Test Invalidity**: {total_test_invalidity:.4f} (Cost + Flip Failure)\n")
            f.write("\n")
            # Generate tree visualization
            tree_node = parse_tree_to_structure(sol['tree_structure'])
            # ASCII tree
            f.write("**Tree Visualization:**\n\n")
            f.write("```\n")
            ascii_tree = generate_ascii_tree(tree_node, actions, feature_names=feature_names, leaf_costs=solution_leaf_costs_dict, test_leaf_costs=solution_test_leaf_costs_dict)
            f.write(ascii_tree)
            f.write("```\n\n")
            if sol_idx < max_tree_plots:
                plots_dir = os.path.join(os.path.dirname(output_file), "plots")
                img_filename = f"tree_solution_{sol['id']}.png"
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

def main(dataset_dir, output_text, model_name=None, result_dir=None, streed_params=None, fold=1):
    actions_file = os.path.join(dataset_dir, 'actions.json')
    context_file = os.path.join(dataset_dir, 'context.json')
    actions = load_actions(actions_file)
    print(f" Loading {len(actions)} actions from {actions_file}...")
    print(f" Loading context from {context_file}...")
    context = load_context(context_file)
    results = parse_streed_output(output_text)
    dataset_name = os.path.basename(dataset_dir)
    os.makedirs(result_dir, exist_ok=True)
    output_file = os.path.join(result_dir, 'results.md')
    generate_markdown_report(output_file, results, actions, context, dataset_name, model_name, dataset_dir, streed_params=streed_params, fold=fold)
    return True

def parse_results_md(results_file):
    with open(results_file, 'r') as f:
        content = f.read()
    
    def _safe_match(pattern, text, converter=float):
        """Safely extract a value from regex match, return None if not found"""
        m = re.search(pattern, text)
        if m:
            try:
                return converter(m.group(1))
            except (ValueError, IndexError):
                return None
        return None
    
    # Extract header section (everything before "## Optimization Solutions")
    header_match = re.search(r'^(.*?)(?=## Optimization Solutions)', content, re.DOTALL)
    header = header_match.group(1) if header_match else ""
    # Extract individual solutions
    solutions = []
    solution_pattern = r'(<a\s+id="solution-\d+"[^>]*></a>.*?)(?=<a\s+id="solution-\d+"[^>]*></a>|$)'
    for match in re.finditer(solution_pattern, content, re.DOTALL):
        solution_text = match.group(1)
        # Extract solution ID
        id_match = re.search(r'<a\s+id="solution-(\d+)"[^>]*></a>', solution_text)
        if not id_match:
            continue
        solution_id = int(id_match.group(1))
        # Extract metrics (train metrics are required, test metrics are optional)
        metrics = {}
        metrics['depth'] = _safe_match(r'- \*\*Depth\*\*: (\d+)', solution_text, int)
        metrics['nodes'] = _safe_match(r'- \*\*Nodes\*\*: (\d+)', solution_text, int)
        metrics['train_cost'] = _safe_match(r'- \*\*Total Train Cost\*\*: ([\d.]+)', solution_text)
        metrics['train_flip'] = _safe_match(r'- \*\*Total Train Flip Failure\*\*: ([\d.]+)', solution_text)
        metrics['train_invalidity'] = _safe_match(r'- \*\*Total Train Invalidity\*\*: ([\d.]+)', solution_text)
        # Test metrics are optional (may not exist for all solutions)
        metrics['test_cost'] = _safe_match(r'- \*\*Total Test Cost\*\*: ([\d.]+)', solution_text)
        metrics['test_flip'] = _safe_match(r'- \*\*Total Test Flip Failure\*\*: ([\d.]+)', solution_text)
        metrics['test_invalidity'] = _safe_match(r'- \*\*Total Test Invalidity\*\*: ([\d.]+)', solution_text)
        
        # Skip solutions missing required train metrics
        if metrics['depth'] is None or metrics['nodes'] is None or metrics['train_invalidity'] is None:
            continue
            
        solutions.append({
            'id': solution_id,
            'text': solution_text,
            'metrics': metrics
        })
    return header, solutions

def create_top_n_report(results_file, top_n=10):
    header, solutions = parse_results_md(results_file)
    sorted_solutions = sorted(solutions, key=lambda x: x['metrics']['train_invalidity'])
    top_solutions = sorted_solutions[:top_n]
    header = header.replace('## Summary', f'## Summary (Top {top_n} Solutions)')
    header = re.sub(
        r'- \*\*Solutions Found\*\*: \d+',
        f'- **Solutions Found**: {len(top_solutions)} (showing top {top_n} from {len(solutions)} total)',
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
    for sol in top_solutions:
        output += sol['text']
    output += "\n---\n\n"
    output += f"*Top {top_n} solutions extracted from {len(solutions)} total solutions*\n\n"
    base_dir = os.path.dirname(results_file)
    output_file = os.path.join(base_dir, f'top_{top_n}_solutions.md')
    with open(output_file, 'w') as f:
        f.write(output)
    return output_file

