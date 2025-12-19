#!/usr/bin/env python3
"""
Generate markdown report from STREED optimization results
Parses the output and creates a beautiful report with action details
"""

import json
import os
import re
import csv
import sys
from datetime import datetime

# Try to import graphviz for tree visualization
try:
    import graphviz
    HAS_GRAPHVIZ = True
except ImportError:
    HAS_GRAPHVIZ = False


def load_actions(actions_file):
    """Load actions from actions.json"""
    with open(actions_file, 'r') as f:
        actions_data = json.load(f)
    
    # Convert to list sorted by action index
    actions = {}
    for idx in sorted(actions_data.keys(), key=lambda x: int(x) if x.isdigit() else 0):
        actions[int(idx)] = actions_data[idx]
    
    return actions


def load_action_mapping(cost_prediction_file):
    """Load action mapping from cost prediction cache file
    
    The file format is:
    - Line 1: n_instances n_actions instance action
    - Line 2+: cost flip_prediction original_label action_id
    
    Returns:
        dict: Mapping from filtered action index to original action index
              e.g., {0: 8, 1: 9, 2: 50, ...}
    """
    if not os.path.exists(cost_prediction_file):
        print(f"⚠️  Warning: Cost prediction file not found: {cost_prediction_file}")
        return None
    
    mapping = {}
    
    try:
        with open(cost_prediction_file, 'r') as f:
            # Read header: n_instances n_actions instance action
            header = f.readline().strip().split()
            n_instances = int(header[0])
            n_actions = int(header[1])
            
            # Extract unique action IDs from the 4th column (action_id)
            # The file contains: cost flip_prediction original_label action_id
            action_ids_set = set()
            
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 4:
                    action_id = int(parts[3])
                    action_ids_set.add(action_id)
            
            # Sort action IDs to create consistent mapping
            original_action_ids = sorted(action_ids_set)
            
            # Create mapping: filtered_index -> original_action_id
            for filtered_idx, original_id in enumerate(original_action_ids):
                mapping[filtered_idx] = original_id
            
            print(f"   ✓ Loaded action mapping: {len(mapping)} filtered actions")
            print(f"   ✓ Mapping example: 0→{mapping.get(0)}, 1→{mapping.get(1)}, 2→{mapping.get(2)}, ...")
            return mapping
            
    except Exception as e:
        print(f"⚠️  Warning: Failed to load action mapping: {e}")
        import traceback
        traceback.print_exc()
        return None


def load_context(context_file):
    """Load context from context.json"""
    if not os.path.exists(context_file):
        return None
    
    with open(context_file, 'r') as f:
        return json.load(f)


def get_dataset_statistics(dataset_dir):
    """Extract dataset statistics from train_data.csv
    
    Returns:
        dict with keys: num_rows, num_features, target_name, target_0_count, target_1_count
    """
    train_data_path = os.path.join(dataset_dir, 'train_data.csv')
    
    if not os.path.exists(train_data_path):
        return None
    
    stats = {}
    
    with open(train_data_path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        
        # Number of features (exclude target column which is last)
        stats['num_features'] = len(header) - 1
        stats['target_name'] = header[-1]
        
        # Count rows and target distribution
        rows = list(reader)
        stats['num_rows'] = len(rows)
        
        # Count target values (last column)
        target_values = [int(row[-1]) for row in rows]
        stats['target_0_count'] = target_values.count(0)
        stats['target_1_count'] = target_values.count(1)
    
    return stats


def get_action_statistics(output_text, actions):
    """Extract action statistics from STREED output
    
    Returns:
        dict with keys: total_actions, selected_actions, filtered_from, cache_threshold, random_seed
    """
    stats = {
        'total_actions': len(actions),
        'selected_actions': None,
        'filtered_from': None,
        'cache_threshold': None,
        'random_seed': None
    }
    
    # Look for cache file information in output
    # Example: "File header: 237 instances × 5319 actions"
    cache_match = re.search(r'File header:.*?×\s*(\d+)\s*actions', output_text)
    if cache_match:
        stats['selected_actions'] = int(cache_match.group(1))
    
    # Check if it's a filtered cache
    # Example: "Found 6 cache file(s) for lightgbm:"
    # Then look for which one was selected
    cache_file_match = re.search(r'-cache\s*=\s*(\d+)', output_text)
    if cache_file_match:
        cache_num = cache_file_match.group(1)
        if cache_num != '00':
            # This is a filtered cache
            # Map cache number to threshold
            cache_thresholds = {
                '01': '10%',
                '02': '20%',
                '03': '30%',
                '04': '40%',
                '05': '50%',
                '06': '60%',
                '07': '70%',
                '08': '80%'
            }
            stats['cache_threshold'] = cache_thresholds.get(cache_num, f'{int(cache_num)*10}%')
            # Try to find the original count from the full cache
            stats['filtered_from'] = stats['total_actions']
    
    # Extract random seed
    # Example: "-random-seed = 42" or "random_seed: 42"
    seed_match = re.search(r'(?:-random-seed\s*=\s*|random[_-]seed:\s*)(\d+)', output_text, re.IGNORECASE)
    if seed_match:
        stats['random_seed'] = int(seed_match.group(1))
    
    return stats


def build_feature_name_map(context, dataset_dir=None):
    """Build a mapping from feature index to feature name from context.json
    
    Args:
        context: Context dictionary from context.json
        dataset_dir: Optional dataset directory to load binarized.csv column names as fallback
    
    Returns:
        dict: Mapping from feature index to feature name/description
    """
    if not context:
        return {}
    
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
    if dataset_dir:
        binarized_csv = os.path.join(dataset_dir, 'binarized.csv')
        if os.path.exists(binarized_csv):
            try:
                import pandas as pd
                df = pd.read_csv(binarized_csv, nrows=0)  # Just read headers
                columns = df.columns.tolist()
                
                # Map column index to column name (excluding target column)
                for idx, col_name in enumerate(columns):
                    if col_name.lower() not in ['attrition', 'target']:
                        if idx not in feature_names:  # Only add if not already in context
                            feature_names[idx] = col_name
            except Exception as e:
                pass  # Silently fail if binarized.csv can't be read
    
    return feature_names


def format_action_details(action_id, actions, include_cost=True):
    """Format action details for display
    
    Args:
        action_id: Action ID to format
        actions: Dictionary of all actions
        include_cost: Whether to include cost in the output (default: True)
    """
    if action_id not in actions:
        return f"Action {action_id} (details not found)"
    
    action = actions[action_id]
    action_type = action.get('type', 'unknown')
    action_name = action.get('name', f'Action_{action_id}')
    # Replace -> with → for better visual appearance
    action_name = action_name.replace(' -> ', ' → ')
    
    details = f"**Action {action_id}**: {action_name}\n"
    details += f"  - **Type**: {action_type}\n"
    
    # Only include cost if requested
    if include_cost:
        # Compute cost based on action type
        if action_type == 'atomic_combination':
            transition_costs = action.get('transition_costs', [])
            cost_aggregation = action.get('cost_aggregation', 'max')
            if cost_aggregation == 'max':
                cost = max(transition_costs) if transition_costs else 0.0
            else:
                cost = sum(transition_costs) if transition_costs else 0.0
        else:
            cost = action.get('transition_cost', 0.0)
        
        details += f"  - **Cost**: {cost:.4f}\n"
    
    if action_type in ['ordered', 'categorical']:
        features = action.get('features', [])
        values = action.get('values', [])
        names = action.get('names', [])
        
        # Find target feature (value=1)
        target_idx = -1
        for i, val in enumerate(values):
            if val == 1:
                target_idx = i
                break
        
        if target_idx >= 0 and target_idx < len(names):
            details += f"  - **Target**: {names[target_idx]}\n"
    
    elif action_type == 'atomic':
        feature = action.get('feature', -1)
        value = action.get('value', 0)
        # action_name already contains the full description (e.g., "OverTime → 0")
        # No need to append value again
        details += f"  - **Feature**: {action_name}\n"
    
    elif action_type == 'atomic_combination':
        features = action.get('features', [])
        names = action.get('names', [])
        details += f"  - **Features**: {', '.join(names)}\n"
    
    return details


class TreeNode:
    """Represents a node in the decision tree"""
    def __init__(self, node_id, is_leaf=True):
        self.node_id = node_id
        self.is_leaf = is_leaf
        self.left = None
        self.right = None


def extract_leaf_action_ids(node):
    """Extract only leaf node action IDs from a tree"""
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
    """Extract all decision feature IDs from a tree (internal nodes only)"""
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


def apply_action_mapping_to_tree(tree_str, action_mapping):
    """Apply action mapping to tree structure string
    
    Only maps leaf nodes (actions), not decision nodes (features).
    A leaf node is: [number] (just a number in brackets, no comma inside)
    A decision node is: [number,...] (has comma after number)
    
    Args:
        tree_str: Tree structure string like "[97,[416],[345]]"
        action_mapping: Dict mapping filtered indices to original action IDs
    
    Returns:
        Mapped tree structure string with only leaf actions mapped
    """
    if not action_mapping:
        return tree_str
    
    # Use regex to find patterns: [number] or [number,
    # [number] without comma = leaf (action) -> map it
    # [number, with comma = decision node (feature) -> don't map it
    
    def replace_match(match):
        full_match = match.group(0)
        num_str = match.group(1)
        after_num = match.group(2)
        
        num = int(num_str)
        
        # Check what comes after the number
        # If it's ']', this is a leaf node [number] -> map it
        # If it's ',', this is a decision node [number,...] -> don't map it
        if after_num == ']':
            # Leaf node (action) - apply mapping
            mapped_num = action_mapping.get(num, num)
            return f"[{mapped_num}]"
        else:
            # Decision node (feature) or something else - keep original
            return full_match
    
    # Pattern: [number followed by either ] or ,
    # Captures: [number](]) or [number](,...)
    mapped_tree = re.sub(r'\[(\d+)([\],])', replace_match, tree_str)
    
    return mapped_tree


def apply_action_mapping_to_results(results, action_mapping):
    """Apply action mapping to all solutions in results
    
    Args:
        results: Parsed results dictionary
        action_mapping: Dict mapping filtered indices to original action IDs
    
    Returns:
        Updated results with mapped action IDs
    """
    if not action_mapping:
        return results
    
    for solution in results['solutions']:
        # Map tree structure
        solution['tree_structure'] = apply_action_mapping_to_tree(
            solution['tree_structure'], action_mapping
        )
        
        # Map leaf costs (now a list of leaf entries)
        if 'leaf_costs' in solution and solution['leaf_costs']:
            mapped_leaf_costs = []
            for leaf in solution['leaf_costs']:
                filtered_id = leaf['action_id']
                original_id = action_mapping.get(filtered_id, filtered_id)
                mapped_leaf = leaf.copy()
                mapped_leaf['action_id'] = original_id
                mapped_leaf_costs.append(mapped_leaf)
            solution['leaf_costs'] = mapped_leaf_costs
        
        # Map test leaf costs (now a list of leaf entries)
        if 'test_leaf_costs' in solution and solution['test_leaf_costs']:
            mapped_test_leaf_costs = []
            for leaf in solution['test_leaf_costs']:
                filtered_id = leaf['action_id']
                original_id = action_mapping.get(filtered_id, filtered_id)
                mapped_leaf = leaf.copy()
                mapped_leaf['action_id'] = original_id
                mapped_test_leaf_costs.append(mapped_leaf)
            solution['test_leaf_costs'] = mapped_test_leaf_costs
    
    return results


def parse_tree_to_structure(tree_str):
    """
    Parse tree string into TreeNode structure
    Returns root TreeNode
    """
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
    """Generate ASCII art representation of tree"""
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


def generate_graphviz_tree(node, actions, graph=None, parent_id=None, edge_label="", feature_names=None, leaf_costs=None, test_leaf_costs=None):
    """Generate Graphviz visualization of tree"""
    if not HAS_GRAPHVIZ or node is None:
        return None
    
    if feature_names is None:
        feature_names = {}
    if leaf_costs is None:
        leaf_costs = {}
    if test_leaf_costs is None:
        test_leaf_costs = {}
    
    if graph is None:
        graph = graphviz.Digraph(comment='Decision Tree')
        graph.attr(rankdir='TB')
        graph.attr('node', shape='box', style='rounded,filled', fontname='Arial')
    
    # Create unique node ID
    node_name = f"node_{id(node)}"
    
    if node.is_leaf:
        # Leaf node - action
        action_name = actions.get(node.node_id, {}).get('name', f'Action_{node.node_id}')
        # Replace -> with → for better visual appearance
        action_name = action_name.replace(' -> ', ' → ')
        label = f"Action {node.node_id}\n{action_name}"
        
        # Add cost, flip failure rate, and num instances if available
        if node.node_id in leaf_costs:
            cost = leaf_costs[node.node_id]['cost']
            flip_rate = leaf_costs[node.node_id]['flip_failure_rate']
            num_inst = leaf_costs[node.node_id].get('num_instances', 0)
            label += f"\ntrain c={cost:.4f}, f={flip_rate:.4f}, n={num_inst}"
        
        if node.node_id in test_leaf_costs:
            test_cost = test_leaf_costs[node.node_id]['cost']
            test_flip_rate = test_leaf_costs[node.node_id]['flip_failure_rate']
            test_num_inst = test_leaf_costs[node.node_id].get('num_instances', 0)
            label += f"\ntest  c={test_cost:.4f}, f={test_flip_rate:.4f}, n={test_num_inst}"
        
        graph.node(node_name, label, fillcolor='lightgreen')
    else:
        # Decision node - feature (use feature_names map, not actions)
        feature_name = feature_names.get(node.node_id, f'Feature_{node.node_id}')
        label = f"Feature {node.node_id}\n{feature_name}"
        graph.node(node_name, label, fillcolor='lightblue')
    
    # Add edge from parent
    if parent_id is not None:
        graph.edge(parent_id, node_name, label=edge_label)
    
    # Recursively add children
    if not node.is_leaf:
        if node.left:
            generate_graphviz_tree(node.left, actions, graph, node_name, "= 0", feature_names, leaf_costs, test_leaf_costs)
        if node.right:
            generate_graphviz_tree(node.right, actions, graph, node_name, "= 1", feature_names, leaf_costs, test_leaf_costs)
    
    return graph


def parse_tree_structure(tree_str, actions):
    """
    Parse tree structure and format it
    
    Rules:
    - [number] = Leaf node with ACTION (e.g., [147] means apply Action 147)
    - [number, [...], [...]] = Decision node with FEATURE (e.g., [20,[39],[147]] means split on Feature 20)
    """
    tree_str = tree_str.strip()
    
    # Simple case: single action [number]
    if ',' not in tree_str:
        tree_str = tree_str.strip('[]')
        if tree_str.isdigit():
            action_id = int(tree_str)
            action_name = actions.get(action_id, {}).get('name', f'Action_{action_id}')
            return f"**Leaf Node**: Action {action_id} ({action_name})"
        return tree_str
    
    # Complex tree: [feature, [left_subtree], [right_subtree]]
    # Extract the root feature/action ID (first number)
    match = re.match(r'\[(\d+),', tree_str)
    if match:
        feature_id = int(match.group(1))
        action_name = actions.get(feature_id, {}).get('name', f'Feature_{feature_id}')
        
        result = f"**Decision Tree**:\n\n"
        result += f"- **Root**: Split on Feature {feature_id} ({action_name})\n"
        
        # Try to extract left and right branches
        # This is a simplified parser - for complex trees, just show structure
        remaining = tree_str[match.end():]
        
        # Find all action IDs in the tree
        action_ids = []
        for num_match in re.finditer(r'\d+', tree_str):
            num = int(num_match.group())
            if num not in action_ids:
                action_ids.append(num)
        
        if len(action_ids) > 1:
            result += f"\n**All Features/Actions in Tree**: "
            result += ", ".join([f"{aid}" for aid in action_ids])
        
        return result
    
    return tree_str


def parse_streed_output(output_text):
    """Parse STREED output text and extract solutions"""
    solutions = []
    
    # Parse timing information
    time_match = re.search(r'TIME: (\d+) seconds', output_text)
    total_time = int(time_match.group(1)) if time_match else 0
    
    clocks_match = re.search(r'CLOCKS FOR SOLVE: ([\d.]+)', output_text)
    solve_time = float(clocks_match.group(1)) if clocks_match else 0
    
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
        
        # Parse individual leaf costs: [action_id,c=cost,f=flip_rate,n=num_instances]
        # Use a list instead of dict to handle duplicate action_ids in different leaves
        leaf_pattern = r'\[(\d+),c=([\d.]+),f=([\d.]+),n=(\d+)\]'
        leaf_costs = []
        
        for leaf_match in re.finditer(leaf_pattern, leaf_costs_str):
            action_id = int(leaf_match.group(1))
            cost = float(leaf_match.group(2))
            flip_rate = float(leaf_match.group(3))
            num_instances = int(leaf_match.group(4))
            leaf_costs.append({'action_id': action_id, 'cost': cost, 'flip_failure_rate': flip_rate, 'num_instances': num_instances})
        
        leaf_costs_map[sol_id] = leaf_costs
    
    # Parse TestLeafCosts for each solution (test)
    test_leaf_costs_pattern = r'TestLeafCosts (\d+): (.+)'
    test_leaf_costs_map = {}
    
    for match in re.finditer(test_leaf_costs_pattern, output_text):
        sol_id = int(match.group(1))
        leaf_costs_str = match.group(2).strip()
        
        # Parse individual leaf costs: [action_id,c=cost,f=flip_rate,n=num_instances]
        # Use a list instead of dict to handle duplicate action_ids in different leaves
        leaf_pattern = r'\[(\d+),c=([\d.]+),f=([\d.]+),n=(\d+)\]'
        leaf_costs = []
        
        for leaf_match in re.finditer(leaf_pattern, leaf_costs_str):
            action_id = int(leaf_match.group(1))
            cost = float(leaf_match.group(2))
            flip_rate = float(leaf_match.group(3))
            num_instances = int(leaf_match.group(4))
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
        'total_time': total_time,
        'solve_time': solve_time,
        'train_instances': train_instances,
        'test_instances': test_instances,
        'solutions': solutions
    }


def generate_markdown_report(output_file, results, actions, context, dataset_name, model_name=None, dataset_dir=None, output_text=None, streed_params=None, **kwargs):
    """Generate markdown report
    
    Args:
        output_file: Path to output markdown file
        results: Dictionary containing optimization results
        actions: Dictionary of available actions
        context: Context dictionary from context.json
        dataset_name: Name of the dataset
        model_name: Name of the model (optional)
        dataset_dir: Path to dataset directory (optional)
        output_text: Raw STREED output text (optional)
        streed_params: Dictionary of STREED parameters (optional)
        **kwargs: Additional keyword arguments
    """
    
    # Build feature name mapping from context
    feature_names = build_feature_name_map(context, dataset_dir=dataset_dir)
    
    # Get dataset statistics
    dataset_stats = get_dataset_statistics(dataset_dir) if dataset_dir else None
    
    # Get action statistics
    action_stats = get_action_statistics(output_text, actions) if output_text else None
    
    with open(output_file, 'w') as f:
        # Header
        f.write(f"# SOGAR Actionable Recourse Optimization Results (using STreeD)\n\n")
        
        # Dataset information with statistics
        if dataset_stats:
            f.write(f"**Dataset**: {dataset_name} (rows {dataset_stats['num_rows']} x {dataset_stats['num_features']} features)\n\n")
            f.write(f"**Target**: {dataset_stats['target_name']} (1 = {dataset_stats['target_1_count']}, 0 = {dataset_stats['target_0_count']})\n\n")
        else:
            f.write(f"**Dataset**: {dataset_name}\n\n")
        
        # Actions information
        if action_stats:
            if action_stats['filtered_from'] and action_stats['selected_actions'] and action_stats['cache_threshold']:
                # Filtered cache with threshold
                f.write(f"**Actions**: {action_stats['selected_actions']} (from {action_stats['filtered_from']}, filtered by >{action_stats['cache_threshold']} success rate)\n\n")
            elif action_stats['selected_actions']:
                # Full cache
                f.write(f"**Actions**: {action_stats['selected_actions']}\n\n")
        
        if model_name:
            f.write(f"**Model**: {model_name}\n\n")
        
        # Random seed information
        if action_stats and action_stats.get('random_seed') is not None:
            f.write(f"**Random Seed**: {action_stats['random_seed']}\n\n")
        
        # Add STREED parameters if provided
        if streed_params:
            f.write("## STREED Parameters\n\n")
            f.write("| Parameter | Value |\n")
            f.write("|-----------|-------|\n")
            
            # Task
            if 'task' in streed_params:
                f.write(f"| Task | {streed_params['task']} |\n")
            
            # Tree structure parameters
            if 'max_depth' in streed_params:
                f.write(f"| Max Depth | {streed_params['max_depth']} |\n")
            if 'max_nodes' in streed_params:
                f.write(f"| Max Nodes | {streed_params['max_nodes']} |\n")
            if 'min_leaf_node_size' in streed_params:
                f.write(f"| Min Leaf Node Size | {streed_params['min_leaf_node_size']} |\n")
            
            # Optimization parameters
            if 'max_pareto_size' in streed_params:
                pareto_value = streed_params['max_pareto_size']
                if pareto_value == 0:
                    f.write(f"| Max Pareto Size | 0 (unlimited) |\n")
                elif pareto_value > 0 and pareto_value < 20:
                    f.write(f"| Max Pareto Size | 20 (enforced minimum) |\n")
                else:
                    f.write(f"| Max Pareto Size | {pareto_value} |\n")
            
            if 'feature_ordering' in streed_params:
                f.write(f"| Feature Ordering | {streed_params['feature_ordering']} |\n")
            
            if 'gamma' in streed_params:
                f.write(f"| Gamma | {streed_params['gamma']} |\n")
            
            # Data files
            if 'train_file' in streed_params:
                f.write(f"| Train File | {streed_params['train_file']} |\n")
            if 'test_file' in streed_params:
                f.write(f"| Test File | {streed_params['test_file']} |\n")
            
            # Dataset dimensions
            if 'train_instances' in streed_params and 'n_features' in streed_params:
                f.write(f"| Train Dataset Size | {streed_params['train_instances']} instances × {streed_params['n_features']} features |\n")
            if 'test_instances' in streed_params and 'n_features' in streed_params:
                f.write(f"| Test Dataset Size | {streed_params['test_instances']} instances × {streed_params['n_features']} features |\n")
            
            # Cache information
            if 'cache_file' in streed_params:
                f.write(f"| Cache File | {streed_params['cache_file']} |\n")
            
            if 'cache_entries' in streed_params and 'n_actions' in streed_params and 'train_instances' in streed_params and 'test_instances' in streed_params:
                cache_entries = streed_params['cache_entries']
                n_actions = streed_params['n_actions']
                train_instances = streed_params['train_instances']
                test_instances = streed_params['test_instances']
                total_instances = train_instances + test_instances
                f.write(f"| Cache Size | {cache_entries:,} entries ({n_actions:,} actions × {total_instances} instances) |\n")
            
            if 'cache_memory_mb' in streed_params:
                cache_mb = streed_params['cache_memory_mb']
                if cache_mb >= 1024:
                    f.write(f"| Cache Memory | ~{cache_mb/1024:.1f} GB ({cache_mb:.0f} MB) |\n")
                else:
                    f.write(f"| Cache Memory | ~{cache_mb:.0f} MB |\n")
            
            f.write("\n")
        
        f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("---\n\n")
        
        # Summary
        f.write("## Summary\n\n")
        f.write(f"- **Total Time**: {results['total_time']} seconds\n")
        f.write(f"- **Solve Time**: {results['solve_time']:.2f} seconds\n")
        f.write(f"- **Solutions Found**: {len(results['solutions'])}\n")
        
        # Calculate total instances
        train_inst = results.get('train_instances', 0)
        test_inst = results.get('test_instances', 0)
        
        # If train == test, show only train as total, otherwise show sum
        if train_inst == test_inst:
            total_inst = train_inst
        else:
            total_inst = train_inst + test_inst
        
        f.write(f"- **Total Instances**: {total_inst}\n")
        f.write(f"- **Train Instances**: {train_inst}\n")
        f.write(f"- **Test Instances**: {test_inst}\n\n")
        
        # Generate solution ranking table
        f.write("<a id=\"rankings\"></a>\n")
        f.write("### Solution Rankings\n\n")
        
        # Calculate metrics for each solution (both train and test)
        solution_metrics = []
        for sol in results['solutions']:
            metrics = {'id': sol['id']}
            
            # Train metrics
            solution_leaf_costs = sol.get('leaf_costs', [])
            if solution_leaf_costs and train_inst > 0:
                metrics['train_cost'] = sum(leaf['cost'] * leaf.get('num_instances', 0) for leaf in solution_leaf_costs) / train_inst
                metrics['train_flip'] = sum(leaf['flip_failure_rate'] * leaf.get('num_instances', 0) for leaf in solution_leaf_costs) / train_inst
                metrics['train_combined'] = metrics['train_cost'] + metrics['train_flip']
            
            # Test metrics
            solution_test_leaf_costs = sol.get('test_leaf_costs', [])
            if solution_test_leaf_costs and test_inst > 0:
                metrics['test_cost'] = sum(leaf['cost'] * leaf.get('num_instances', 0) for leaf in solution_test_leaf_costs) / test_inst
                metrics['test_flip'] = sum(leaf['flip_failure_rate'] * leaf.get('num_instances', 0) for leaf in solution_test_leaf_costs) / test_inst
                metrics['test_combined'] = metrics['test_cost'] + metrics['test_flip']
            
            if 'train_cost' in metrics:
                solution_metrics.append(metrics)
        
        if solution_metrics:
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
        f.write("Solutions are ordered by complexity (depth and nodes), then by score.\n\n")
        
        for sol in results['solutions']:
            f.write(f"<a id=\"solution-{sol['id']}\"></a>\n")
            f.write(f"### Solution {sol['id']} [↑](#rankings)\n\n")
            
            # Solution metrics
            f.write("**Metrics:**\n\n")
            f.write(f"- **Depth**: {sol['depth']}\n")
            f.write(f"- **Nodes**: {sol['nodes']}\n")
            
            # Format Avg Path Length as integer if it's a whole number
            avg_path = sol['avg_path_length']
            if avg_path == int(avg_path):
                f.write(f"- **Avg Path Length**: {int(avg_path)}\n")
            else:
                f.write(f"- **Avg Path Length**: {avg_path:.4f}\n")
            
            # Get leaf costs for this solution (as lists)
            solution_leaf_costs_list = sol.get('leaf_costs', [])
            solution_test_leaf_costs_list = sol.get('test_leaf_costs', [])
            
            # Convert lists to dictionaries keyed by action_id for tree visualization
            solution_leaf_costs_dict = {leaf['action_id']: leaf for leaf in solution_leaf_costs_list} if solution_leaf_costs_list else {}
            solution_test_leaf_costs_dict = {leaf['action_id']: leaf for leaf in solution_test_leaf_costs_list} if solution_test_leaf_costs_list else {}
            
            # Calculate total train cost and flip failure
            train_instances = results.get('train_instances', 0)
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
            
            if solution_test_leaf_costs_list and test_instances > 0:
                total_test_cost = sum(leaf['cost'] * leaf.get('num_instances', 0) for leaf in solution_test_leaf_costs_list) / test_instances
                total_test_flip = sum(leaf['flip_failure_rate'] * leaf.get('num_instances', 0) for leaf in solution_test_leaf_costs_list) / test_instances
                total_test_invalidity = total_test_cost + total_test_flip
                f.write(f"- **Total Test Cost**: {total_test_cost:.4f}\n")
                f.write(f"- **Total Test Flip Failure**: {total_test_flip:.4f}\n")
                f.write(f"- **Total Test Invalidity**: {total_test_invalidity:.4f} (Cost + Flip Failure)\n")
            
            f.write("\n")
            
            # Generate tree visualization
            tree_node = parse_tree_to_structure(sol['tree_structure'])
            if tree_node:
                
                # ASCII tree
                f.write("**Tree Visualization:**\n\n")
                f.write("```\n")
                ascii_tree = generate_ascii_tree(tree_node, actions, feature_names=feature_names, leaf_costs=solution_leaf_costs_dict, test_leaf_costs=solution_test_leaf_costs_dict)
                f.write(ascii_tree)
                f.write("```\n\n")
                
                # Check if tree plot PNG exists (generated by generate_tree_plots.py)
                plots_dir = os.path.join(os.path.dirname(output_file), "plots")
                img_filename = f"tree_solution_{sol['id']}.png"
                img_path = os.path.join(plots_dir, img_filename)
                
                if os.path.exists(img_path):
                    # Use the pre-generated matplotlib plot
                    f.write(f"**Graphical Tree:**\n\n")
                    f.write(f"![Tree Diagram](plots/{img_filename})\n\n")
                elif HAS_GRAPHVIZ:
                    # Fallback to graphviz if matplotlib plot doesn't exist
                    try:
                        graph = generate_graphviz_tree(tree_node, actions, feature_names=feature_names, leaf_costs=solution_leaf_costs_dict, test_leaf_costs=solution_test_leaf_costs_dict)
                        if graph:
                            # Create plots directory if it doesn't exist
                            os.makedirs(plots_dir, exist_ok=True)
                            
                            # Save as PNG with solution ID
                            img_filename_base = f"tree_solution_{sol['id']}"
                            img_path = os.path.join(plots_dir, img_filename_base)
                            graph.render(img_path, format='png', cleanup=True)
                            
                            # Use relative path in markdown
                            f.write(f"**Graphical Tree:**\n\n")
                            f.write(f"![Tree Diagram](plots/{img_filename_base}.png)\n\n")
                    except Exception as e:
                        f.write(f"*Note: Could not generate graphical tree: {e}*\n\n")
            
            # Parse and display actions/features
            tree_str = sol['tree_structure']
            
            # Determine if this is a simple leaf or a decision tree
            is_simple_leaf = ',' not in tree_str
            
            if tree_node:
                if is_simple_leaf:
                    # Single action
                    f.write("**Action Applied:**\n\n")
                    action_id = tree_node.node_id
                    action_details = format_action_details(action_id, actions, include_cost=False)
                    f.write(f"{action_details}\n")
                else:
                    # Decision tree: extract all decision features and leaf actions
                    f.write("**Tree Components:**\n\n")
                    
                    # Extract all decision features (internal nodes)
                    decision_feature_ids = extract_decision_feature_ids(tree_node)
                    
                    if decision_feature_ids:
                        f.write("**Decision Features:**\n\n")
                        for feature_id in decision_feature_ids:
                            feature_name = feature_names.get(feature_id, f'Feature_{feature_id}')
                            f.write(f"- **Feature {feature_id}**: {feature_name}\n")
                        f.write("\n")
                    
                    # Extract only leaf action IDs (not internal feature nodes)
                    leaf_action_ids = extract_leaf_action_ids(tree_node)
                    
                    if leaf_action_ids:
                        f.write("**Actions in Leaf Nodes:**\n\n")
                        for action_id in leaf_action_ids:
                            action_details = format_action_details(action_id, actions, include_cost=False)
                            f.write(f"{action_details}\n")
            
            f.write("---\n\n")
        
        f.write("*Report generated by generate_results_report.py*\n")


def main(dataset_dir, output_text, model_name=None, cache_file=None, shuffle_suffix='', result_dir=None, streed_params=None):
    """Main function to generate report
    
    Args:
        dataset_dir: Path to dataset directory
        output_text: STREED output text to parse
        model_name: Model name (e.g., 'lightgbm')
        cache_file: Cost prediction cache filename (e.g., 'cost_prediction_02.csv')
        shuffle_suffix: Shuffle folder name (e.g., 'shuffle42') or '' for original (deprecated)
        result_dir: Direct path to result directory (overrides model_name/shuffle_suffix logic)
    """
    
    # Load actions and context
    actions_file = os.path.join(dataset_dir, 'actions.json')
    context_file = os.path.join(dataset_dir, 'context.json')
    
    if not os.path.exists(actions_file):
        print(f"❌ Error: actions.json not found in {dataset_dir}")
        return False

    actions = load_actions(actions_file)
    print(f"📊 Loading {len(actions)} actions from {actions_file}...")

    context = None
    if os.path.exists(context_file):
        print(f"📊 Loading context from {context_file}...")
        context = load_context(context_file)
    
    # Load action mapping if using filtered cache
    action_mapping = None
    if cache_file and model_name:
        # Check if this is a filtered cache (not the full cache)
        if cache_file != 'cost_prediction.csv':
            print(f"📊 Loading action mapping from {cache_file}...")

            # New structure: tmp/<dataset>/<model>/seed_<num>/cache_file
            # Extract seed from result_dir if available
            seed_match = re.search(r'seed_(\d+)', result_dir) if result_dir else None
            seed = seed_match.group(1) if seed_match else None

            if seed:
                # Use seed-based path
                model_dir = os.path.join(dataset_dir, model_name, f'seed_{seed}')
                cache_path = os.path.join(model_dir, cache_file)
            else:
                # Fallback to old structure
                model_dir = os.path.join(dataset_dir, model_name)
                if shuffle_suffix:
                    cache_path = os.path.join(model_dir, shuffle_suffix, cache_file)
                else:
                    cache_path = os.path.join(model_dir, cache_file)
            
            action_mapping = load_action_mapping(cache_path)
            
            if action_mapping:
                print(f"   ✓ Action mapping loaded: filtered indices will be mapped to original actions")
    
    # Parse STREED output
    results = parse_streed_output(output_text)
    print(f"\n📊 Parsing STREED output... {len(results['solutions'])} solutions")
    
    # Apply action mapping to results if needed
    if action_mapping:
        # print(f"\n📊 Applying action mapping to solutions...")
        # print(f"   ℹ️  Mapping sample: {dict(list(action_mapping.items())[:10])}")
        results = apply_action_mapping_to_results(results, action_mapping)
        # print(f"   ✓ Action mapping applied to all solutions")
    
    # Generate report
    dataset_name = os.path.basename(dataset_dir)
    
    # Determine results directory
    # New structure: tmp/<dataset>/<model>/result/<cache>/<seed>/results.md
    if result_dir:
        # Use provided result_dir directly (new nested structure)
        results_dir = result_dir
        os.makedirs(results_dir, exist_ok=True)
        output_file = os.path.join(results_dir, 'results.md')
    else:
        output_file = os.path.join(dataset_dir, 'optimization_results.md')
    
    print(f"\n📊 Generating markdown report...")
    generate_markdown_report(output_file, results, actions, context, dataset_name, model_name, dataset_dir, output_text, streed_params=streed_params)

    return True


if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python generate_results_report.py <dataset_dir> <output_text_file>")
        sys.exit(1)
    
    dataset_dir = sys.argv[1]
    output_text_file = sys.argv[2]
    
    with open(output_text_file, 'r') as f:
        output_text = f.read()
    
    success = main(dataset_dir, output_text)
    sys.exit(0 if success else 1)
