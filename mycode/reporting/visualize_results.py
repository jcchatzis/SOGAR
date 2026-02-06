import re
import os
import matplotlib.pyplot as plt
import numpy as np

def get_solutions(results_file):
    with open(results_file, 'r') as f:
        content = f.read()
    # Extract all solutions with leaf data
    solutions = []
    solution_blocks = re.split(r'<a\s+id="solution-(\d+)"[^>]*></a>', content)[1:]  # Skip first empty split
    for i in range(0, len(solution_blocks), 2):
        if i+1 >= len(solution_blocks):
            break
        sol_id = int(solution_blocks[i])
        sol_content = solution_blocks[i+1]
        # Extract metrics - train metrics are required, test metrics are optional
        train_match = re.search(
            r'- \*\*Depth\*\*: (\d+)\s*'
            r'- \*\*Nodes\*\*: (\d+)\s*'
            r'(?:- \*\*Avg Path Length\*\*: ([\d.]+)\s*)?'
            r'- \*\*Total Train Cost\*\*: ([\d.]+)\s*'
            r'- \*\*Total Train Flip Failure\*\*: ([\d.]+)\s*'
            r'- \*\*Total Train Invalidity\*\*: ([\d.]+)',
            sol_content, re.DOTALL
        )
        if not train_match:
            continue
        
        # Try to extract test metrics separately (they may not exist)
        test_match = re.search(
            r'- \*\*Total Test Cost\*\*: ([\d.]+)\s*'
            r'- \*\*Total Test Flip Failure\*\*: ([\d.]+)\s*'
            r'- \*\*Total Test Invalidity\*\*: ([\d.]+)',
            sol_content, re.DOTALL
        )
        
        # Extract leaf nodes (lines with 🎯)
        # Pattern handles tree box-drawing characters (│, ├, └, etc.) and varying whitespace
        # leaf_pattern = r'🎯[^\n]*\n[│\s]*train c=([\d.]+), f=([\d.]+), n=(\d+)\s*\n[│\s]*test\s+c=([\d.]+), f=([\d.]+), n=(\d+)'
        leafs = []
        # for leaf_match in re.finditer(leaf_pattern, sol_content):
        #     leafs.append({
        #         'train_cost': float(leaf_match.group(1)),
        #         'train_flip': float(leaf_match.group(2)),
        #         'train_n': int(leaf_match.group(3)),
        #         'test_cost': float(leaf_match.group(4)),
        #         'test_flip': float(leaf_match.group(5)),
        #         'test_n': int(leaf_match.group(6))
        #     })
        
        avg_path = train_match.group(3)
        sol = {
            'id': sol_id,
            'depth': int(train_match.group(1)),
            'nodes': int(train_match.group(2)),
            'avg_path_length': float(avg_path) if avg_path is not None else None,
            'train_cost': float(train_match.group(4)),
            'train_flip': float(train_match.group(5)),
            'train_invalidity': float(train_match.group(6)),
            'test_cost': float(test_match.group(1)) if test_match else None,
            'test_flip': float(test_match.group(2)) if test_match else None,
            'test_invalidity': float(test_match.group(3)) if test_match else None,
            'leafs': leafs
        }
        solutions.append(sol)
    return solutions

def plot_pareto_frontier(solutions, output_dir, dataset_name, model_name, fold):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    # Train data
    train_costs = [s['train_cost'] for s in solutions]
    train_flips = [s['train_flip'] for s in solutions]
    ax1.scatter(train_costs, train_flips, alpha=0.6, s=100, c='blue', edgecolors='black', linewidth=1)
    ax1.set_xlabel('Average Cost per Instance', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Average Flip Failure Rate', fontsize=12, fontweight='bold')
    ax1.set_title(f'Pareto Frontier - Train Data\n{dataset_name} | {model_name} | fold={fold}', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    # Annotate top 10 solutions
    top_10_train = sorted(solutions, key=lambda x: x['train_invalidity'])[:10]
    for i, sol in enumerate(top_10_train):
        ax1.annotate(f"{sol['id']}", (sol['train_cost'], sol['train_flip']),
           xytext=(5, 5), textcoords='offset points', fontsize=8, fontweight='bold', color='red')
    # Test data - filter out solutions with missing test metrics
    solutions_with_test = [s for s in solutions if s['test_cost'] is not None and s['test_flip'] is not None]
    if solutions_with_test:
        test_costs = [s['test_cost'] for s in solutions_with_test]
        test_flips = [s['test_flip'] for s in solutions_with_test]
        ax2.scatter(test_costs, test_flips, alpha=0.6, s=100, c='green', edgecolors='black', linewidth=1)
        # Annotate top 10 solutions
        top_10_test = sorted(solutions_with_test, key=lambda x: x['test_invalidity'])[:10]
        for i, sol in enumerate(top_10_test):
            ax2.annotate(f"{sol['id']}", (sol['test_cost'], sol['test_flip']), xytext=(5, 5), textcoords='offset points', fontsize=8, fontweight='bold', color='red')
    else:
        ax2.text(0.5, 0.5, 'No test data available', ha='center', va='center', transform=ax2.transAxes, fontsize=14)
    ax2.set_xlabel('Average Cost per Instance', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Average Flip Failure Rate', fontsize=12, fontweight='bold')
    ax2.set_title(f'Pareto Frontier - Test Data\n{dataset_name} | {model_name} | fold={fold}', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'pareto_frontier.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

def plot_top_solutions_comparison(solutions, output_dir, dataset_name, model_name, fold, top_n=10):
    top_solutions = sorted(solutions, key=lambda x: x['train_invalidity'])[:top_n]
    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(top_solutions))
    width = 0.35
    train_costs = [s['train_cost'] for s in top_solutions]
    train_flips = [s['train_flip'] for s in top_solutions]
    test_costs = [s['test_cost'] if s['test_cost'] is not None else 0 for s in top_solutions]
    test_flips = [s['test_flip'] if s['test_flip'] is not None else 0 for s in top_solutions]
    # Stacked bars for train
    ax.bar(x - width/2, train_costs, width, label='Train Cost',  color='steelblue', edgecolor='black', linewidth=1)
    ax.bar(x - width/2, train_flips, width, bottom=train_costs, label='Train Flip Failure', color='lightblue', edgecolor='black', linewidth=1)
    # Stacked bars for test
    ax.bar(x + width/2, test_costs, width, label='Test Cost', color='coral', edgecolor='black', linewidth=1)
    ax.bar(x + width/2, test_flips, width, bottom=test_costs, label='Test Flip Failure', color='lightsalmon', edgecolor='black', linewidth=1)
    ax.set_xlabel('Solution ID', fontsize=12, fontweight='bold')
    ax.set_ylabel('Total Score (Cost + Flip Failure)', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_n} Solutions Comparison\n{dataset_name} | {model_name} | fold={fold}', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"#{s['id']}" for s in top_solutions])
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'top_solutions_comparison.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

def plot_train_vs_test_performance(solutions, output_dir, dataset_name, model_name, fold, cost_threshold=None, cost_diff_threshold=None, flip_threshold=None, flip_diff_threshold=None):
    # Filter solutions by cost threshold if specified
    if cost_threshold is not None:
        filtered_solutions = [s for s in solutions if s['train_cost'] <= cost_threshold and s['test_cost'] <= cost_threshold]
        print(f"  Filtered by cost: {len(solutions)} → {len(filtered_solutions)} (cost ≤ {cost_threshold})")
        solutions = filtered_solutions
    # Filter solutions by cost difference threshold if specified
    if cost_diff_threshold is not None:
        filtered_solutions = [s for s in solutions if abs(s['train_cost'] - s['test_cost']) <= cost_diff_threshold]
        print(f"  Filtered by cost diff: {len(solutions)} → {len(filtered_solutions)} (|train - test| ≤ {cost_diff_threshold})")
        solutions = filtered_solutions
    # Filter solutions by flip failure threshold if specified
    if flip_threshold is not None:
        filtered_solutions = [s for s in solutions if s['train_flip'] <= flip_threshold and s['test_flip'] <= flip_threshold]
        print(f"  Filtered by flip: {len(solutions)} → {len(filtered_solutions)} (flip ≤ {flip_threshold})")
        solutions = filtered_solutions
    # Filter solutions by flip failure difference threshold if specified
    if flip_diff_threshold is not None:
        filtered_solutions = [s for s in solutions if abs(s['train_flip'] - s['test_flip']) <= flip_diff_threshold]
        print(f"  Filtered by flip diff: {len(solutions)} → {len(filtered_solutions)} (|train - test| ≤ {flip_diff_threshold})")
        solutions = filtered_solutions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    # Cost correlation
    train_costs = [s['train_cost'] for s in solutions]
    test_costs = [s['test_cost'] for s in solutions]
    ax1.scatter(train_costs, test_costs, alpha=0.6, s=100, c='purple', edgecolors='black', linewidth=1)
    # Add diagonal line (perfect correlation)
    if train_costs and test_costs:
        min_val = min(min(train_costs), min(test_costs))
        max_val = max(max(train_costs), max(test_costs))
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Correlation')
        ax1.legend()
    ax1.set_xlabel('Train Cost', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Test Cost', fontsize=12, fontweight='bold')
    # Build title suffix based on filters
    title_parts = []
    if cost_threshold:
        title_parts.append(f'cost ≤ {cost_threshold}')
    if cost_diff_threshold:
        title_parts.append(f'|cost_diff| ≤ {cost_diff_threshold}')
    if flip_threshold:
        title_parts.append(f'flip ≤ {flip_threshold}')
    if flip_diff_threshold:
        title_parts.append(f'|flip_diff| ≤ {flip_diff_threshold}')
    title_suffix = f' (filtered: {", ".join(title_parts)})' if title_parts else ''
    
    ax1.set_title(f'Train vs Test Cost Correlation\n{dataset_name} | {model_name} | fold={fold}{title_suffix}', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Flip failure correlation
    train_flips = [s['train_flip'] for s in solutions]
    test_flips = [s['test_flip'] for s in solutions]
    
    ax2.scatter(train_flips, test_flips, alpha=0.6, s=100, c='orange', edgecolors='black', linewidth=1)
    
    # Add diagonal line (perfect correlation)
    if train_flips and test_flips:
        min_val = min(min(train_flips), min(test_flips))
        max_val = max(max(train_flips), max(test_flips))
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Correlation')
        ax2.legend()
    
    ax2.set_xlabel('Train Flip Failure', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Test Flip Failure', fontsize=12, fontweight='bold')
    ax2.set_title(f'Train vs Test Flip Failure Correlation\n{dataset_name} | {model_name} | fold={fold}{title_suffix}', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'train_vs_test_correlation.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

def generate_plots(results_file, dataset_name, model_name, fold):
    solutions = get_solutions(results_file)
    base_dir = os.path.dirname(results_file)
    plot_pareto_frontier(solutions, base_dir, dataset_name, model_name, fold)
    plot_top_solutions_comparison(solutions, base_dir, dataset_name, model_name, fold)
    plot_train_vs_test_performance(solutions, base_dir, dataset_name, model_name, fold)

