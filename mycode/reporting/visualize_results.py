#!/usr/bin/env python3
"""
Visualization Script for SOGAR Results
Generates PNG plots from results.md files
"""

import re
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path


def parse_results_md(results_file):
    """Parse results.md file and extract solution data"""
    
    with open(results_file, 'r') as f:
        content = f.read()
    
    # Extract summary statistics with safe regex matching
    summary = {}
    
    def safe_match(pattern, default=0):
        match = re.search(pattern, content)
        return match.group(1) if match else default
    
    summary['total_time'] = float(safe_match(r'\*\*Total Time\*\*: ([\d.]+) seconds', '0'))
    summary['solve_time'] = float(safe_match(r'\*\*Solve Time\*\*: ([\d.]+) seconds', '0'))
    summary['solutions_found'] = int(safe_match(r'\*\*Solutions Found\*\*: (\d+)', '0'))
    summary['train_instances'] = int(safe_match(r'\*\*Train Instances\*\*: (\d+)', '0'))
    summary['test_instances'] = int(safe_match(r'\*\*Test Instances\*\*: (\d+)', '0'))
    
    # Extract dataset info - try new format first, then old format
    dataset_match = re.search(r'\*\*Dataset\*\*: (\w+) \(rows (\d+) x (\d+) features\)', content)
    if dataset_match:
        summary['dataset'] = dataset_match.group(1)
        summary['total_rows'] = int(dataset_match.group(2))
        summary['features'] = int(dataset_match.group(3))
    else:
        # New format: just dataset name, get size from Train/Test Dataset Size
        summary['dataset'] = safe_match(r'\*\*Dataset\*\*: (\w+)', 'unknown')
        # Try to get from "Train Dataset Size | 229 instances × 180 features"
        train_size_match = re.search(r'Train Dataset Size \| (\d+) instances × (\d+) features', content)
        test_size_match = re.search(r'Test Dataset Size \| (\d+) instances × (\d+) features', content)
        if train_size_match and test_size_match:
            summary['total_rows'] = int(train_size_match.group(1)) + int(test_size_match.group(1))
            summary['features'] = int(train_size_match.group(2))
        else:
            summary['total_rows'] = summary['train_instances'] + summary['test_instances']
            summary['features'] = 0
    
    summary['model'] = safe_match(r'\*\*Model\*\*: (\w+)', 'unknown')
    summary['seed'] = int(safe_match(r'\*\*Random Seed\*\*: (\d+)', '0'))
    
    # Extract all solutions with leaf data
    solutions = []
    solution_blocks = re.split(r'<a id="solution-(\d+)"></a>', content)[1:]  # Skip first empty split
    
    for i in range(0, len(solution_blocks), 2):
        if i+1 >= len(solution_blocks):
            break
            
        sol_id = int(solution_blocks[i])
        sol_content = solution_blocks[i+1]
        
        # Extract metrics
        metrics_match = re.search(
            r'- \*\*Depth\*\*: (\d+)\s*- \*\*Nodes\*\*: (\d+)\s*- \*\*Avg Path Length\*\*: ([\d.]+)\s*'
            r'- \*\*Total Train Cost\*\*: ([\d.]+)\s*- \*\*Total Train Flip Failure\*\*: ([\d.]+)\s*'
            r'- \*\*Total Train Invalidity\*\*: ([\d.]+).*?'
            r'- \*\*Total Test Cost\*\*: ([\d.]+)\s*- \*\*Total Test Flip Failure\*\*: ([\d.]+)\s*'
            r'- \*\*Total Test Invalidity\*\*: ([\d.]+)',
            sol_content, re.DOTALL
        )
        
        if not metrics_match:
            continue
            
        # Extract leaf nodes (lines with 🎯)
        # Pattern handles tree box-drawing characters (│, ├, └, etc.) and varying whitespace
        leaf_pattern = r'🎯[^\n]*\n[│\s]*train c=([\d.]+), f=([\d.]+), n=(\d+)\s*\n[│\s]*test\s+c=([\d.]+), f=([\d.]+), n=(\d+)'
        leafs = []
        for leaf_match in re.finditer(leaf_pattern, sol_content):
            leafs.append({
                'train_cost': float(leaf_match.group(1)),
                'train_flip': float(leaf_match.group(2)),
                'train_n': int(leaf_match.group(3)),
                'test_cost': float(leaf_match.group(4)),
                'test_flip': float(leaf_match.group(5)),
                'test_n': int(leaf_match.group(6))
            })
        
        sol = {
            'id': sol_id,
            'depth': int(metrics_match.group(1)),
            'nodes': int(metrics_match.group(2)),
            'avg_path_length': float(metrics_match.group(3)),
            'train_cost': float(metrics_match.group(4)),
            'train_flip': float(metrics_match.group(5)),
            'train_invalidity': float(metrics_match.group(6)),
            'test_cost': float(metrics_match.group(7)),
            'test_flip': float(metrics_match.group(8)),
            'test_invalidity': float(metrics_match.group(9)),
            'leafs': leafs
        }
        solutions.append(sol)
    
    return summary, solutions


def filter_solutions_by_leaf_consistency(solutions, cost_diff_threshold=None, flip_diff_threshold=None):
    """Filter solutions where ALL leafs have train/test differences within threshold
    
    Args:
        solutions: List of solution dictionaries with 'leafs' data
        cost_diff_threshold: Max |train_cost - test_cost| for each leaf
        flip_diff_threshold: Max |train_flip - test_flip| for each leaf
    
    Returns:
        List of solutions where all leafs meet the criteria
    """
    filtered = []
    
    for sol in solutions:
        if not sol.get('leafs'):
            continue
            
        all_leafs_valid = True
        
        for leaf in sol['leafs']:
            # Check cost difference
            if cost_diff_threshold is not None:
                cost_diff = abs(leaf['train_cost'] - leaf['test_cost'])
                if cost_diff > cost_diff_threshold:
                    all_leafs_valid = False
                    break
            
            # Check flip difference
            if flip_diff_threshold is not None:
                flip_diff = abs(leaf['train_flip'] - leaf['test_flip'])
                if flip_diff > flip_diff_threshold:
                    all_leafs_valid = False
                    break
        
        if all_leafs_valid:
            filtered.append(sol)
    
    return filtered


def plot_pareto_frontier(solutions, output_dir, dataset_name, model_name, seed):
    """Plot Pareto frontier: Cost vs Flip Failure Rate"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Train data
    train_costs = [s['train_cost'] for s in solutions]
    train_flips = [s['train_flip'] for s in solutions]
    
    ax1.scatter(train_costs, train_flips, alpha=0.6, s=100, c='blue', edgecolors='black', linewidth=1)
    ax1.set_xlabel('Average Cost per Instance', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Average Flip Failure Rate', fontsize=12, fontweight='bold')
    ax1.set_title(f'Pareto Frontier - Train Data\n{dataset_name} | {model_name} | seed={seed}', 
                  fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Annotate top 10 solutions
    top_10_train = sorted(solutions, key=lambda x: x['train_invalidity'])[:10]
    for i, sol in enumerate(top_10_train):
        ax1.annotate(f"{sol['id']}", 
                    (sol['train_cost'], sol['train_flip']),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, fontweight='bold', color='red')
    
    # Test data
    test_costs = [s['test_cost'] for s in solutions]
    test_flips = [s['test_flip'] for s in solutions]
    
    ax2.scatter(test_costs, test_flips, alpha=0.6, s=100, c='green', edgecolors='black', linewidth=1)
    ax2.set_xlabel('Average Cost per Instance', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Average Flip Failure Rate', fontsize=12, fontweight='bold')
    ax2.set_title(f'Pareto Frontier - Test Data\n{dataset_name} | {model_name} | seed={seed}', 
                  fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # Annotate top 10 solutions
    top_10_test = sorted(solutions, key=lambda x: x['test_invalidity'])[:10]
    for i, sol in enumerate(top_10_test):
        ax2.annotate(f"{sol['id']}", 
                    (sol['test_cost'], sol['test_flip']),
                    xytext=(5, 5), textcoords='offset points',
                    fontsize=8, fontweight='bold', color='red')
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'pareto_frontier.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_file}")
    plt.close()


def plot_solution_distribution(solutions, output_dir, dataset_name, model_name, seed):
    """Plot distribution of solutions by depth and nodes"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Depth distribution
    depths = [s['depth'] for s in solutions]
    depth_counts = {}
    for d in depths:
        depth_counts[d] = depth_counts.get(d, 0) + 1
    
    sorted_depths = sorted(depth_counts.keys())
    counts = [depth_counts[d] for d in sorted_depths]
    
    bars1 = ax1.bar(sorted_depths, counts, color='steelblue', edgecolor='black', linewidth=1.5)
    ax1.set_xlabel('Tree Depth', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Number of Solutions', fontsize=12, fontweight='bold')
    ax1.set_title(f'Solution Distribution by Depth\n{dataset_name} | {model_name} | seed={seed}', 
                  fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontweight='bold')
    
    # Nodes distribution
    nodes = [s['nodes'] for s in solutions]
    node_counts = {}
    for n in nodes:
        node_counts[n] = node_counts.get(n, 0) + 1
    
    sorted_nodes = sorted(node_counts.keys())
    counts = [node_counts[n] for n in sorted_nodes]
    
    bars2 = ax2.bar(sorted_nodes, counts, color='coral', edgecolor='black', linewidth=1.5)
    ax2.set_xlabel('Number of Nodes', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Number of Solutions', fontsize=12, fontweight='bold')
    ax2.set_title(f'Solution Distribution by Nodes\n{dataset_name} | {model_name} | seed={seed}', 
                  fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'solution_distribution.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_file}")
    plt.close()


def plot_top_solutions_comparison(solutions, output_dir, dataset_name, model_name, seed, top_n=10):
    """Plot comparison of top N solutions"""
    
    # Sort by train invalidity
    top_solutions = sorted(solutions, key=lambda x: x['train_invalidity'])[:top_n]
    
    fig, ax = plt.subplots(figsize=(14, 8))
    
    x = np.arange(len(top_solutions))
    width = 0.35
    
    train_costs = [s['train_cost'] for s in top_solutions]
    train_flips = [s['train_flip'] for s in top_solutions]
    test_costs = [s['test_cost'] for s in top_solutions]
    test_flips = [s['test_flip'] for s in top_solutions]
    
    # Stacked bars for train
    bars1 = ax.bar(x - width/2, train_costs, width, label='Train Cost', 
                   color='steelblue', edgecolor='black', linewidth=1)
    bars2 = ax.bar(x - width/2, train_flips, width, bottom=train_costs, 
                   label='Train Flip Failure', color='lightblue', edgecolor='black', linewidth=1)
    
    # Stacked bars for test
    bars3 = ax.bar(x + width/2, test_costs, width, label='Test Cost', 
                   color='coral', edgecolor='black', linewidth=1)
    bars4 = ax.bar(x + width/2, test_flips, width, bottom=test_costs, 
                   label='Test Flip Failure', color='lightsalmon', edgecolor='black', linewidth=1)
    
    ax.set_xlabel('Solution ID', fontsize=12, fontweight='bold')
    ax.set_ylabel('Total Score (Cost + Flip Failure)', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_n} Solutions Comparison\n{dataset_name} | {model_name} | seed={seed}', 
                 fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"#{s['id']}" for s in top_solutions])
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'top_solutions_comparison.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_file}")
    plt.close()


def plot_train_vs_test_performance(solutions, output_dir, dataset_name, model_name, seed, 
                                   cost_threshold=None, cost_diff_threshold=None,
                                   flip_threshold=None, flip_diff_threshold=None):
    """Plot train vs test performance correlation
    
    Args:
        solutions: List of solution dictionaries
        output_dir: Output directory for plots
        dataset_name: Name of dataset
        model_name: Name of model
        seed: Random seed
        cost_threshold: Optional max cost threshold to filter outliers (e.g., 0.20)
        cost_diff_threshold: Optional max |train_cost - test_cost| threshold (e.g., 0.05)
        flip_threshold: Optional max flip failure rate threshold (e.g., 0.50)
        flip_diff_threshold: Optional max |train_flip - test_flip| threshold (e.g., 0.10)
    """
    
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
    
    ax1.set_title(f'Train vs Test Cost Correlation\n{dataset_name} | {model_name} | seed={seed}{title_suffix}', 
                  fontsize=14, fontweight='bold')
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
    ax2.set_title(f'Train vs Test Flip Failure Correlation\n{dataset_name} | {model_name} | seed={seed}{title_suffix}', 
                  fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_file = os.path.join(output_dir, 'train_vs_test_correlation.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {output_file}")
    plt.close()


def main(results_file):
    """Main function to generate all plots"""
    
    # print(f"\n{'='*80}")
    # print(f"SOGAR Results Visualization")
    # print(f"{'='*80}\n")
    
    # Parse results
    print(f"📊 Parsing results from: {results_file}")
    summary, solutions = parse_results_md(results_file)
    
    print(f"✅ Parsed {len(solutions)} solutions")
    # print(f"   Dataset: {summary['dataset']}")
    # print(f"   Model: {summary['model']}")
    # print(f"   Seed: {summary['seed']}")
    # print(f"   Train instances: {summary['train_instances']}")
    # print(f"   Test instances: {summary['test_instances']}")
    
    # Create output directory
    output_dir = os.path.dirname(results_file)
    print("\n📁 Output directory: {output_dir}")
    
    # Generate plots
    print("\n🎨 Generating plots...")
    
    plot_pareto_frontier(solutions, output_dir, summary['dataset'], summary['model'], summary['seed'])
    plot_solution_distribution(solutions, output_dir, summary['dataset'], summary['model'], summary['seed'])
    plot_top_solutions_comparison(solutions, output_dir, summary['dataset'], summary['model'], summary['seed'])
    plot_train_vs_test_performance(solutions, output_dir, summary['dataset'], summary['model'], summary['seed'])

    print("✅ All plots generated successfully!")


if __name__ == "__main__":
    import sys
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate visualization plots from SOGAR results')
    parser.add_argument('results_file', help='Path to results.md file')
    parser.add_argument('--cost-threshold', type=float, default=None, 
                        help='Optional: Filter solutions by max cost (e.g., 0.15 to remove high-cost outliers)')
    parser.add_argument('--cost-diff-threshold', type=float, default=None,
                        help='Optional: Filter solutions by max |train_cost - test_cost| (e.g., 0.05 to keep only well-correlated solutions)')
    parser.add_argument('--flip-threshold', type=float, default=None,
                        help='Optional: Filter solutions by max flip failure rate (e.g., 0.50 to remove high-failure actions)')
    parser.add_argument('--flip-diff-threshold', type=float, default=None,
                        help='Optional: Filter solutions by max |train_flip - test_flip| (e.g., 0.10 to keep only well-correlated flip rates)')
    parser.add_argument('--leaf-cost-diff', type=float, default=None,
                        help='Optional: Filter solutions where ALL leafs have |train_cost - test_cost| ≤ threshold (stricter per-leaf filter)')
    parser.add_argument('--leaf-flip-diff', type=float, default=None,
                        help='Optional: Filter solutions where ALL leafs have |train_flip - test_flip| ≤ threshold (stricter per-leaf filter)')
    
    args = parser.parse_args()
    
    # If any threshold specified, regenerate correlation plot with filter
    if any([args.cost_threshold, args.cost_diff_threshold, args.flip_threshold, args.flip_diff_threshold, 
            args.leaf_cost_diff, args.leaf_flip_diff]):
        if args.cost_threshold is not None:
            print(f"\n⚠️  Cost threshold specified: {args.cost_threshold}")
            print(f"   Will exclude solutions with cost > {args.cost_threshold}")
        if args.cost_diff_threshold is not None:
            print(f"\n⚠️  Cost difference threshold specified: {args.cost_diff_threshold}")
            print(f"   Will exclude solutions with |train_cost - test_cost| > {args.cost_diff_threshold}")
        if args.flip_threshold is not None:
            print(f"\n⚠️  Flip failure threshold specified: {args.flip_threshold}")
            print(f"   Will exclude solutions with flip failure > {args.flip_threshold}")
        if args.flip_diff_threshold is not None:
            print(f"\n⚠️  Flip difference threshold specified: {args.flip_diff_threshold}")
            print(f"   Will exclude solutions with |train_flip - test_flip| > {args.flip_diff_threshold}")
        if args.leaf_cost_diff is not None:
            print(f"\n⚠️  Leaf cost difference threshold specified: {args.leaf_cost_diff}")
            print(f"   Will exclude solutions where ANY leaf has |train_cost - test_cost| > {args.leaf_cost_diff}")
        if args.leaf_flip_diff is not None:
            print(f"\n⚠️  Leaf flip difference threshold specified: {args.leaf_flip_diff}")
            print(f"   Will exclude solutions where ANY leaf has |train_flip - test_flip| > {args.leaf_flip_diff}")
        
        # Parse results
        summary, solutions = parse_results_md(args.results_file)
        output_dir = os.path.dirname(args.results_file)
        
        # Only regenerate the correlation plot with filter
        print(f"\n🎨 Regenerating correlation plot with filter...")
        print(f"   Total solutions: {len(solutions)}")
        
        # Apply filters and get filtered solutions
        filtered_solutions = solutions.copy()
        
        # Apply leaf-level filters FIRST (independent - works on all solutions)
        if args.leaf_cost_diff is not None or args.leaf_flip_diff is not None:
            print(f"  Applying leaf-level filters (independent)...")
            before_leaf_filter = len(filtered_solutions)
            filtered_solutions = filter_solutions_by_leaf_consistency(
                filtered_solutions, 
                cost_diff_threshold=args.leaf_cost_diff,
                flip_diff_threshold=args.leaf_flip_diff
            )
            print(f"  Leaf-level filter: {before_leaf_filter} → {len(filtered_solutions)} solutions")
        
        # Apply average-level filters (on top of leaf-filtered solutions)
        if args.cost_threshold is not None:
            before = len(filtered_solutions)
            filtered_solutions = [s for s in filtered_solutions if s['train_cost'] <= args.cost_threshold and s['test_cost'] <= args.cost_threshold]
            print(f"  Cost threshold filter: {before} → {len(filtered_solutions)} solutions")
        if args.cost_diff_threshold is not None:
            before = len(filtered_solutions)
            filtered_solutions = [s for s in filtered_solutions if abs(s['train_cost'] - s['test_cost']) <= args.cost_diff_threshold]
            print(f"  Cost diff filter: {before} → {len(filtered_solutions)} solutions")
        if args.flip_threshold is not None:
            before = len(filtered_solutions)
            filtered_solutions = [s for s in filtered_solutions if s['train_flip'] <= args.flip_threshold and s['test_flip'] <= args.flip_threshold]
            print(f"  Flip threshold filter: {before} → {len(filtered_solutions)} solutions")
        if args.flip_diff_threshold is not None:
            before = len(filtered_solutions)
            filtered_solutions = [s for s in filtered_solutions if abs(s['train_flip'] - s['test_flip']) <= args.flip_diff_threshold]
            print(f"  Flip diff filter: {before} → {len(filtered_solutions)} solutions")
        
        # Generate plot
        plot_train_vs_test_performance(solutions, output_dir, summary['dataset'], 
                                       summary['model'], summary['seed'], 
                                       cost_threshold=args.cost_threshold,
                                       cost_diff_threshold=args.cost_diff_threshold,
                                       flip_threshold=args.flip_threshold,
                                       flip_diff_threshold=args.flip_diff_threshold)
        print("✅ Filtered correlation plot generated!")
        
        # Save filtered solutions to markdown files
        
        # Save leaf-filtered solutions (if leaf filters were applied)
        if (args.leaf_cost_diff is not None or args.leaf_flip_diff is not None):
            leaf_only_solutions = filter_solutions_by_leaf_consistency(
                solutions.copy(),
                cost_diff_threshold=args.leaf_cost_diff,
                flip_diff_threshold=args.leaf_flip_diff
            )
            
            if len(leaf_only_solutions) < len(solutions):
                print(f"\n📝 Saving LEAF-filtered solutions to markdown...")
                leaf_only_solutions.sort(key=lambda s: s['train_cost'] + s['train_flip'])
                
                leaf_filter_parts = []
                if args.leaf_cost_diff:
                    leaf_filter_parts.append(f"leafc{args.leaf_cost_diff}")
                if args.leaf_flip_diff:
                    leaf_filter_parts.append(f"leaff{args.leaf_flip_diff}")
                leaf_filter_str = "_".join(leaf_filter_parts)
                
                leaf_md_file = os.path.join(output_dir, f'filtered_solutions_LEAF_{leaf_filter_str}.md')
                
                with open(leaf_md_file, 'w') as f:
                    f.write(f"# Filtered Solutions (LEAF-LEVEL ONLY)\n\n")
                    f.write(f"**Dataset**: {summary['dataset']}\n\n")
                    f.write(f"**Model**: {summary['model']}\n\n")
                    f.write(f"**Seed**: {summary['seed']}\n\n")
                    f.write(f"**Original Solutions**: {len(solutions)}\n\n")
                    f.write(f"**Filtered Solutions**: {len(leaf_only_solutions)}\n\n")
                    
                    f.write(f"## Filters Applied (Per-Leaf Only)\n\n")
                    if args.leaf_cost_diff:
                        f.write(f"- **ALL leafs**: |train_cost - test_cost| ≤ {args.leaf_cost_diff}\n")
                    if args.leaf_flip_diff:
                        f.write(f"- **ALL leafs**: |train_flip - test_flip| ≤ {args.leaf_flip_diff}\n")
                    
                    f.write(f"\n---\n\n")
                    f.write(f"## Solutions (Sorted by Train Invalidity)\n\n")
                    f.write("| Rank | ID | Depth | Nodes | Train Cost | Test Cost | Cost Diff | Train Flip | Test Flip | Flip Diff | Train Invalid | Test Invalid |\n")
                    f.write("|:----:|:--:|:-----:|:-----:|:----------:|:---------:|:---------:|:----------:|:---------:|:---------:|:-------------:|:------------:|\n")
                    
                    for rank, sol in enumerate(leaf_only_solutions, 1):
                        cost_diff = abs(sol['train_cost'] - sol['test_cost'])
                        flip_diff = abs(sol['train_flip'] - sol['test_flip'])
                        train_invalid = sol['train_cost'] + sol['train_flip']
                        test_invalid = sol['test_cost'] + sol['test_flip']
                        
                        f.write(f"| {rank} | {sol['id']} | {sol['depth']} | {sol['nodes']} | "
                               f"{sol['train_cost']:.4f} | {sol['test_cost']:.4f} | {cost_diff:.4f} | "
                               f"{sol['train_flip']:.4f} | {sol['test_flip']:.4f} | {flip_diff:.4f} | "
                               f"{train_invalid:.4f} | {test_invalid:.4f} |\n")
                
                print(f"   ✅ Saved LEAF-only: {leaf_md_file}")
                print(f"   Solutions: {len(leaf_only_solutions)}")
        
        # Save average-filtered solutions (if average filters were applied)
        if any([args.cost_threshold, args.cost_diff_threshold, args.flip_threshold, args.flip_diff_threshold]):
            # Apply ONLY average-level filters (no leaf filters)
            avg_filtered_solutions = solutions.copy()
            
            if args.cost_threshold is not None:
                avg_filtered_solutions = [s for s in avg_filtered_solutions if s['train_cost'] <= args.cost_threshold and s['test_cost'] <= args.cost_threshold]
            if args.cost_diff_threshold is not None:
                avg_filtered_solutions = [s for s in avg_filtered_solutions if abs(s['train_cost'] - s['test_cost']) <= args.cost_diff_threshold]
            if args.flip_threshold is not None:
                avg_filtered_solutions = [s for s in avg_filtered_solutions if s['train_flip'] <= args.flip_threshold and s['test_flip'] <= args.flip_threshold]
            if args.flip_diff_threshold is not None:
                avg_filtered_solutions = [s for s in avg_filtered_solutions if abs(s['train_flip'] - s['test_flip']) <= args.flip_diff_threshold]
            
            # Always generate markdown file when average filters are specified
            print(f"\n📝 Saving AVERAGE-filtered solutions to markdown...")
            
            # Sort by train invalidity (cost + flip failure)
            avg_filtered_solutions.sort(key=lambda s: s['train_cost'] + s['train_flip'])
            
            # Generate markdown filename (NO leaf filters)
            filter_parts = []
            if args.cost_threshold:
                filter_parts.append(f"cost{args.cost_threshold}")
            if args.cost_diff_threshold:
                filter_parts.append(f"cdiff{args.cost_diff_threshold}")
            if args.flip_threshold:
                filter_parts.append(f"flip{args.flip_threshold}")
            if args.flip_diff_threshold:
                filter_parts.append(f"fdiff{args.flip_diff_threshold}")
            filter_str = "_".join(filter_parts)
            
            md_file = os.path.join(output_dir, f'filtered_solutions_{filter_str}.md')
            
            with open(md_file, 'w') as f:
                f.write(f"# Filtered Solutions (AVERAGE-LEVEL ONLY)\n\n")
                f.write(f"**Dataset**: {summary['dataset']}\n\n")
                f.write(f"**Model**: {summary['model']}\n\n")
                f.write(f"**Seed**: {summary['seed']}\n\n")
                f.write(f"**Original Solutions**: {len(solutions)}\n\n")
                f.write(f"**Filtered Solutions**: {len(avg_filtered_solutions)}\n\n")
                
                f.write(f"## Filters Applied (Average-Level Only)\n\n")
                if args.cost_threshold:
                    f.write(f"- Cost ≤ {args.cost_threshold}\n")
                if args.cost_diff_threshold:
                    f.write(f"- |train_cost - test_cost| ≤ {args.cost_diff_threshold}\n")
                if args.flip_threshold:
                    f.write(f"- Flip failure ≤ {args.flip_threshold}\n")
                if args.flip_diff_threshold:
                    f.write(f"- |train_flip - test_flip| ≤ {args.flip_diff_threshold}\n")
                
                f.write(f"\n---\n\n")
                f.write(f"## Solutions (Sorted by Train Invalidity)\n\n")
                
                # Table header
                f.write("| Rank | ID | Depth | Nodes | Train Cost | Test Cost | Cost Diff | Train Flip | Test Flip | Flip Diff | Train Invalid | Test Invalid |\n")
                f.write("|:----:|:--:|:-----:|:-----:|:----------:|:---------:|:---------:|:----------:|:---------:|:---------:|:-------------:|:------------:|\n")
                
                # Table rows
                for rank, sol in enumerate(avg_filtered_solutions, 1):
                    cost_diff = abs(sol['train_cost'] - sol['test_cost'])
                    flip_diff = abs(sol['train_flip'] - sol['test_flip'])
                    train_invalid = sol['train_cost'] + sol['train_flip']
                    test_invalid = sol['test_cost'] + sol['test_flip']
                    
                    f.write(f"| {rank} | {sol['id']} | {sol['depth']} | {sol['nodes']} | "
                           f"{sol['train_cost']:.4f} | {sol['test_cost']:.4f} | {cost_diff:.4f} | "
                           f"{sol['train_flip']:.4f} | {sol['test_flip']:.4f} | {flip_diff:.4f} | "
                           f"{train_invalid:.4f} | {test_invalid:.4f} |\n")
            
            print(f"   ✅ Saved AVERAGE-only: {md_file}")
            print(f"   Solutions: {len(avg_filtered_solutions)}")
    else:
        # Generate all plots without filter (normal mode)
        main(args.results_file)
