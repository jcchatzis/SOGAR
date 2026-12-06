import os
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np


def _run_label(dataset_name, model_name, fold, depth=None, min_leaf=None):
    # the title line of every plot: dataset | model | fold, and the tree's max depth d and min leaf size l when known
    label = f'{dataset_name} | {model_name} | fold={fold}'
    if depth is not None and min_leaf is not None:
        label += f' | d = {depth}, l = {min_leaf}'
    return label


def _stamp(fig, created):
    # when the plot was made, small in the bottom right corner (tight_layout leaves room for it)
    if created:
        fig.text(0.995, 0.005, f'created {created}', ha='right', va='bottom', fontsize=9, color='dimgray')

def plot_pareto_frontier(solutions, output_dir, dataset_name, model_name, fold, depth=None, min_leaf=None, created=None):
    label = _run_label(dataset_name, model_name, fold, depth, min_leaf)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    train_costs = [s['train_cost'] for s in solutions]
    train_flips = [s['train_flip'] for s in solutions]
    ax1.scatter(train_costs, train_flips, alpha=0.6, s=100, c='blue', edgecolors='black', linewidth=1)
    ax1.set_xlabel('Average Cost per Instance', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Average Flip Failure Rate', fontsize=12, fontweight='bold')
    ax1.set_title(f'Pareto Frontier - Train Data\n{label}', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    top_10_train = sorted(solutions, key=lambda x: x['train_invalidity'])[:10]
    for i, sol in enumerate(top_10_train):
        ax1.annotate(f"{sol['id']}", (sol['train_cost'], sol['train_flip']),
           xytext=(5, 5), textcoords='offset points', fontsize=8, fontweight='bold', color='red')
    solutions_with_test = [s for s in solutions if s['test_cost'] is not None and s['test_flip'] is not None]
    if solutions_with_test:
        test_costs = [s['test_cost'] for s in solutions_with_test]
        test_flips = [s['test_flip'] for s in solutions_with_test]
        ax2.scatter(test_costs, test_flips, alpha=0.6, s=100, c='green', edgecolors='black', linewidth=1)
        top_10_test = sorted(solutions_with_test, key=lambda x: x['test_invalidity'])[:10]
        for i, sol in enumerate(top_10_test):
            ax2.annotate(f"{sol['id']}", (sol['test_cost'], sol['test_flip']), xytext=(5, 5), textcoords='offset points', fontsize=8, fontweight='bold', color='red')
    else:
        ax2.text(0.5, 0.5, 'No test data available', ha='center', va='center', transform=ax2.transAxes, fontsize=14)
    ax2.set_xlabel('Average Cost per Instance', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Average Flip Failure Rate', fontsize=12, fontweight='bold')
    ax2.set_title(f'Pareto Frontier - Test Data\n{label}', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    _stamp(fig, created)
    plt.tight_layout(rect=(0, 0.03, 1, 1) if created else None)
    output_file = os.path.join(output_dir, 'pareto_frontier.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

def plot_top_solutions_comparison(solutions, output_dir, dataset_name, model_name, fold, top_n=10, depth=None,
                                  min_leaf=None, created=None):
    label = _run_label(dataset_name, model_name, fold, depth, min_leaf)
    top_solutions = sorted(solutions, key=lambda s: s['train_invalidity'])[:top_n]
    fig, ax = plt.subplots(figsize=(14, 8))
    x = np.arange(len(top_solutions))
    width = 0.35
    train_costs = [s['train_cost'] for s in top_solutions]
    train_flips = [s['train_flip'] for s in top_solutions]
    test_costs = [s['test_cost'] if s['test_cost'] is not None else 0 for s in top_solutions]
    test_flips = [s['test_flip'] if s['test_flip'] is not None else 0 for s in top_solutions]
    ax.bar(x - width/2, train_costs, width, label='Train Cost',  color='steelblue', edgecolor='black', linewidth=1)
    ax.bar(x - width/2, train_flips, width, bottom=train_costs, label='Train Flip Failure', color='lightblue', edgecolor='black', linewidth=1)
    ax.bar(x + width/2, test_costs, width, label='Test Cost', color='coral', edgecolor='black', linewidth=1)
    ax.bar(x + width/2, test_flips, width, bottom=test_costs, label='Test Flip Failure', color='lightsalmon', edgecolor='black', linewidth=1)
    ax.set_xlabel('Solution ID', fontsize=12, fontweight='bold')
    ax.set_ylabel('Total Score (Cost + Flip Failure)', fontsize=12, fontweight='bold')
    ax.set_title(f'Top {top_n} Solutions Comparison\n{label}', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"#{s['id']}" for s in top_solutions])
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    _stamp(fig, created)
    plt.tight_layout(rect=(0, 0.03, 1, 1) if created else None)
    output_file = os.path.join(output_dir, 'top_solutions_comparison.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

def plot_train_vs_test_performance(solutions, output_dir, dataset_name, model_name, fold, cost_threshold=None, cost_diff_threshold=None, flip_threshold=None, flip_diff_threshold=None,
                                   depth=None, min_leaf=None, created=None):
    label = _run_label(dataset_name, model_name, fold, depth, min_leaf)
    if cost_threshold is not None:
        filtered_solutions = [s for s in solutions if s['train_cost'] <= cost_threshold and s['test_cost'] <= cost_threshold]
        print(f"  Filtered by cost: {len(solutions)} → {len(filtered_solutions)} (cost ≤ {cost_threshold})")
        solutions = filtered_solutions
    if cost_diff_threshold is not None:
        filtered_solutions = [s for s in solutions if abs(s['train_cost'] - s['test_cost']) <= cost_diff_threshold]
        print(f"  Filtered by cost diff: {len(solutions)} → {len(filtered_solutions)} (|train - test| ≤ {cost_diff_threshold})")
        solutions = filtered_solutions
    if flip_threshold is not None:
        filtered_solutions = [s for s in solutions if s['train_flip'] <= flip_threshold and s['test_flip'] <= flip_threshold]
        print(f"  Filtered by flip: {len(solutions)} → {len(filtered_solutions)} (flip ≤ {flip_threshold})")
        solutions = filtered_solutions
    if flip_diff_threshold is not None:
        filtered_solutions = [s for s in solutions if abs(s['train_flip'] - s['test_flip']) <= flip_diff_threshold]
        print(f"  Filtered by flip diff: {len(solutions)} → {len(filtered_solutions)} (|train - test| ≤ {flip_diff_threshold})")
        solutions = filtered_solutions
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    train_costs = [s['train_cost'] for s in solutions]
    test_costs = [s['test_cost'] for s in solutions]
    ax1.scatter(train_costs, test_costs, alpha=0.6, s=100, c='purple', edgecolors='black', linewidth=1)
    if train_costs and test_costs:
        min_val = min(min(train_costs), min(test_costs))
        max_val = max(max(train_costs), max(test_costs))
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Correlation')
        ax1.legend()
    ax1.set_xlabel('Train Cost', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Test Cost', fontsize=12, fontweight='bold')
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
    
    ax1.set_title(f'Train vs Test Cost Correlation\n{label}{title_suffix}', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    train_flips = [s['train_flip'] for s in solutions]
    test_flips = [s['test_flip'] for s in solutions]
    
    ax2.scatter(train_flips, test_flips, alpha=0.6, s=100, c='orange', edgecolors='black', linewidth=1)
    
    if train_flips and test_flips:
        min_val = min(min(train_flips), min(test_flips))
        max_val = max(max(train_flips), max(test_flips))
        ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Correlation')
        ax2.legend()
    
    ax2.set_xlabel('Train Flip Failure', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Test Flip Failure', fontsize=12, fontweight='bold')
    ax2.set_title(f'Train vs Test Flip Failure Correlation\n{label}{title_suffix}', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    _stamp(fig, created)
    plt.tight_layout(rect=(0, 0.03, 1, 1) if created else None)
    output_file = os.path.join(output_dir, 'train_vs_test_correlation.png')
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.close()

def generate_plots(solutions, output_dir, dataset_name, model_name, fold, depth=None, min_leaf=None):
    """The three plots in output_dir; solutions: per solution its metrics, in solution order
    (reporting.solutions.record_metrics, as generate_results_report.main returns them). depth / min_leaf: the solver's
    max depth and min leaf size, shown as "d = .., l = .." in the titles; every plot is stamped with its creation time
    (the same for the three)."""
    created = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    common = dict(depth=depth, min_leaf=min_leaf, created=created)
    plot_pareto_frontier(solutions, output_dir, dataset_name, model_name, fold, **common)
    plot_top_solutions_comparison(solutions, output_dir, dataset_name, model_name, fold, **common)
    plot_train_vs_test_performance(solutions, output_dir, dataset_name, model_name, fold, **common)

