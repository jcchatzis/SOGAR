#!/usr/bin/env python3
"""
Generate Tree Visualization Plots for SOGAR Solutions
Creates PNG images for each solution's decision tree using Graphviz
"""

import re
import os
import sys
import json
from typing import Optional
try:
    import graphviz
except ImportError:
    print("Error: graphviz package not found. Install with: pip install graphviz")
    print("Also ensure Graphviz is installed on your system: brew install graphviz (macOS)")
    sys.exit(1)


class TreeNode:
    """Tree node structure"""
    def __init__(self, is_leaf=False, feature_id=None, feature_name=None, action_id=None, action_text=None):
        self.is_leaf = is_leaf
        self.feature_id = feature_id
        self.feature_name = feature_name
        self.action_id = action_id
        self.action_text = action_text
        self.train_cost = None
        self.train_flip = None
        self.train_n = None
        self.test_cost = None
        self.test_flip = None
        self.test_n = None
        self.left = None
        self.right = None


def parse_tree_from_markdown(solution_text):
    """Parse tree structure from markdown solution text"""
    
    # Extract tree visualization section
    tree_match = re.search(r'\*\*Tree Visualization:\*\*\s*```(.*?)```', solution_text, re.DOTALL)
    if not tree_match:
        return None
    
    tree_text = tree_match.group(1).strip()
    lines = tree_text.split('\n')
    
    # Parse tree structure with better indentation handling
    root = None
    node_stack = []
    current_action_node = None
    
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        
        # Remove box-drawing characters for indent calculation
        clean_line = line.replace('├──', '   ').replace('└──', '   ').replace('│', ' ')
        indent = len(clean_line) - len(clean_line.lstrip())
        
        # Check if it's a decision node
        if '🔀 Feature' in line:
            feature_match = re.search(r'Feature (\d+): (.+)', line)
            if feature_match:
                feature_id = int(feature_match.group(1))
                feature_name = feature_match.group(2).strip()
                node = TreeNode(is_leaf=False, feature_id=feature_id, feature_name=feature_name)
                
                if root is None:
                    root = node
                    node_stack = [(node, indent)]
                else:
                    # Pop stack until we find the parent
                    while len(node_stack) > 1 and node_stack[-1][1] >= indent:
                        node_stack.pop()
                    
                    if node_stack:
                        parent, parent_indent = node_stack[-1]
                        if parent.left is None:
                            parent.left = node
                        else:
                            parent.right = node
                    
                    node_stack.append((node, indent))
                
                current_action_node = None
        
        # Check if it's a leaf node (action)
        elif '🎯 Action' in line:
            action_match = re.search(r'Action (\d+): (.+)', line)
            if action_match:
                action_id = int(action_match.group(1))
                action_text = action_match.group(2).strip()
                node = TreeNode(is_leaf=True, action_id=action_id, action_text=action_text)
                
                # Pop stack until we find the parent
                while len(node_stack) > 1 and node_stack[-1][1] >= indent:
                    node_stack.pop()
                
                if node_stack:
                    parent, parent_indent = node_stack[-1]
                    if parent.left is None:
                        parent.left = node
                    else:
                        parent.right = node
                else:
                    # Single leaf tree
                    root = node
                
                current_action_node = node
        
        # Parse metrics for current action node
        elif current_action_node is not None:
            if 'train' in line and 'c=' in line:
                train_match = re.search(r'c=([\d.]+), f=([\d.]+), n=(\d+)', line)
                if train_match:
                    current_action_node.train_cost = float(train_match.group(1))
                    current_action_node.train_flip = float(train_match.group(2))
                    current_action_node.train_n = int(train_match.group(3))
            elif 'test' in line and 'c=' in line:
                test_match = re.search(r'c=([\d.]+), f=([\d.]+), n=(\d+)', line)
                if test_match:
                    current_action_node.test_cost = float(test_match.group(1))
                    current_action_node.test_flip = float(test_match.group(2))
                    current_action_node.test_n = int(test_match.group(3))
    
    return root


def escape_html(text):
    """Escape special characters for Graphviz HTML labels"""
    text = text.replace('&', '&amp;')
    text = text.replace('<', '&lt;')
    text = text.replace('>', '&gt;')
    text = text.replace('[', '&#91;')
    text = text.replace(']', '&#93;')
    text = text.replace('"', '&quot;')
    return text


def split_on_and(text):
    """Split text on 'AND'/'and' and return segments (AND removed)."""
    import re
    parts = [p.strip() for p in re.split(r'\b(?:AND|and)\b', text or '') if p.strip()]
    return parts if parts else [text or '']


def expand_action_text(action_text, step_sizes):
    # Pattern 1: Exact feature name then +N/-N/+-N
    pattern1 = r'([A-Za-z0-9_]+)\s*([+\-]{1,2})\s*(\d+)\b'

    def repl1(m):
        feat = m.group(1)
        op = m.group(2)
        steps = int(m.group(3))
        sz = step_sizes.get(feat, 1.0)
        return f'{feat} {op} {(steps * sz):.4g}'

    s = re.sub(pattern1, repl1, action_text)

    # If nothing changed and feature exists with a +N/-N elsewhere, try fallback
    if s == action_text:
        for feat, sz in step_sizes.items():
            if feat in action_text:
                # Pattern 2: just the operator and number somewhere (+N/-N)
                s = re.sub(r'([+\-])\s*(\d+)\b',
                           lambda m: f'{m.group(1)}{(int(m.group(2)) * sz):.4g}',
                           s, count=1)
                break

    return s


 

def add_node_to_graph(dot, node, node_counter, step_sizes=None):
    """Recursively add nodes and edges to Graphviz graph"""
    if node is None:
        return node_counter
    
    current_id = node_counter[0]
    node_counter[0] += 1
    
    if node.is_leaf:
        # Leaf node (action) - rounded rectangle with green color
        # Expand action text with actual step values
        expanded_text = expand_action_text(node.action_text or '', step_sizes or {})
        # Split action text on AND/and and wrap to multiple lines
        action_parts = split_on_and(expanded_text)
        action_text = '<BR/>'.join(escape_html(part) for part in action_parts)
        
        # Build label with action info and metrics
        label_parts = [f"<B>Action {node.action_id}</B>"]
        label_parts.append(f"<I>{action_text}</I>")
        
        if node.train_cost is not None:
            label_parts.append(f"<FONT POINT-SIZE='9' COLOR='#0066CC'>train: c={node.train_cost:.4f}, f={node.train_flip:.4f}, n={node.train_n}</FONT>")
        
        if node.test_cost is not None:
            label_parts.append(f"<FONT POINT-SIZE='9' COLOR='#CC0000'>test: c={node.test_cost:.4f}, f={node.test_flip:.4f}, n={node.test_n}</FONT>")
        
        label = '<BR/>'.join(label_parts)
        
        dot.node(str(current_id), f"<{label}>", 
                shape='box', 
                style='rounded,filled', 
                fillcolor='#E8F5E9',
                color='#2E7D32',
                penwidth='2.0',
                fontname='Arial',
                fontsize='10')
    else:
        # Decision node (feature) - rounded rectangle with blue color
        # Split feature name on AND/and and wrap to multiple lines
        feature_parts = split_on_and(node.feature_name or '')
        feature_name = '<BR/>'.join(escape_html(part) for part in feature_parts)
        label = f"<B>Feature {node.feature_id}</B><BR/>{feature_name}"
        
        dot.node(str(current_id), f"<{label}>", 
                shape='box', 
                style='rounded,filled', 
                fillcolor='#E3F2FD',
                color='#1565C0',
                penwidth='2.0',
                fontname='Arial',
                fontsize='11')
        
        # Add left child (0 branch)
        if node.left:
            left_id = node_counter[0]
            node_counter = add_node_to_graph(dot, node.left, node_counter, step_sizes)
            dot.edge(str(current_id), str(left_id), 
                    label='  0  ', 
                    color='#D32F2F',
                    fontcolor='#D32F2F',
                    fontsize='10',
                    fontname='Arial Bold',
                    penwidth='1.5')
        
        # Add right child (1 branch)
        if node.right:
            right_id = node_counter[0]
            node_counter = add_node_to_graph(dot, node.right, node_counter, step_sizes)
            dot.edge(str(current_id), str(right_id), 
                    label='  1  ', 
                    color='#388E3C',
                    fontcolor='#388E3C',
                    fontsize='10',
                    fontname='Arial Bold',
                    penwidth='1.5')
    
    return node_counter


def generate_tree_plot(solution_text, solution_id, output_file, dataset_name, model_name, seed, context_file=None):
    """Generate tree visualization plot for a solution using Graphviz"""
    
    # Parse tree
    root = parse_tree_from_markdown(solution_text)
    if root is None:
        print(f"⚠️  Warning: Could not parse tree for solution {solution_id}")
        return False
    
    # Load step_sizes from context.json if available
    step_sizes = {}
    if context_file and os.path.exists(context_file):
        try:
            with open(context_file, 'r') as f:
                context = json.load(f)
                # Case A: top-level 'step_size' is a mapping { feature_name: number }
                top = context.get('step_size')
                if isinstance(top, dict):
                    step_sizes = top
                else:
                    # Case B: per-feature objects contain a numeric 'step_size'
                    for key, val in context.items():
                        if isinstance(val, dict) and 'step_size' in val:
                            ss = val.get('step_size')
                            if isinstance(ss, (int, float)):
                                step_sizes[key] = ss
                if step_sizes:
                    print(f"✅ Loaded step_sizes from {context_file}: {len(step_sizes)} features")
        except Exception as e:
            print(f"⚠️  Warning: Could not load context.json: {e}")
    else:
        print(f"⚠️  Warning: context.json not found at {context_file}")
    
    # Create Graphviz graph
    dot = graphviz.Digraph(comment=f'Solution {solution_id}')
    
    # Set graph attributes for better layout
    dot.attr(rankdir='TB')  # Top to Bottom
    dot.attr('graph', 
            bgcolor='white',
            dpi='300',
            fontname='Arial',
            fontsize='14',
            label=f'Solution {solution_id} - Decision Tree\n{dataset_name} | {model_name} | seed={seed}',
            labelloc='t',
            labeljust='c',
            pad='0.5',
            ranksep='0.75',
            nodesep='0.5')
    
    # Set default node attributes
    dot.attr('node', 
            fontname='Arial',
            fontsize='10',
            margin='0.2,0.1')
    
    # Add nodes and edges recursively
    node_counter = [0]  # Use list to allow modification in recursive function
    add_node_to_graph(dot, root, node_counter, step_sizes)
    
    # Render to PNG (no post-processing)
    try:
        # Remove .png extension if present (graphviz adds it)
        output_base = output_file.replace('.png', '')
        dot.render(output_base, format='png', cleanup=True)
        return True
    except Exception as e:
        print(f"⚠️  Error rendering graph: {e}")
        return False


def generate_all_tree_plots(results_file):
    """Generate tree plots for all solutions in results file"""
    
    # print(f"\n{'='*80}")
    # print(f"Generating Tree Visualization Plots")
    # print(f"{'='*80}\n")
    
    # Read results file
    with open(results_file, 'r') as f:
        content = f.read()
    
    # Extract dataset info
    dataset_match = re.search(r'\*\*Dataset\*\*: (\w+)', content)
    dataset_name = dataset_match.group(1) if dataset_match else 'unknown'
    
    model_match = re.search(r'\*\*Model\*\*: (\w+)', content)
    model_name = model_match.group(1) if model_match else 'unknown'
    
    seed_match = re.search(r'\*\*Random Seed\*\*: (\d+)', content)
    seed = int(seed_match.group(1)) if seed_match else 0
    
    # print(f"📊 Dataset: {dataset_name}")
    # print(f"📊 Model: {model_name}")
    # print(f"📊 Seed: {seed}\n")
    
    # Create plots directory
    base_dir = os.path.dirname(results_file)
    plots_dir = os.path.join(base_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)
    print(f"📁 Output directory: {plots_dir}\n")
    
    # Look for context.json - search up the directory tree
    context_file = None
    search_dir = base_dir
    for _ in range(6):  # Search up to 6 levels
        candidate = os.path.join(search_dir, 'context.json')
        if os.path.exists(candidate):
            context_file = candidate
            break
        parent = os.path.dirname(search_dir)
        if parent == search_dir:  # Reached root
            break
        search_dir = parent
    
    # Extract all solutions
    # Use \r?\n to handle both Unix (\n) and Windows (\r\n) line endings
    solution_pattern = r'(<a id="solution-(\d+)"></a>.*?)(?=<a id="solution-\d+"></a>|---\r?\n\r?\n\*|$)'
    
    solutions = []
    for match in re.finditer(solution_pattern, content, re.DOTALL):
        solution_text = match.group(1)
        solution_id = int(match.group(2))
        solutions.append((solution_id, solution_text))
    
    # Fallback: if no solutions found with pattern, try simple anchor extraction
    if len(solutions) == 0:
        print("⚠️  Pattern matching failed, trying fallback method...")
        
        # Debug: Check file encoding and content
        print(f"   File size: {len(content)} bytes")
        print(f"   First 500 chars: {repr(content[:500])}")
        
        # Try multiple anchor patterns (with and without quotes, different formats)
        anchor_patterns = [
            r'<a id="solution-(\d+)"></a>',  # Original with double quotes
            r"<a id='solution-(\d+)'></a>",  # Single quotes
            r'<a id=solution-(\d+)></a>',    # No quotes
            r'<a\s+id\s*=\s*["\']?solution-(\d+)["\']?\s*></a>',  # Flexible whitespace
        ]
        
        solution_ids = []
        for pattern in anchor_patterns:
            solution_ids = [int(m.group(1)) for m in re.finditer(pattern, content)]
            if solution_ids:
                print(f"   ✓ Found {len(solution_ids)} anchors with pattern: {pattern}")
                break
        
        if not solution_ids:
            # Try searching for any "solution-" text
            print("   Searching for any 'solution-' references...")
            solution_refs = re.findall(r'solution-(\d+)', content, re.IGNORECASE)
            if solution_refs:
                print(f"   Found {len(solution_refs)} 'solution-' references")
                print(f"   First 10: {solution_refs[:10]}")
                # Get unique IDs
                solution_ids = sorted(set(int(x) for x in solution_refs))
                print(f"   Unique solution IDs: {len(solution_ids)}")
        
        if solution_ids:
            print(f"   Extracting {len(solution_ids)} solution sections...")
            # Split content by solution anchors (try multiple formats)
            for i, sol_id in enumerate(solution_ids):
                # Try different anchor formats
                start_markers = [
                    f'<a id="solution-{sol_id}"></a>',
                    f"<a id='solution-{sol_id}'></a>",
                    f'<a id=solution-{sol_id}></a>',
                ]
                
                start_pos = -1
                for marker in start_markers:
                    start_pos = content.find(marker)
                    if start_pos != -1:
                        break
                
                if start_pos == -1:
                    continue
                
                # Find end position (next solution or end of file)
                if i + 1 < len(solution_ids):
                    next_markers = [
                        f'<a id="solution-{solution_ids[i+1]}"></a>',
                        f"<a id='solution-{solution_ids[i+1]}'></a>",
                        f'<a id=solution-{solution_ids[i+1]}></a>',
                    ]
                    end_pos = len(content)
                    for marker in next_markers:
                        pos = content.find(marker, start_pos + 10)
                        if pos != -1:
                            end_pos = pos
                            break
                else:
                    end_pos = len(content)
                
                solution_text = content[start_pos:end_pos]
                solutions.append((sol_id, solution_text))
        else:
            print("   ❌ No solution anchors found in any format")
    
    print(f"🎨 Generating plots for {len(solutions)} solutions...\n")

    # Generate plots
    success_count = 0

    for solution_id, solution_text in solutions:
        output_file = os.path.join(plots_dir, f'tree_solution_{solution_id}.png')

        # Intentionally silent: avoid printing per-solution paths, just emit PNGs
        if generate_tree_plot(solution_text, solution_id, output_file, dataset_name, model_name, seed, context_file):
            success_count += 1
    
    return plots_dir


def main():
    """Main function"""
    
    if len(sys.argv) != 2:
        print("Usage: python generate_tree_plots.py <results.md>")
        print("\nExample:")
        print("  python generate_tree_plots.py tmp/german/lightgbm/seed_43/result/00/top_10_solutions.md")
        sys.exit(1)
    
    results_file = sys.argv[1]
    
    if not os.path.exists(results_file):
        print(f"❌ Error: File not found: {results_file}")
        sys.exit(1)
    
    generate_all_tree_plots(results_file)


if __name__ == "__main__":
    main()
