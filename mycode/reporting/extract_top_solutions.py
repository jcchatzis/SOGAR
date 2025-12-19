#!/usr/bin/env python3
"""
Extract Top N Solutions from SOGAR Results
Creates a concise markdown report with only the best solutions
"""

import re
import os
import sys

def parse_results_md(results_file):
    """Parse results.md file and extract all data"""
    
    with open(results_file, 'r') as f:
        content = f.read()
    
    # Extract header section (everything before "## Optimization Solutions")
    header_match = re.search(r'^(.*?)(?=## Optimization Solutions)', content, re.DOTALL)
    header = header_match.group(1) if header_match else ""
    
    # Extract individual solutions
    solutions = []
    solution_pattern = r'(<a id="solution-\d+"></a>.*?)(?=<a id="solution-\d+"></a>|$)'
    
    for match in re.finditer(solution_pattern, content, re.DOTALL):
        solution_text = match.group(1)
        
        # Extract solution ID
        id_match = re.search(r'<a id="solution-(\d+)"></a>', solution_text)
        if not id_match:
            continue
        
        solution_id = int(id_match.group(1))
        
        # Extract metrics
        metrics = {}
        metrics['depth'] = int(re.search(r'- \*\*Depth\*\*: (\d+)', solution_text).group(1))
        metrics['nodes'] = int(re.search(r'- \*\*Nodes\*\*: (\d+)', solution_text).group(1))
        metrics['train_cost'] = float(re.search(r'- \*\*Total Train Cost\*\*: ([\d.]+)', solution_text).group(1))
        metrics['train_flip'] = float(re.search(r'- \*\*Total Train Flip Failure\*\*: ([\d.]+)', solution_text).group(1))
        metrics['train_invalidity'] = float(re.search(r'- \*\*Total Train Invalidity\*\*: ([\d.]+)', solution_text).group(1))
        metrics['test_cost'] = float(re.search(r'- \*\*Total Test Cost\*\*: ([\d.]+)', solution_text).group(1))
        metrics['test_flip'] = float(re.search(r'- \*\*Total Test Flip Failure\*\*: ([\d.]+)', solution_text).group(1))
        metrics['test_invalidity'] = float(re.search(r'- \*\*Total Test Invalidity\*\*: ([\d.]+)', solution_text).group(1))
        
        solutions.append({
            'id': solution_id,
            'text': solution_text,
            'metrics': metrics
        })
    
    return header, solutions


def create_top_n_report(results_file, top_n=10, output_file=None):
    """Create markdown report with top N solutions"""
    
    print(f"\n{'='*80}")
    print(f"Extracting Top {top_n} Solutions")
    print(f"{'='*80}\n")
    
    # Parse results
    print(f"📊 Parsing results from: {results_file}")
    header, solutions = parse_results_md(results_file)
    
    print(f"✅ Parsed {len(solutions)} solutions")
    
    # Sort by train invalidity (lower is better)
    sorted_solutions = sorted(solutions, key=lambda x: x['metrics']['train_invalidity'])
    top_solutions = sorted_solutions[:top_n]
    
    print(f"🏆 Selected top {len(top_solutions)} solutions")
    
    # Update header to reflect top N
    header = header.replace('## Summary', f'## Summary (Top {top_n} Solutions Only)')
    
    # Update solutions found count
    header = re.sub(
        r'- \*\*Solutions Found\*\*: \d+',
        f'- **Solutions Found**: {len(top_solutions)} (showing top {top_n} from {len(solutions)} total)',
        header
    )
    
    # Create new rankings table for top N
    rankings_section = "\n<a id=\"rankings\"></a>\n### Solution Rankings (Top 10)\n\n"
    rankings_section += "| Rank | Train | | | | | | Test | | | | | |\n"
    rankings_section += "|:----:|:-----:|:-----:|:-----:|:-----:|:-----:|:-----:|:----:|:----:|:----:|:----:|:----:|:----:|\n"
    rankings_section += "| | **🔹** | **Cost** | **🔹** | **Flip** | **🔹** | **Combined** | **🔹** | **Cost** | **🔹** | **Flip** | **🔹** | **Combined** |\n"
    
    # Sort for different metrics
    by_train_cost = sorted(top_solutions, key=lambda x: x['metrics']['train_cost'])
    by_train_flip = sorted(top_solutions, key=lambda x: x['metrics']['train_flip'])
    by_train_combined = sorted(top_solutions, key=lambda x: x['metrics']['train_invalidity'])
    by_test_cost = sorted(top_solutions, key=lambda x: x['metrics']['test_cost'])
    by_test_flip = sorted(top_solutions, key=lambda x: x['metrics']['test_flip'])
    by_test_combined = sorted(top_solutions, key=lambda x: x['metrics']['test_invalidity'])
    
    for rank in range(min(10, len(top_solutions))):
        line = f"| {rank+1} "
        
        # Train rankings
        sol = by_train_cost[rank]
        line += f"| [#{sol['id']}](#solution-{sol['id']}) | {sol['metrics']['train_cost']:.4f} "
        
        sol = by_train_flip[rank]
        line += f"| [#{sol['id']}](#solution-{sol['id']}) | {sol['metrics']['train_flip']:.4f} "
        
        sol = by_train_combined[rank]
        line += f"| [#{sol['id']}](#solution-{sol['id']}) | {sol['metrics']['train_invalidity']:.4f} "
        
        # Test rankings
        sol = by_test_cost[rank]
        line += f"| [#{sol['id']}](#solution-{sol['id']}) | {sol['metrics']['test_cost']:.4f} "
        
        sol = by_test_flip[rank]
        line += f"| [#{sol['id']}](#solution-{sol['id']}) | {sol['metrics']['test_flip']:.4f} "
        
        sol = by_test_combined[rank]
        line += f"| [#{sol['id']}](#solution-{sol['id']}) | {sol['metrics']['test_invalidity']:.4f} |\n"
        
        rankings_section += line
    
    rankings_section += "\n---\n"
    
    # Replace rankings section in header
    header = re.sub(
        r'<a id="rankings"></a>.*?---\n',
        rankings_section,
        header,
        flags=re.DOTALL
    )
    
    # Build output
    output = header
    output += "\n## Optimization Solutions (Top 10 by Train Invalidity)\n\n"
    output += "Solutions are ordered by train invalidity score (cost + flip failure).\n\n"
    
    for sol in top_solutions:
        output += sol['text']
    
    # Add footer
    output += "\n---\n\n"
    output += f"*Top {top_n} solutions extracted from {len(solutions)} total solutions*\n\n"
    output += "*Report generated by extract_top_solutions.py*\n"
    
    # Determine output file
    if output_file is None:
        base_dir = os.path.dirname(results_file)
        output_file = os.path.join(base_dir, f'top_{top_n}_solutions.md')
    
    # Write output
    with open(output_file, 'w') as f:
        f.write(output)
    
    print(f"\n✅ Created: {output_file}")
    
    # Print summary
    print(f"\n{'='*80}")
    print(f"Top {top_n} Solutions Summary")
    print(f"{'='*80}\n")
    
    for i, sol in enumerate(top_solutions, 1):
        m = sol['metrics']
        print(f"{i:2d}. Solution #{sol['id']:3d} | "
              f"Train: cost={m['train_cost']:.4f}, flip={m['train_flip']:.4f}, total={m['train_invalidity']:.4f} | "
              f"Test: cost={m['test_cost']:.4f}, flip={m['test_flip']:.4f}, total={m['test_invalidity']:.4f}")
    
    print(f"\n{'='*80}\n")
    
    return output_file


def main():
    """Main function"""
    
    if len(sys.argv) < 2:
        print("Usage: python extract_top_solutions.py <results.md> [top_n] [output_file]")
        print("\nExamples:")
        print("  python extract_top_solutions.py results.md")
        print("  python extract_top_solutions.py results.md 20")
        print("  python extract_top_solutions.py results.md 10 top_10.md")
        sys.exit(1)
    
    results_file = sys.argv[1]
    top_n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    output_file = sys.argv[3] if len(sys.argv) > 3 else None
    
    if not os.path.exists(results_file):
        print(f"❌ Error: File not found: {results_file}")
        sys.exit(1)
    
    create_top_n_report(results_file, top_n, output_file)


if __name__ == "__main__":
    main()
