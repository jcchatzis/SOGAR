#!/usr/bin/env python3
"""
Actions Generator Script for STREED Actionable Recourse

This script handles Phase 6 of dataset preparation:
- Action generation from context.json

This script can:
- Run independently by selecting a dataset with context.json
- Be called from binarizer.py after Phase 5 (binarization) is complete

Prerequisites:
- Dataset must have context.json (created by binarizer.py Phase 4)
- Dataset should exist in sogar/<dataset>/ directory
"""

import os
import sys
import argparse
from itertools import combinations
import json
from util import CompactArrayEncoder

# ACTIONS GENERATION
def generate_actions_json(context_json_file, output_dir, combination_mode='none'):
    """
    Args:
        context_json_file: Path to the context JSON file (e.g., context_streed.json)
        output_dir: Directory where actions.json will be saved
        combination_mode: 'none', '2', '3', or 'both' (default: 'none')
                         'none' = no combinations
                         '2' = only 2-action combinations
                         '3' = only 3-action combinations
                         'both' = both 2 and 3-action combinations

    Returns:
        Path to the generated actions.json file
    """
    # Read the context JSON
    context = json.load(open(context_json_file, 'r'))
    actions, action_idx = {}, 0
    # Process feature groups
    feature_groups, atomic_features = context.get('feature_groups', {}), context.get('atomic_features', {})

    # Process feature groups
    for group_name, group_data in feature_groups.items():
        # Skip immutable features
        if not group_data['mutable']:
            continue
        subtype, features, descriptions = group_data['subtype'], group_data['features'], group_data['description']
        if subtype == 'categorical':
            # Categorical: set one feature to 1, others to 0
            for target_idx in range(len(features)):
                target_feature_name = descriptions[target_idx] if target_idx < len(descriptions) else f"{group_name}_{target_idx}"
                original_features_list = group_data['original_features']
                actions[str(action_idx)] = {
                    "type": "categorical",
                    "name": f"{target_feature_name} -> 1",  # Show value being set
                    "values": [1 if idx == target_idx else 0 for idx in range(len(features))],  # Array of 0/1 values, 1 at target_idx, 0 elsewhere
                    "original_feature_name": target_feature_name,
                    "original_feature": original_features_list[target_idx],
                    "original_features": original_features_list
                }
                action_idx += 1
        else:
            # Ordered features: ONLY relative actions (no absolute actions)
            change_direction = group_data['change']  # 'both', 'increase', 'decrease'
            step_size = group_data['step_size']  # Step size in original value space
            max_steps = group_data['max_steps']  # Maximum number of steps
            original_feature_idx = group_data['original_feature']
            # Generate positive shifts (increase): +1, +2, ..., +max_steps if requested
            if change_direction in ['both', 'increase']:
                for shift in range(1, max_steps + 1):
                    actions[str(action_idx)] = {
                        "type": "relative",
                        "name": f"{group_name} +{shift}",
                        "step": shift * step_size,
                        "original_feature_name": group_name,
                        "original_feature": original_feature_idx
                    }
                    action_idx += 1
            if change_direction in ['both', 'decrease']:
                for shift in range(1, max_steps + 1):
                    actions[str(action_idx)] = {
                        "type": "relative",
                        "name": f"{group_name} -{shift}",
                        "step": -shift * step_size,
                        "original_feature_name": group_name,
                        "original_feature": original_feature_idx
                    }
                    action_idx += 1

    for feature_idx, feature_data in atomic_features.items():
        # Skip immutable features
        if not feature_data['mutable']:
            continue
        description = feature_data['description']
        original_feature_idx = feature_data['original_feature']
        # Binary atomic actions: set to 1 (first action)
        actions[str(action_idx)] = {
            "type": "atomic",
            "name": f"{description} -> 1",
            "value": 1,
            "original_feature_name": description,
            "original_feature": original_feature_idx
        }
        action_idx += 1
        # Binary atomic actions: set to 0 (second action)
        actions[str(action_idx)] = {
            "type": "atomic",
            "name": f"{description} -> 0",
            "value": 0,
            "original_feature_name": description,
            "original_feature": original_feature_idx
        }
        action_idx += 1

    # COMBINATION GENERATION
    if combination_mode != 'none':
        # Collect all single action IDs (exclude existing combinations)
        single_action_ids = []
        single_action_names = {}
        for aid, act in actions.items():
            single_action_ids.append(aid)
            single_action_names[aid] = act['name']
        print(f"  ✅ Generated {len(single_action_ids)} single actions")

        # Pre-compute feature sets once (O(n) instead of O(n²) or O(n³))
        feature_sets = {}
        for aid in single_action_ids:
            a = actions[aid]
            feature_sets[aid] = set(a['original_features']) if a['type'] == 'categorical' else {a['original_feature']}

        # Generate 2-action combinations if requested
        if combination_mode in ['2', 'both']:
            combo_2_count = 0
            for aid1, aid2 in combinations(single_action_ids, 2):
                f1, f2 = feature_sets[aid1], feature_sets[aid2]
                if f1.isdisjoint(f2):
                    actions[str(action_idx)] = {
                        "type": "combination",
                        "name": f"{single_action_names[aid1]} AND {single_action_names[aid2]}",
                        "actions": [aid1, aid2]
                    }
                    action_idx += 1
                    combo_2_count += 1
            print(f"  ✅ Generated {combo_2_count} unique 2-action combinations")

        # Generate 3-action combinations if requested
        if combination_mode in ['3', 'both']:
            combo_3_count = 0
            for aid1, aid2, aid3 in combinations(single_action_ids, 3):
                f1, f2, f3 = feature_sets[aid1], feature_sets[aid2], feature_sets[aid3]
                if f1.isdisjoint(f2) and f1.isdisjoint(f3) and f2.isdisjoint(f3):
                    actions[str(action_idx)] = {
                        "type": "combination",
                        "name": f"{single_action_names[aid1]} AND {single_action_names[aid2]} AND {single_action_names[aid3]}",
                        "actions": [aid1, aid2, aid3],
                    }
                    action_idx += 1
                    combo_3_count += 1
            print(f"  ✅ Generated {combo_3_count} unique 3-action combinations")

    print(f"  ✅ Generated {len(actions)} actions")
    # Write JSON
    open(f"{output_dir}/actions.json", 'w').write(json.dumps(actions, cls=CompactArrayEncoder, indent=2))

def main():
    parser = argparse.ArgumentParser(description="Actions Generator for STREED Actionable Recourse")
    parser.add_argument('--dataset', type=str, required=True, help='Name of the dataset directory inside sogar/')
    parser.add_argument('--combination-mode', type=str, choices=['n', '2', '3', 'both'], default='both', help="Combination mode for actions ('n', '2', '3', 'both')")
    args = parser.parse_args()

    dataset_name = args.dataset
    sogar_dir = "sogar"
    output_dir = os.path.join(sogar_dir, dataset_name)
    print(f"📂 Using dataset: {dataset_name}")
    context_file = os.path.join(output_dir, 'context.json')
    actions_file = os.path.join(output_dir, 'actions.json')
    # Verify files exist
    if not os.path.exists(context_file):
        print(f"❌ context.json not found: {context_file}")
        print(f"   Please run binarizer.py first to create context.json")
        return
    print(f"  ✓ Context file: {context_file}")
    print()
    # Generate actions
    generate_actions_json(context_file, output_dir, combination_mode=args.combination_mode)
    print(f"  ✅ Actions saved to: {actions_file}")

if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⚠️  Process interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
