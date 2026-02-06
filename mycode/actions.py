import os
import argparse
from itertools import combinations, permutations
import json
from util import CompactArrayEncoder

sogar_dir = os.path.join(os.path.dirname(__file__), 'sogar')

def generate_actions_json(context_json_file, output_dir, combination_mode='none', include_categorical=True, categorical_mode='target'):
    context = json.load(open(context_json_file, 'r'))
    actions, action_idx = {}, 0
    feature_groups, atomic_features = context.get('feature_groups', {}), context.get('atomic_features', {})

    for group_name, group_data in feature_groups.items():
        if not group_data['mutable']:
            continue
        subtype, features, descriptions = group_data['subtype'], group_data['features'], group_data['description']
        if subtype == 'categorical':
            if include_categorical:
                original_features_list = group_data['original_features']
                if categorical_mode == 'target':
                    # Categorical: set one feature to 1, others to 0
                    for target_idx in range(len(features)):
                        target_feature_name = descriptions[target_idx] if target_idx < len(descriptions) else f"{group_name}_{target_idx}"
                        actions[str(action_idx)] = {
                            "type": "categorical",
                            "name": f"{target_feature_name} -> 1",
                            "values": [1 if idx == target_idx else 0 for idx in range(len(features))],
                            "original_feature_name": target_feature_name,
                            "original_feature": original_features_list[target_idx],
                            "original_features": original_features_list
                        }
                        action_idx += 1
                else:
                    allowed_to = group_data.get('to', None)
                    allowed_from_to = group_data.get('from_to', None)
                    for from_idx, to_idx in permutations(range(len(features)), 2):
                        from_name = descriptions[from_idx] if from_idx < len(descriptions) else f"{group_name}_{from_idx}"
                        to_name = descriptions[to_idx] if to_idx < len(descriptions) else f"{group_name}_{to_idx}"
                        if allowed_to is not None and to_name not in allowed_to:
                            continue
                        if allowed_from_to is not None:
                            allowed_tos_for_current_from = None
                            for f, t_list in allowed_from_to:
                                if f == from_name:
                                    allowed_tos_for_current_from = t_list
                                    break
                            if allowed_tos_for_current_from is not None and to_name not in allowed_tos_for_current_from:
                                continue
                        actions[str(action_idx)] = {
                            "type": "categorical_from_to",
                            "name": f"{from_name} -> {to_name}",
                            "from_idx": from_idx,
                            "to_idx": to_idx,
                            "from_values": [1 if idx == from_idx else 0 for idx in range(len(features))],
                            "to_values": [1 if idx == to_idx else 0 for idx in range(len(features))],
                            "original_feature_name_from": from_name,
                            "original_feature_name_to": to_name,
                            "original_feature_from": original_features_list[from_idx],
                            "original_feature_to": original_features_list[to_idx],
                            "original_features": original_features_list
                        }
                        action_idx += 1
        else:
            change_direction = group_data.get('change')  # 'both', 'increase', 'decrease'
            step_size = group_data.get('step_size')  # Step size in original value space
            max_steps = group_data.get('max_steps')  # Maximum number of steps
            original_feature_idx = group_data.get('original_feature')
            if change_direction is None or step_size is None or max_steps is None or original_feature_idx is None:
                print(f"    Skipping ordered group '{group_name}': missing step-change metadata")
                continue

            if change_direction in ['both', 'increase']:
                for shift in range(1, max_steps + 1):
                    step_shift = shift * step_size
                    actions[str(action_idx)] = {
                        "type": "relative",
                        "name": f"{group_name} +{step_shift}",
                        "step": step_shift,
                        "original_feature_name": group_name,
                        "original_feature": original_feature_idx
                    }
                    action_idx += 1
            if change_direction in ['both', 'decrease']:
                for shift in range(1, max_steps + 1):
                    step_shift = shift * step_size
                    actions[str(action_idx)] = {
                        "type": "relative",
                        "name": f"{group_name} -{step_shift}",
                        "step": -step_shift,
                        "original_feature_name": group_name,
                        "original_feature": original_feature_idx
                    }
                    action_idx += 1

    for feature_idx, feature_data in atomic_features.items():
        if not feature_data['mutable']:
            continue
        description = feature_data['description']
        original_feature_idx = feature_data['original_feature']
        changes = feature_data.get('changes', [0, 1])
        if 1 in changes:
            actions[str(action_idx)] = {
                "type": "atomic",
                "name": f"{description} -> 1",
                "value": 1,
                "original_feature_name": description,
                "original_feature": original_feature_idx
            }
            action_idx += 1
        if 0 in changes:
            actions[str(action_idx)] = {
                "type": "atomic",
                "name": f"{description} -> 0",
                "value": 0,
                "original_feature_name": description,
                "original_feature": original_feature_idx
            }
            action_idx += 1

    if combination_mode != 'none':
        single_action_ids = []
        single_action_names = {}
        for aid, act in actions.items():
            single_action_ids.append(aid)
            single_action_names[aid] = act['name']
        print(f"   Generated {len(single_action_ids)} single actions")

        feature_sets = {}
        action_types = {}
        for aid in single_action_ids:
            a = actions[aid]
            feature_sets[aid] = set(a['original_features']) if a['type'] in ('categorical', 'categorical_from_to') else {a['original_feature']}
            action_types[aid] = a['type']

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
            print(f"   Generated {combo_2_count} unique 2-action combinations")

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
            print(f"   Generated {combo_3_count} unique 3-action combinations")

    print(f"   Generated {len(actions)} actions")
    open(f"{output_dir}/actions.json", 'w').write(json.dumps(actions, cls=CompactArrayEncoder, indent=2))

def main():
    parser = argparse.ArgumentParser(description="Actions Generator for STREED Actionable Recourse")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--dataset', type=str, help='Name of the dataset directory inside sogar/')
    group.add_argument('--all', action='store_true', help='Generate actions for all datasets inside sogar/')
    parser.add_argument('--combination-mode', type=str, choices=['n', '2', '3', 'both'], default='both', help="Combination mode for actions ('n', '2', '3', 'both')")
    parser.add_argument('--categorical-mode', type=int, choices=[1, 2], default=1, help='Categorical mode: 1=target only, 2=from->to')
    cat_group = parser.add_mutually_exclusive_group(required=False)
    cat_group.add_argument('--categorical', action='store_true', help='Include categorical actions (non-interactive).')
    cat_group.add_argument('--no-categorical', action='store_true', help='Do not include categorical actions (non-interactive).')
    args = parser.parse_args()

    combination_mode = 'none' if args.combination_mode == 'n' else args.combination_mode
    categorical_mode = 'target' if args.categorical_mode == 1 else 'from_to'

    def _resolve_include_categorical(force_include=False):
        if force_include:
            return True
        if args.categorical:
            return True
        if args.no_categorical:
            return False
        include = input("Include categorical actions? (y/n) [y]: ").strip().lower()
        return include != 'n'

    def _effective_categorical_mode(force_noninteractive=False, include_categorical=True):
        if force_noninteractive or not include_categorical or args.categorical or args.no_categorical:
            return categorical_mode
        cat_mode_input = input("Categorical mode: (1) target only, (2) from->to [1]: ").strip()
        return 'from_to' if cat_mode_input == '2' else 'target'

    def _generate_for_dataset(dataset_name, force_include_categorical=False):
        output_dir = os.path.join(sogar_dir, dataset_name)
        context_file = os.path.join(output_dir, 'context.json')
        actions_file = os.path.join(output_dir, 'actions.json')

        if not os.path.exists(context_file):
            print(f"  Skipping '{dataset_name}': context.json not found: {context_file}")
            return False

        include_categorical = _resolve_include_categorical(force_include=force_include_categorical)
        effective_mode = _effective_categorical_mode(
            force_noninteractive=force_include_categorical,
            include_categorical=include_categorical,
        )

        print()
        print(f"### Actions for dataset: {dataset_name}")
        generate_actions_json(
            context_file,
            output_dir,
            combination_mode=combination_mode,
            include_categorical=include_categorical,
            categorical_mode=effective_mode,
        )
        print(f"   Actions saved to : sogar/{dataset_name}/actions.json")
        return True

    if args.all:
        dataset_names = sorted(
            d for d in os.listdir(sogar_dir)
            if os.path.isdir(os.path.join(sogar_dir, d))
        )
        if not dataset_names:
            print(f" No datasets found in {sogar_dir}")
            return
        ok = 0
        for dataset_name in dataset_names:
            if _generate_for_dataset(dataset_name, force_include_categorical=True):
                ok += 1
        print(f"Finished : generated actions for {ok}/{len(dataset_names)} datasets")
        return

    _generate_for_dataset(args.dataset, force_include_categorical=False)

if __name__ == '__main__':
    main()
