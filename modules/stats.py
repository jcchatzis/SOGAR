import argparse
import json
import re
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from reporting.solutions import SOLUTIONS_FILE, load_solutions, rank_by_train_invalidity, record_metrics

@dataclass(frozen=True)
class SolutionMetrics:
    train_cost: float
    train_flip_failure: float
    train_invalidity: float
    test_cost: float
    test_flip_failure: float
    test_invalidity: float


def _mean(values: Iterable[float]) -> float:
    vals = list(values)
    if not vals:
        raise ValueError("mean() received empty values")
    return sum(vals) / len(vals)


def _mean_abs_diff(values: Iterable[float], center: float) -> float:
    vals = list(values)
    if not vals:
        raise ValueError("mean_abs_diff() received empty values")
    return sum(abs(v - center) for v in vals) / len(vals)


def best_solution(solutions_path: Path) -> Tuple[SolutionMetrics, float]:
    """The solution with the best train invalidity (the first one of top_10_solutions.md) in a run's solutions.json,
    and the run's solve time in seconds"""
    record = load_solutions(str(solutions_path))
    ranked = rank_by_train_invalidity(record_metrics(record))
    if not ranked:
        raise ValueError(f"No solution with train instances in {solutions_path}")
    m = ranked[0]
    if m["test_invalidity"] is None:
        raise ValueError(f"Solution {m['id']} in {solutions_path} has no test instances")
    metrics = SolutionMetrics(
        train_cost=m["train_cost"],
        train_flip_failure=m["train_flip"],
        train_invalidity=m["train_invalidity"],
        test_cost=m["test_cost"],
        test_flip_failure=m["test_flip"],
        test_invalidity=m["test_invalidity"],
    )
    return metrics, record["time"]


def mean_metrics(metrics: List[SolutionMetrics]) -> SolutionMetrics:
    return SolutionMetrics(
        train_cost=_mean(m.train_cost for m in metrics),
        train_flip_failure=_mean(m.train_flip_failure for m in metrics),
        train_invalidity=_mean(m.train_invalidity for m in metrics),
        test_cost=_mean(m.test_cost for m in metrics),
        test_flip_failure=_mean(m.test_flip_failure for m in metrics),
        test_invalidity=_mean(m.test_invalidity for m in metrics),
    )


def find_first_result_dir(result_root: Path, prefix: str) -> Optional[Path]:
    if not result_root.exists() or not result_root.is_dir():
        return None

    candidates = sorted(
        [p for p in result_root.iterdir() if p.is_dir() and p.name.startswith(prefix)],
        key=lambda p: p.name,
    )
    return candidates[0] if candidates else None


# Per-fold results of a model kept after sogar.py removed its fold folders: <model>/result/folds.json, the run ("result":
# its D-N-L) and per fold the best solution's metrics and the solve time (what the reports use)
FOLDS_FILE = "folds.json"


def fold_summaries(model_dir: Path, result_name: str) -> List[dict]:
    """Per fold of model_dir with a <result_name> run: its best solution's metrics and the solve time"""
    out: List[dict] = []
    for fold_dir in iter_fold_dirs(model_dir):
        path = fold_dir / "result" / result_name / SOLUTIONS_FILE
        if path.exists():
            metrics, solve_time = best_solution(path)
            out.append({"fold": int(fold_dir.name[1:]), **asdict(metrics), "time": solve_time})
    return out


def kept_fold_results(model_dir: Path, prefix: str) -> List[Tuple[str, SolutionMetrics, Path, Optional[float]]]:
    """The per-fold results of <model>/result/FOLDS_FILE when its run's D-N-L has this prefix ([] otherwise)"""
    path = model_dir / "result" / FOLDS_FILE
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    if not str(data.get("result", "")).startswith(prefix):
        return []
    names = [f.name for f in fields(SolutionMetrics)]
    return [(f"f{d['fold']}", SolutionMetrics(**{n: d[n] for n in names}), path.parent, d.get("time")) for d in data["folds"]]


def iter_dataset_dirs(root: Path) -> List[Path]:
    if not root.exists():
        return []
    return sorted([p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")])


def iter_model_dirs(dataset_dir: Path) -> List[Path]:
    return sorted([p for p in dataset_dir.iterdir() if p.is_dir() and not p.name.startswith(".")])


def iter_fold_dirs(model_dir: Path) -> List[Path]:
    return sorted(
        [p for p in model_dir.iterdir() if p.is_dir() and re.fullmatch(r"f\d+", p.name)],
        key=lambda p: int(p.name[1:]),
    )


def fmt(x: float) -> str:
    return f"{x:.4f}"


def fmt_pm(mean_val: float, pm_val: float) -> str:
    return f"{fmt(mean_val)} ± {fmt(pm_val)}"


def generate_dataset_report(dataset_dir: Path, *, result_prefix: str) -> Optional[str]:
    # None when no model of the dataset has a result with this prefix
    lines: List[str] = ["# First Solution Mean Results", "", f"**Dataset**: {dataset_dir.name}", ""]
    has_results = False

    models = iter_model_dirs(dataset_dir)
    for model_dir in models:
        fold_dirs = iter_fold_dirs(model_dir)

        per_fold: List[Tuple[str, SolutionMetrics, Path, Optional[float]]] = []
        errors: List[Tuple[str, str]] = []

        for fold_dir in fold_dirs:
            result_root = fold_dir / "result"
            chosen = find_first_result_dir(result_root, result_prefix)
            if chosen is None:
                continue

            solutions_path = chosen / SOLUTIONS_FILE
            if not solutions_path.exists():
                continue

            try:
                first, solve_time = best_solution(solutions_path)
                per_fold.append((fold_dir.name, first, chosen, solve_time))
            except Exception as e:
                errors.append((fold_dir.name, str(e)))

        if not per_fold and not errors:
            # the fold folders were removed after a complete run (sogar.py without --debug): their kept results
            per_fold = kept_fold_results(model_dir, result_prefix)
        if not per_fold and not errors:
            continue

        has_results = True
        lines.append(f"## Model: {model_dir.name}")
        lines.append("")

        if per_fold:
            fold_metrics = [m for _, m, _, _ in per_fold]
            overall = mean_metrics(fold_metrics)
            lines.append("### Per-fold (Solution 0)")
            lines.append("")
            lines.append(
                "| Fold | Train Cost | Train Flip | Train Invalid | Test Cost | Test Flip | Test Invalid | Solve Time |"
            )
            lines.append(
                "|---:|---:|---:|---:|---:|---:|---:|---:|"
            )
            for fold_name, m, chosen, solve_time in per_fold:
                lines.append(
                    "| "
                    + fold_name[1:]
                    + " | "
                    + " | ".join(
                        [
                            fmt(m.train_cost),
                            fmt(m.train_flip_failure),
                            fmt(m.train_invalidity),
                            fmt(m.test_cost),
                            fmt(m.test_flip_failure),
                            fmt(m.test_invalidity),
                        ]
                    )
                    + " | "
                    + (f"{int(round(solve_time))}s" if solve_time is not None else "NA")
                    + " |"
                )

            lines.append("")
            lines.append("### Overall mean (Solution 0 mean across folds)")
            lines.append("")
            lines.append("± is the mean absolute deviation from the mean across folds.")
            lines.append("")

            train_cost_pm = _mean_abs_diff((m.train_cost for m in fold_metrics), overall.train_cost)
            train_flip_pm = _mean_abs_diff(
                (m.train_flip_failure for m in fold_metrics), overall.train_flip_failure
            )
            train_invalid_pm = _mean_abs_diff(
                (m.train_invalidity for m in fold_metrics), overall.train_invalidity
            )
            test_cost_pm = _mean_abs_diff((m.test_cost for m in fold_metrics), overall.test_cost)
            test_flip_pm = _mean_abs_diff(
                (m.test_flip_failure for m in fold_metrics), overall.test_flip_failure
            )
            test_invalid_pm = _mean_abs_diff(
                (m.test_invalidity for m in fold_metrics), overall.test_invalidity
            )

            solve_times = [t for _, _, _, t in per_fold if t is not None]
            solve_time_mean = _mean(solve_times) if solve_times else None

            lines.append("| Metric | Value |")
            lines.append("|---|---:|")
            lines.append(f"| Train Cost | {fmt_pm(overall.train_cost, train_cost_pm)} |")
            lines.append(
                f"| Train Flip Failure | {fmt_pm(overall.train_flip_failure, train_flip_pm)} |"
            )
            lines.append(
                f"| Train Invalidity | {fmt_pm(overall.train_invalidity, train_invalid_pm)} |"
            )
            lines.append(f"| Test Cost | {fmt_pm(overall.test_cost, test_cost_pm)} |")
            lines.append(f"| Test Flip Failure | {fmt_pm(overall.test_flip_failure, test_flip_pm)} |")
            lines.append(f"| Test Invalidity | {fmt_pm(overall.test_invalidity, test_invalid_pm)} |")
            lines.append(
                f"| Solve Time | {(f'{int(round(solve_time_mean))}s' if solve_time_mean is not None else 'NA')} |"
            )
            lines.append("")

        if errors:
            lines.append("### Missing/failed folds")
            lines.append("")
            lines.append("| Fold | Reason |")
            lines.append("|---:|---|")
            for fold_name, reason in errors:
                lines.append(f"| {fold_name[1:]} | {reason} |")
            lines.append("")

    if not has_results:
        return None
    return "\n".join(lines).rstrip() + "\n"


# the reports of a dataset folder: the file and the result folder prefix (depth and node budget) it covers
REPORTS = (("results.md", "D3-N7-L"), ("results-d2.md", "D2-N3-L"), ("results-d4.md", "D4-N15-L"))


def write_dataset_reports(dataset_dir: Path) -> List[Path]:
    """Writes the dataset's reports (REPORTS: depth 3, 2 and 4, over all its models) into dataset_dir; the files
    written (a report without any result is not written). sogar.py calls it when all folds of a model are done."""
    written: List[Path] = []
    for file_name, prefix in REPORTS:
        report = generate_dataset_report(dataset_dir, result_prefix=prefix)
        if report is not None:
            path = dataset_dir / file_name
            path.write_text(report, encoding="utf-8")
            written.append(path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parent.parent / "results" / "sogar"),
        help="Root folder containing dataset folders (default: results/sogar)",
    )
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"Invalid --root: {root}")

    dataset_dirs = iter_dataset_dirs(root)
    if not dataset_dirs:
        raise SystemExit(f"No dataset folders found in {root}")

    for dataset_dir in dataset_dirs:
        write_dataset_reports(dataset_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
