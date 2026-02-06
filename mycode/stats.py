import argparse
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class SolutionMetrics:
    train_cost: float
    train_flip_failure: float
    train_invalidity: float
    test_cost: float
    test_flip_failure: float
    test_invalidity: float


_METRIC_PATTERNS = {
    "train_cost": re.compile(r"^\s*-\s*\*\*Total Train Cost\*\*:\s*([0-9]*\.?[0-9]+)\s*$"),
    "train_flip_failure": re.compile(
        r"^\s*-\s*\*\*Total Train Flip Failure\*\*:\s*([0-9]*\.?[0-9]+)\s*$"
    ),
    "train_invalidity": re.compile(
        r"^\s*-\s*\*\*Total Train Invalidity\*\*:\s*([0-9]*\.?[0-9]+)\b"
    ),
    "test_cost": re.compile(r"^\s*-\s*\*\*Total Test Cost\*\*:\s*([0-9]*\.?[0-9]+)\s*$"),
    "test_flip_failure": re.compile(
        r"^\s*-\s*\*\*Total Test Flip Failure\*\*:\s*([0-9]*\.?[0-9]+)\s*$"
    ),
    "test_invalidity": re.compile(
        r"^\s*-\s*\*\*Total Test Invalidity\*\*:\s*([0-9]*\.?[0-9]+)\b"
    ),
}


_SOLVE_TIME_RE = re.compile(r"^TIME:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds\s*$", re.MULTILINE)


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


def parse_first_solution_metrics(md_path: Path) -> SolutionMetrics:
    text = md_path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    in_metrics = False
    current: Dict[str, float] = {}
    seen_any_solution = False

    for line in lines:
        if line.strip().startswith("**Solution "):
            if seen_any_solution:
                break
            seen_any_solution = True
            in_metrics = False
            current = {}
            continue

        if line.strip() == "**Metrics:**":
            in_metrics = True
            continue

        if in_metrics:
            for key, pat in _METRIC_PATTERNS.items():
                m = pat.match(line)
                if m:
                    current[key] = float(m.group(1))
                    break

            if len(current) == 6:
                return SolutionMetrics(
                    train_cost=current["train_cost"],
                    train_flip_failure=current["train_flip_failure"],
                    train_invalidity=current["train_invalidity"],
                    test_cost=current["test_cost"],
                    test_flip_failure=current["test_flip_failure"],
                    test_invalidity=current["test_invalidity"],
                )

    raise ValueError(f"Could not parse first solution metrics from {md_path}")


def parse_solve_time_seconds(streed_output_path: Path) -> float:
    text = streed_output_path.read_text(encoding="utf-8", errors="replace")
    matches = list(_SOLVE_TIME_RE.finditer(text))
    if not matches:
        raise ValueError(f"Could not parse solve time from {streed_output_path}")
    return float(matches[-1].group(1))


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


def generate_dataset_report(dataset_dir: Path, *, result_prefix: str) -> str:
    lines: List[str] = []
    lines.append("# First Solution Mean Results")
    lines.append("")
    lines.append(f"**Dataset**: {dataset_dir.name}")
    lines.append("")

    models = iter_model_dirs(dataset_dir)
    for model_dir in models:
        fold_dirs = iter_fold_dirs(model_dir)
        if not fold_dirs:
            continue

        per_fold: List[Tuple[str, SolutionMetrics, Path, Optional[float]]] = []
        errors: List[Tuple[str, str]] = []

        for fold_dir in fold_dirs:
            result_root = fold_dir / "result"
            chosen = find_first_result_dir(result_root, result_prefix)
            if chosen is None:
                continue

            md_path = chosen / "top_10_solutions.md"
            if not md_path.exists():
                continue

            try:
                first = parse_first_solution_metrics(md_path)
                solve_time: Optional[float] = None
                streed_output = chosen / "streed_output.txt"
                if streed_output.exists():
                    try:
                        solve_time = parse_solve_time_seconds(streed_output)
                    except Exception:
                        solve_time = None
                per_fold.append((fold_dir.name, first, chosen, solve_time))
            except Exception as e:
                errors.append((fold_dir.name, str(e)))

        if not per_fold and not errors:
            continue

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

    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parent / "sogar"),
        help="Root folder containing dataset folders (default: mycode/sogar)",
    )
    args = parser.parse_args()

    root = Path(args.root)
    if not root.exists() or not root.is_dir():
        raise SystemExit(f"Invalid --root: {root}")

    dataset_dirs = iter_dataset_dirs(root)
    if not dataset_dirs:
        raise SystemExit(f"No dataset folders found in {root}")

    for dataset_dir in dataset_dirs:
        report = generate_dataset_report(dataset_dir, result_prefix="D3-N7-L")
        out_path = dataset_dir / "results.md"
        out_path.write_text(report, encoding="utf-8")

        report_d2 = generate_dataset_report(dataset_dir, result_prefix="D2-N3-L")
        out_path_d2 = dataset_dir / "results-d2.md"
        out_path_d2.write_text(report_d2, encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
