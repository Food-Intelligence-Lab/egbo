"""Compare batched-protocol results with each other and with the frozen paper runs.

The unit of comparison is the task: each method's final normalized loss
(recommended true loss after the last round, divided by the task normalizer)
is averaged over seeds within a task, then compared across the tasks that
every method covers. This follows the paper, which treats categories, not
pooled seed-by-category records, as the uncertainty unit.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .core import _data_path, get_task
from .protocol import SCHEMA_VERSION, Protocol, per_round

ARM_LABELS = {
    "egbo": "EGBO",
    "llm_unres": "LLM (any ingredients)",
    "llm_fixed": "LLM (fixed ingredients)",
    "vanilla_bo": "Vanilla BO",
    "turbo": "TuRBO",
    "random": "Random search",
}


@dataclass
class MethodCurves:
    """Per-task, per-seed normalized loss at the end of each round."""

    name: str
    source: str  # "yours" or "paper"
    curves: dict[str, list[list[float]]]  # task id -> seeds -> rounds

    def task_means(self) -> dict[str, np.ndarray]:
        return {t: np.mean(np.asarray(s, float), axis=0) for t, s in self.curves.items()}


@lru_cache(maxsize=1)
def _reference() -> dict:
    with _data_path("reference_batched_r10.json").open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _level_key(level: float) -> str:
    return "0" if level == 0 else f"{level:g}"


def reference_methods(protocol: Protocol) -> list[MethodCurves]:
    """Frozen paper arms for ``protocol`` (empty if the paper did not run it)."""
    if not protocol.is_paper_setting:
        return []
    ref, lvl = _reference(), _level_key(protocol.noise_level)
    expert = protocol.expert.split("/")[-1]
    by_arm: dict[str, dict[str, list[list[float]]]] = defaultdict(dict)
    for tid, arms in ref["experts"][protocol.expert][lvl].items():
        for arm, seeds in arms.items():
            by_arm[arm][tid] = seeds
    for tid, arms in ref["baselines"][lvl].items():
        for arm, seeds in arms.items():
            by_arm[arm][tid] = seeds
    out = []
    for arm in ARM_LABELS:
        if arm not in by_arm:
            continue
        label = ARM_LABELS[arm]
        if arm in ("egbo", "llm_unres", "llm_fixed"):
            label += f" [{expert}]"
        curves = {
            tid: [[v / get_task(tid).normalizer for v in seed] for seed in seeds]
            for tid, seeds in by_arm[arm].items()
        }
        out.append(MethodCurves(label, "paper", curves))
    return out


def load_results(paths: Iterable[Path]) -> tuple[list[MethodCurves], Protocol]:
    """Load schema-2.0 records from files or directories, grouped by method name."""
    files: list[Path] = []
    for path in paths:
        path = Path(path)
        files.extend(sorted(path.rglob("*.json")) if path.is_dir() else [path])
    grouped: dict[str, dict[str, list[list[float]]]] = defaultdict(lambda: defaultdict(list))
    protocols: set[Protocol] = set()
    for file in files:
        record = json.loads(file.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
            continue
        protocols.add(Protocol(**record["protocol"]))
        grouped[record["method"]][record["task"]].append(per_round(record))
    if not grouped:
        raise ValueError("no schema-2.0 result records found; produce them with `formulatebench run`")
    if len(protocols) > 1:
        raise ValueError(
            "results were produced under different protocols and are not comparable: "
            + "; ".join(sorted(str(p.as_dict()) for p in protocols))
        )
    methods = [MethodCurves(name, "yours", dict(tasks)) for name, tasks in grouped.items()]
    return methods, protocols.pop()


def _bootstrap_ci(values: np.ndarray, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def _wilcoxon_p(diff: np.ndarray) -> float | None:
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        return None
    nonzero = diff[diff != 0]
    if len(nonzero) == 0:
        return 1.0
    return float(wilcoxon(nonzero).pvalue)


def compare(
    mine: Sequence[MethodCurves],
    protocol: Protocol,
    include_reference: bool = True,
) -> dict:
    """Build the comparison table. The first method in ``mine`` is the focal one."""
    methods = list(mine) + (reference_methods(protocol) if include_reference else [])
    common = sorted(set.intersection(*(set(m.curves) for m in methods)))
    if not common:
        raise ValueError("the methods share no tasks")
    focal = methods[0]
    focal_final = np.array([focal.task_means()[t][-1] for t in common])
    rows = []
    for m in methods:
        means = m.task_means()
        final = np.array([means[t][-1] for t in common])
        curve = np.mean([means[t] for t in common], axis=0)
        lo, hi = _bootstrap_ci(final)
        row = {
            "method": m.name,
            "source": m.source,
            "seeds_per_task": sorted({len(m.curves[t]) for t in common}),
            "mean_final_normalized_loss": float(final.mean()),
            "ci95": [lo, hi],
            "per_round": [float(v) for v in curve],
        }
        if m is not focal:
            diff = focal_final - final  # negative = focal better
            wins, losses = int((diff < 0).sum()), int((diff > 0).sum())
            row["vs_focal"] = {
                "focal_better": wins,
                "focal_worse": losses,
                "ties": len(common) - wins - losses,
                "sign_test_p": _sign_test_p(wins, losses),
                "wilcoxon_p": _wilcoxon_p(diff),
            }
        rows.append(row)
    return {
        "protocol": protocol.as_dict(),
        "focal_method": focal.name,
        "tasks": common,
        "n_tasks": len(common),
        "reference_available": protocol.is_paper_setting,
        "methods": rows,
    }


def format_table(result: Mapping) -> str:
    p = result["protocol"]
    lines = [
        f"Protocol: {p['rounds']} rounds x {p['batch_size']} recipes, noise {p['noise_level']:g}, "
        f"round 1 = {p['init']}" + (f" ({p['expert']})" if p["init"] == "shared" else ""),
        f"Tasks compared: {result['n_tasks']} (task = unit; seeds averaged within task). "
        "Lower loss is better.",
    ]
    if result["reference_available"] and result["n_tasks"] < 24:
        lines.append("Only a subset of the 24 tasks is compared; the paper's numbers use all 24.")
    if not result["reference_available"]:
        lines.append("No frozen paper results exist for this protocol; comparing your methods only.")
    lines.append(f"Focal method: {result['focal_method']}. 'better'/'worse' count tasks where it beats / loses to each row.")
    header = f"{'method':<44} {'seeds':>5} {'loss':>7} {'95% CI':>15} {'better':>7} {'worse':>6} {'p':>7}"
    lines += ["", header, "-" * len(header)]
    for row in result["methods"]:
        seeds = row["seeds_per_task"]
        seeds_s = str(seeds[0]) if len(seeds) == 1 else f"{seeds[0]}-{seeds[-1]}"
        ci = f"[{row['ci95'][0]:.3f}, {row['ci95'][1]:.3f}]"
        name = row["method"][:42] + ("" if row["source"] == "yours" else " *")
        line = f"{name:<44} {seeds_s:>5} {row['mean_final_normalized_loss']:>7.3f} {ci:>15}"
        if "vs_focal" in row:
            v = row["vs_focal"]
            p_val = v["wilcoxon_p"] if v["wilcoxon_p"] is not None else v["sign_test_p"]
            line += f" {v['focal_better']:>7} {v['focal_worse']:>6} {p_val:>7.3f}"
        else:
            line += f" {'(focal)':>7}"
        lines.append(line)
    lines.append("")
    lines.append("* = frozen paper run. p = Wilcoxon signed-rank over tasks (sign test if SciPy is absent).")
    return "\n".join(lines)


def plot(result: Mapping, output: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for row in result["methods"]:
        rounds = np.arange(1, len(row["per_round"]) + 1)
        style = "-" if row["source"] == "yours" else "--"
        width = 2.4 if row["method"] == result["focal_method"] else 1.4
        ax.plot(rounds, row["per_round"], style, lw=width, marker="o", ms=3, label=row["method"])
    ax.set_xlabel("Round")
    ax.set_ylabel("Normalized loss of recommended recipe")
    ax.set_title(f"FormulateBench, {result['n_tasks']} tasks (lower is better)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    return output
