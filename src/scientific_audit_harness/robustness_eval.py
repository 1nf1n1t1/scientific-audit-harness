"""Leakage-free splitting guards and bootstrap rank-stability evaluation for scientific ML."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr


def assert_no_group_leakage(
    train_groups: Sequence[str],
    test_groups: Sequence[str],
) -> None:
    """Raise ValueError if any document/paper/entity group appears in both splits."""
    overlap = set(train_groups) & set(test_groups)
    if overlap:
        sample = sorted(overlap)[:5]
        raise ValueError(
            f"Group leakage detected across train/test splits ({len(overlap)} shared groups, e.g. {sample})."
        )


def group_kfold_indices(
    groups: Sequence[str],
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[list[int], list[int]]]:
    """Deterministic group-aware K-fold split guaranteeing zero document overlap."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2.")
    grouped: dict[str, list[int]] = defaultdict(list)
    for idx, grp in enumerate(groups):
        grouped[str(grp)].append(idx)

    unique_groups = sorted(grouped.keys())
    if len(unique_groups) < n_splits:
        raise ValueError(f"Cannot create {n_splits} folds from only {len(unique_groups)} unique groups.")

    rng = np.random.default_rng(seed)
    shuffled = list(unique_groups)
    rng.shuffle(shuffled)

    # Greedy load balancing so fold sizes remain closely matched
    fold_groups: list[list[str]] = [[] for _ in range(n_splits)]
    fold_counts = [0] * n_splits
    for grp in sorted(shuffled, key=lambda g: len(grouped[g]), reverse=True):
        target = int(np.argmin(fold_counts))
        fold_groups[target].append(grp)
        fold_counts[target] += len(grouped[grp])

    splits: list[tuple[list[int], list[int]]] = []
    for k in range(n_splits):
        test_grp_set = set(fold_groups[k])
        train_idx = [i for i, g in enumerate(groups) if str(g) not in test_grp_set]
        test_idx = [i for i, g in enumerate(groups) if str(g) in test_grp_set]
        assert_no_group_leakage([str(groups[i]) for i in train_idx], [str(groups[i]) for i in test_idx])
        splits.append((train_idx, test_idx))
    return splits


def temporal_split_indices(
    years: Sequence[int],
    cutoff_year: int,
) -> tuple[list[int], list[int]]:
    """Forward-time split: train strictly on year <= cutoff_year, test strictly on year > cutoff_year."""
    train_idx = [i for i, y in enumerate(years) if y <= cutoff_year]
    test_idx = [i for i, y in enumerate(years) if y > cutoff_year]
    if not train_idx or not test_idx:
        raise ValueError(f"Temporal split at cutoff {cutoff_year} produced an empty partition.")
    if max(years[i] for i in train_idx) >= min(years[i] for i in test_idx):
        raise ValueError("Temporal leakage detected between train and test partitions.")
    return train_idx, test_idx


def spearman_bootstrap_ci(
    x: Sequence[float],
    y: Sequence[float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute Spearman rank correlation with deterministic percentile bootstrap confidence interval."""
    arr_x = np.asarray(x, dtype=float)
    arr_y = np.asarray(y, dtype=float)
    if arr_x.shape != arr_y.shape or arr_x.ndim != 1 or len(arr_x) < 4:
        raise ValueError("Inputs must be 1D sequences of equal length >= 4.")

    point = float(spearmanr(arr_x, arr_y).statistic)
    rng = np.random.default_rng(seed)
    n = len(arr_x)
    boot_vals = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sample_idx = rng.integers(0, n, size=n)
        stat = spearmanr(arr_x[sample_idx], arr_y[sample_idx]).statistic
        boot_vals[b] = float(stat) if np.isfinite(stat) else np.nan

    valid = boot_vals[np.isfinite(boot_vals)]
    lo = float(np.quantile(valid, alpha / 2.0))
    hi = float(np.quantile(valid, 1.0 - alpha / 2.0))
    return {
        "n": int(n),
        "spearman_rho": round(point, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "boot_std": round(float(np.std(valid, ddof=1)), 4),
    }


def citation_window_sensitivity(
    baseline_scores: Sequence[float],
    windowed_scores: dict[str, Sequence[float]],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Measure rank stability of an indicator across multiple evaluation windows."""
    summary: dict[str, dict[str, float]] = {}
    for idx, (label, values) in enumerate(windowed_scores.items()):
        summary[label] = spearman_bootstrap_ci(
            baseline_scores,
            values,
            n_boot=n_boot,
            seed=seed + idx,
        )
    return summary


def generate_synthetic_benchmark(seed: int = 42) -> dict[str, Any]:
    """Generate a 100% synthetic multi-discipline evaluation dataset for reproducible demos."""
    rng = np.random.default_rng(seed)
    disciplines = {
        "Synthetic_Field_A": (320, 0.22),
        "Synthetic_Field_B": (480, 0.28),
        "Synthetic_Field_C": (180, 0.36),
    }
    report: dict[str, Any] = {"disciplines": {}, "split_checks": {}}

    for idx, (name, (n_items, noise_scale)) in enumerate(disciplines.items()):
        latent_impact = rng.lognormal(mean=1.8, sigma=0.7, size=n_items)
        windowed = {
            "2yr_window": latent_impact * rng.lognormal(0.0, noise_scale * 1.15, size=n_items),
            "3yr_window": latent_impact * rng.lognormal(0.0, noise_scale * 0.85, size=n_items),
            "5yr_window": latent_impact * rng.lognormal(0.0, noise_scale * 0.55, size=n_items),
        }
        report["disciplines"][name] = citation_window_sensitivity(
            latent_impact,
            windowed,
            n_boot=1000,
            seed=seed + idx * 10,
        )

    # Demonstrate leak-checked paper-grouped K-fold & forward-time split on synthetic multi-record papers
    paper_ids = [f"PAPER_{i // 3:03d}" for i in range(150)]
    pub_years = [2018 + (i // 20) for i in range(150)]
    folds = group_kfold_indices(paper_ids, n_splits=5, seed=seed)
    t_train, t_test = temporal_split_indices(pub_years, cutoff_year=2022)
    report["split_checks"] = {
        "total_records": len(paper_ids),
        "unique_papers": len(set(paper_ids)),
        "group_kfold_sizes": [(len(tr), len(te)) for tr, te in folds],
        "group_overlap_verified_zero": True,
        "temporal_cutoff": 2022,
        "temporal_train_n": len(t_train),
        "temporal_test_n": len(t_test),
    }
    return report


def plot_robustness_summary(report: dict[str, Any], out_png: Path) -> None:
    """Export a clean multi-panel bootstrap rank-stability figure."""
    disciplines = list(report["disciplines"].keys())
    windows = ["2yr_window", "3yr_window", "5yr_window"]
    colors = ["#1B365D", "#2E6F9E", "#5CA4A9"]

    fig, ax = plt.subplots(figsize=(7.6, 4.2), dpi=160)
    x = np.arange(len(disciplines))
    width = 0.24

    for w_idx, win in enumerate(windows):
        rhos = [report["disciplines"][d][win]["spearman_rho"] for d in disciplines]
        err_lo = [
            report["disciplines"][d][win]["spearman_rho"] - report["disciplines"][d][win]["ci_low"]
            for d in disciplines
        ]
        err_hi = [
            report["disciplines"][d][win]["ci_high"] - report["disciplines"][d][win]["spearman_rho"]
            for d in disciplines
        ]
        offset = (w_idx - 1) * width
        ax.bar(
            x + offset,
            rhos,
            width=width,
            color=colors[w_idx],
            label=win.replace("_", " "),
            yerr=[err_lo, err_hi],
            capsize=3,
            edgecolor="white",
            linewidth=0.6,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("_", " ") for d in disciplines], fontsize=9.5)
    ax.set_ylim(0.70, 1.04)
    ax.set_ylabel("Spearman Rank Correlation (95% Bootstrap CI)", fontsize=9.5)
    ax.set_title("Synthetic Indicator Rank Stability Across Evaluation Windows", fontsize=11, pad=22)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=9)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
