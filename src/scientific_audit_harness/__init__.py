"""Offline dual-reviewer attestation gate and leakage-free robustness evaluation toolkit."""

from scientific_audit_harness.attestation_gate import (
    compute_cohens_kappa,
    evaluate_workspace,
    init_attestation_workspace,
)
from scientific_audit_harness.robustness_eval import (
    assert_no_group_leakage,
    citation_window_sensitivity,
    group_kfold_indices,
    spearman_bootstrap_ci,
    temporal_split_indices,
)

__all__ = [
    "assert_no_group_leakage",
    "citation_window_sensitivity",
    "compute_cohens_kappa",
    "evaluate_workspace",
    "group_kfold_indices",
    "init_attestation_workspace",
    "spearman_bootstrap_ci",
    "temporal_split_indices",
]
