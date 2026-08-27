"""EDA cake - three-axis group analysis for the discrete feature block."""

from .group_analysis import analyse_group, axis_crosstabs, run_full_analysis, spread_report
from .iv import feature_iv, iv_frame, woe_table
from .profiling import flag_quality_issues, profile_features
from .redundancy import comissing_jaccard, missingness_blocks, pairwise_association
from .taxonomy import assign_missing_tier, assign_semantic, label_features, resolve_shape

__all__ = [
    "analyse_group", "axis_crosstabs", "run_full_analysis", "spread_report",
    "feature_iv", "iv_frame", "woe_table",
    "flag_quality_issues", "profile_features",
    "comissing_jaccard", "missingness_blocks", "pairwise_association",
    "assign_missing_tier", "assign_semantic", "label_features", "resolve_shape",
]
