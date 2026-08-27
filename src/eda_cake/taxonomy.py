"""Three-axis taxonomy for the discrete feature block.

Axis 1 - MISSING TIER : features are bucketed to the missing-rate anchors that
                        were observed in the raw profiling pass (M0 ... M99).
Axis 2 - SHAPE        : Binary / Count / Temporal count / Score / Technical-ID.
Axis 3 - SEMANTIC     : the source family a feature belongs to (Karma, KQ, ...).

The three axes are deliberately independent: a feature carries one label on
each axis, and the interesting findings live in the *cross-tabs* (see
``group_analysis``), not in any single axis on its own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Axis 1 - missing tiers
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class MissingTier:
    name: str
    anchor: float  # missing rate in %, as observed in the profiling pass
    exemplar: str  # the feature that defines the tier
    usability: str  # what we are allowed to do with the tier
    note: str


#: Anchors taken verbatim from the profiling pass. ``anchor`` is the observed
#: missing rate; tier boundaries are derived as midpoints between neighbours so
#: that the banding stays reproducible when the population shifts slightly.
MISSING_TIERS: tuple[MissingTier, ...] = (
    MissingTier("M0", 0.0, "enq_30d", "core",
                "Luôn có mặt. Dùng trực tiếp làm biến số học, không cần xử lý gì thêm."),
    MissingTier("M12", 12.0, "k_ev_30d", "core",
                "Phủ gần như toàn bộ. Impute kèm một cờ missing là đủ."),
    MissingTier("M33", 33.0, "kq_n_30d", "core",
                "Độ phủ vẫn đủ để thống kê theo từng bin."),
    MissingTier("M43", 43.0, "af_scoring_num_org", "conditional",
                "Khoảng một nửa hồ sơ. Missing gần như chắc chắn mang tính cấu trúc."),
    MissingTier("M52", 52.0, "af_antifraud_num_org", "conditional",
                "Độ phủ thiểu số; để MISSING thành một bin WoE riêng thay vì impute."),
    MissingTier("M56", 56.0, "M2I_idmatched_proc", "conditional",
                "Độ phủ thiểu số; cần kiểm tra xem cả tier có phải một khóa join duy nhất không."),
    MissingTier("M77", 77.0, "ua_chrome_major", "sparse",
                "Chỉ khoảng một phần tư số dòng. Giá trị nằm chủ yếu ở cờ presence."),
    MissingTier("M88", 88.0, "ANTIFRAUD_ins_numOrg", "sparse",
                "Tier sự kiện hiếm. Nhị phân hóa thay vì mô hình hóa giá trị thô."),
    MissingTier("M90+", 90.0, "af_credit_num_org", "rare_event",
                "Dưới 1/10 số dòng. Chỉ giữ dạng cờ, trừ khi lift rất cao."),
    MissingTier("M95+", 95.0, "bl_pdl_maxdpd", "rare_event",
                "Ngữ nghĩa danh sách hit: có mặt mới là tín hiệu, giá trị chỉ là thứ yếu."),
    MissingTier("M99", 99.0, "BLACKLIST_fe_batch_id", "drop_candidate",
                "Coi như rỗng. Chỉ giữ nếu là trường phục vụ audit/lineage."),
)

_TIER_BY_NAME = {t.name: t for t in MISSING_TIERS}


def _tier_edges() -> list[float]:
    """Upper edges for each tier, as midpoints between consecutive anchors."""
    anchors = [t.anchor for t in MISSING_TIERS]
    edges = [(a + b) / 2.0 for a, b in zip(anchors, anchors[1:])]
    edges.append(100.000001)  # last tier is closed on the right
    return edges


_TIER_EDGES = _tier_edges()


def assign_missing_tier(missing_pct: float) -> str:
    """Snap an observed missing rate (in %) to its nearest anchor tier."""
    if missing_pct is None or (isinstance(missing_pct, float) and np.isnan(missing_pct)):
        return "UNKNOWN"
    for tier, edge in zip(MISSING_TIERS, _TIER_EDGES):
        if missing_pct < edge:
            return tier.name
    return MISSING_TIERS[-1].name


def tier_info(name: str) -> Optional[MissingTier]:
    return _TIER_BY_NAME.get(name)


def tier_order() -> list[str]:
    return [t.name for t in MISSING_TIERS]


# --------------------------------------------------------------------------
# Axis 2 - shape
# --------------------------------------------------------------------------

BINARY = "Binary"
COUNT = "Count"
TEMPORAL_COUNT = "Temporal count"
SCORE = "Score"
TECHNICAL = "Technical/ID"
OTHER = "Other"

SHAPE_ORDER = [BINARY, COUNT, TEMPORAL_COUNT, SCORE, TECHNICAL, OTHER]

#: Reference feature per shape, as given in the profiling pass.
SHAPE_EXEMPLARS = {
    BINARY: "flag_rej_hit",
    COUNT: "n_flags",
    TEMPORAL_COUNT: "kq_n_30d",
    SCORE: "ANTIFRAUD_percentile",
    TECHNICAL: "BLACKLIST_fe_batch_id",
}

#: Name-level evidence. Order matters - the first match wins.
_NAME_SHAPE_RULES: tuple[tuple[str, str], ...] = (
    (r"(batch_id|_uuid|_guid|_hash|_token)", TECHNICAL),
    (r"(^|_)id$|(^|_)id_|_ids?$|_key$|_ref$", TECHNICAL),
    (r"_proc$|_procid$|_src$|_source$|_ts$|_dt$", TECHNICAL),
    (r"_major$|_minor$|_version$|_build$|_os$|_browser$", TECHNICAL),
    (r"^flag_|_flag$|(^|_)is_|(^|_)has_|_hit$|_matched$|_ind$|_yn$", BINARY),
    (r"_\d+d$|_\d+m$|_\d+w$|_l\d+d$|_last\d+", TEMPORAL_COUNT),
    (r"(^n_|_n$|_num|num_|_cnt|cnt_|_count|count_|numorg|maxdpd|_qty|_days?$)", COUNT),
    (r"(percentile|scoring|_score|score_|_prob|_ratio|_rate$|_pct|percent)", SCORE),
)

#: Tokens that make a name a *count of things* even when a score-ish word such
#: as "scoring" also appears: ``af_scoring_num_org`` is the number of orgs that
#: hold a scoring record, not a score.
_COUNT_OVERRIDE = re.compile(r"(num_?org|_num_|_num$|^n_|_cnt|_count)")


def shape_from_name(feature: str) -> Optional[str]:
    low = feature.lower()
    for pattern, shape in _NAME_SHAPE_RULES:
        if re.search(pattern, low):
            if shape is SCORE and _COUNT_OVERRIDE.search(low):
                return COUNT
            return shape
    return None


def shape_from_values(series: pd.Series, id_like_ratio: float = 0.5) -> str:
    """Infer shape from the observed value distribution alone."""
    values = series.dropna()
    if values.empty:
        return OTHER

    n_unique = values.nunique()

    if pd.api.types.is_bool_dtype(values):
        return BINARY

    if not pd.api.types.is_numeric_dtype(values):
        # Free-form strings with near-unique values are identifiers.
        if n_unique / len(values) >= id_like_ratio and n_unique > 20:
            return TECHNICAL
        return BINARY if n_unique <= 2 else OTHER

    if n_unique <= 2:
        return BINARY

    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return OTHER

    is_integral = bool(np.all(np.isfinite(numeric)) and np.allclose(numeric, np.round(numeric)))
    lo, hi = float(numeric.min()), float(numeric.max())

    if not is_integral:
        return SCORE
    if lo >= 0 and hi <= 1 and n_unique <= 2:
        return BINARY
    if lo >= 0:
        # Wide-range integers that are near-unique behave like surrogate keys.
        if n_unique / len(numeric) >= id_like_ratio and n_unique > 100:
            return TECHNICAL
        return COUNT
    return SCORE


def resolve_shape(feature: str, series: pd.Series) -> tuple[str, str, bool]:
    """Combine name evidence and value evidence.

    Returns ``(shape, evidence, agrees)``. Value evidence wins for the Binary
    and Technical calls (they are structural), name evidence wins for the
    Count vs Temporal-count split (only the name carries the window).
    """
    by_name = shape_from_name(feature)
    by_values = shape_from_values(series)
    agrees = by_name == by_values

    if by_name is None:
        return by_values, "values", False
    if by_name == by_values:
        return by_name, "name+values", True

    # A "_30d" suffix on something the values call a plain Count is exactly the
    # Temporal-count case, not a conflict: the values can never see the window.
    if by_name == TEMPORAL_COUNT and by_values == COUNT:
        return TEMPORAL_COUNT, "name(window)+values(count)", True
    if by_name == TEMPORAL_COUNT and by_values in (BINARY, SCORE):
        return TEMPORAL_COUNT, "name", False
    # Values see a genuine 2-level column - trust that over an optimistic name.
    if by_values == BINARY:
        return BINARY, "values", False
    if by_values == TECHNICAL:
        return TECHNICAL, "values", False
    return by_name, "name", False


# --------------------------------------------------------------------------
# Axis 3 - semantic family
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class SemanticFamily:
    name: str
    patterns: tuple[str, ...]
    declared: bool = True  # False = discovered by us, not in the original spec
    note: str = ""


#: Ordered longest-prefix-first. ``kqc_`` must be tested before ``kq_`` and
#: ``afup_``/``afc_`` before ``af_``, otherwise the shorter prefix swallows them.
SEMANTIC_FAMILIES: tuple[SemanticFamily, ...] = (
    SemanticFamily("PDL", (r"^k_npdl_", r"^kg_pdl_", r"^bl_pdl_"),
                   note="Payday-loan sub-ledger. Tested before Karma/Blacklist."),
    SemanticFamily("KQC", (r"^kqc_",), note="KQC scoring block."),
    SemanticFamily("KQ", (r"^kq_",), note="KQ enquiry block."),
    SemanticFamily("Karma", (r"^karma_", r"^k_ev_", r"^k_"),
                   note="Karma bureau block; k_ev_* are its event counters."),
    SemanticFamily("Phone identity", (r"^afup_",), note="Anti-fraud user-phone block."),
    SemanticFamily("Anti-fraud", (r"^af_", r"^afc_", r"^antifraud_"),
                   note="Anti-fraud scoring and organisation counters."),
    SemanticFamily("Network", (r"^lnk_", r"^nc_"), note="Link / network-connection block."),
    SemanticFamily("Blacklist", (r"^bl_", r"^blacklist_"), note="Blacklist hit-list block."),
    SemanticFamily("Rejection", (r"^rej_", r"^flag_rej_", r"_rej_"), note="Rejection history."),
    # --- families present in the data but absent from the original spec ---
    SemanticFamily("Enquiry", (r"^enq_",), declared=False,
                   note="NOT in the declared spec: enq_* is its own M0 source."),
    SemanticFamily("Identity match", (r"^m2i_",), declared=False,
                   note="NOT in the declared spec: M2I_* identity-matching block."),
    SemanticFamily("Device/UA", (r"^ua_", r"^device_"), declared=False,
                   note="NOT in the declared spec: user-agent parsing block."),
    SemanticFamily("Cross-family aggregate", (r"^n_flags$", r"^n_", r"^flag_"), declared=False,
                   note="NOT in the declared spec: roll-ups computed over other families."),
)

_UNASSIGNED = "Unassigned"


def assign_semantic(feature: str) -> str:
    low = feature.lower()
    for fam in SEMANTIC_FAMILIES:
        for pattern in fam.patterns:
            if re.search(pattern, low):
                return fam.name
    return _UNASSIGNED


def semantic_order() -> list[str]:
    return [f.name for f in SEMANTIC_FAMILIES] + [_UNASSIGNED]


def declared_families() -> set[str]:
    return {f.name for f in SEMANTIC_FAMILIES if f.declared}


# --------------------------------------------------------------------------
# Combined labelling
# --------------------------------------------------------------------------


@dataclass
class FeatureLabel:
    feature: str
    missing_pct: float
    missing_tier: str
    shape: str
    shape_evidence: str
    shape_agrees: bool
    semantic: str
    n_unique: int
    coverage_n: int
    extras: dict = field(default_factory=dict)


def label_features(df: pd.DataFrame, features: Optional[list[str]] = None) -> pd.DataFrame:
    """Label every feature on all three axes. One row per feature."""
    cols = list(features) if features is not None else list(df.columns)
    rows: list[FeatureLabel] = []
    n = len(df)

    for col in cols:
        series = df[col]
        n_missing = int(series.isna().sum())
        missing_pct = 100.0 * n_missing / n if n else float("nan")
        shape, evidence, agrees = resolve_shape(col, series)
        rows.append(
            FeatureLabel(
                feature=col,
                missing_pct=missing_pct,
                missing_tier=assign_missing_tier(missing_pct),
                shape=shape,
                shape_evidence=evidence,
                shape_agrees=agrees,
                semantic=assign_semantic(col),
                n_unique=int(series.nunique(dropna=True)),
                coverage_n=n - n_missing,
            )
        )

    out = pd.DataFrame([r.__dict__ for r in rows]).drop(columns=["extras"])
    out["missing_tier"] = pd.Categorical(out["missing_tier"], categories=tier_order() + ["UNKNOWN"], ordered=True)
    out["shape"] = pd.Categorical(out["shape"], categories=SHAPE_ORDER, ordered=True)
    out["semantic"] = pd.Categorical(out["semantic"], categories=semantic_order(), ordered=True)
    out["usability"] = out["missing_tier"].map(
        lambda t: tier_info(str(t)).usability if tier_info(str(t)) else "unknown"
    )
    return out.sort_values(["missing_tier", "semantic", "feature"]).reset_index(drop=True)
