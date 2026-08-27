"""Deep-dive analysis over the three grouping axes.

The single-axis tables are the cheap part. The findings live in:

* ``axis_crosstabs``      - does a missing tier equal a semantic family, or do
                            families spread across tiers? (i.e. is missingness
                            driven by the source or by the sub-source?)
* ``analyse_group``       - inside one group: structure, redundancy, signal.
* ``recommend_strategy``  - the per-group handling decision that follows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

from . import iv as ivmod
from . import redundancy as red
from .profiling import flag_quality_issues, profile_features
from .taxonomy import (
    BINARY,
    COUNT,
    SCORE,
    TECHNICAL,
    TEMPORAL_COUNT,
    label_features,
    tier_info,
)

AXES = {"missing_tier": "Missing tier", "shape": "Shape", "semantic": "Semantic family"}


# --------------------------------------------------------------------------
# Cross-axis structure
# --------------------------------------------------------------------------


def axis_crosstabs(labels: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The three pairwise cross-tabs between the axes."""
    return {
        "tier_x_semantic": pd.crosstab(labels["missing_tier"], labels["semantic"], dropna=False),
        "tier_x_shape": pd.crosstab(labels["missing_tier"], labels["shape"], dropna=False),
        "semantic_x_shape": pd.crosstab(labels["semantic"], labels["shape"], dropna=False),
    }


def axis_alignment(labels: pd.DataFrame, axis_a: str, axis_b: str) -> pd.DataFrame:
    """How cleanly does each level of ``axis_a`` map onto a single ``axis_b``?

    ``purity`` = share of the level's features sitting in its dominant
    ``axis_b`` value. Purity near 100% means the two axes are redundant with
    each other; low purity means the pair genuinely carries extra information.
    """
    rows = []
    for level, grp in labels.groupby(axis_a, observed=True):
        if grp.empty:
            continue
        counts = grp[axis_b].value_counts()
        rows.append({
            axis_a: str(level),
            "n_features": len(grp),
            f"dominant_{axis_b}": str(counts.index[0]),
            "purity_pct": 100.0 * counts.iloc[0] / len(grp),
            f"n_distinct_{axis_b}": int((counts > 0).sum()),
            f"{axis_b}_mix": ", ".join(f"{k}:{v}" for k, v in counts[counts > 0].items()),
        })
    return pd.DataFrame(rows)


def spread_report(labels: pd.DataFrame) -> pd.DataFrame:
    """Per semantic family: how far does it spread across the missing tiers?

    A family confined to one tier arrives as one table. A family spread over
    five tiers is really five sub-sources sharing a name prefix, and must not
    be imputed or flagged as a single block.
    """
    rows = []
    for fam, grp in labels.groupby("semantic", observed=True):
        if grp.empty:
            continue
        tiers = grp["missing_tier"].value_counts()
        tiers = tiers[tiers > 0]
        rows.append({
            "semantic": str(fam),
            "n_features": len(grp),
            "n_tiers_spanned": int(len(tiers)),
            "missing_pct_min": float(grp["missing_pct"].min()),
            "missing_pct_max": float(grp["missing_pct"].max()),
            "missing_pct_range": float(grp["missing_pct"].max() - grp["missing_pct"].min()),
            "tiers": ", ".join(str(t) for t in grp["missing_tier"].cat.categories if t in tiers.index),
            "single_source": bool(len(tiers) == 1),
        })
    return pd.DataFrame(rows).sort_values("n_tiers_spanned", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# One group, in depth
# --------------------------------------------------------------------------


@dataclass
class GroupResult:
    axis: str
    group: str
    features: list[str]
    summary: dict
    profiles: pd.DataFrame
    missing_blocks: list[list[str]]
    association: pd.DataFrame
    clusters: list[list[str]]
    representatives: list[str]
    iv: Optional[pd.DataFrame] = None
    recommendation: dict = field(default_factory=dict)


def analyse_group(
    df: pd.DataFrame,
    labels: pd.DataFrame,
    axis: str,
    group: str,
    target: Optional[pd.Series] = None,
    assoc_threshold: float = 0.9,
    comissing_threshold: float = 0.98,
    max_pairs_features: int = 60,
) -> GroupResult:
    sub = labels[labels[axis].astype(str) == group]
    features = list(sub["feature"])
    profiles = profile_features(df, sub)

    blocks = red.missingness_blocks(df, features, comissing_threshold)

    # Pairwise association is O(k^2); on very wide groups we rank by coverage
    # and only pair up the part of the group anyone would actually model.
    if len(features) > max_pairs_features:
        ranked = profiles.sort_values("n_obs", ascending=False)["feature"]
        pair_feats = list(ranked.head(max_pairs_features))
    else:
        pair_feats = features
    assoc = red.pairwise_association(df, pair_feats)

    iv_df = None
    strength = None
    if target is not None:
        iv_df = ivmod.iv_frame(df, target, features)
        strength = iv_df.set_index("feature")["iv_total"]

    clusters = red.redundancy_clusters(assoc, pair_feats, assoc_threshold)
    reps = [red.pick_representative(c, profiles, strength) for c in clusters]
    reps += [f for f in features if f not in pair_feats]

    summary = {
        "axis": axis,
        "group": group,
        "n_features": len(features),
        "missing_pct_min": float(sub["missing_pct"].min()) if len(sub) else np.nan,
        "missing_pct_max": float(sub["missing_pct"].max()) if len(sub) else np.nan,
        "n_missing_blocks": len(blocks),
        "largest_missing_block": max((len(b) for b in blocks), default=0),
        "n_redundancy_clusters": len(clusters),
        "n_representatives": len(set(reps)),
        "compression_pct": 100.0 * (1 - len(set(reps)) / len(features)) if features else 0.0,
        "shape_mix": ", ".join(f"{k}:{v}" for k, v in sub["shape"].value_counts().items() if v),
        "semantic_mix": ", ".join(f"{k}:{v}" for k, v in sub["semantic"].value_counts().items() if v),
        "tier_mix": ", ".join(f"{k}:{v}" for k, v in sub["missing_tier"].value_counts().items() if v),
    }
    if iv_df is not None and not iv_df.empty:
        summary["iv_max"] = float(iv_df["iv_total"].max())
        summary["iv_median"] = float(iv_df["iv_total"].median())
        summary["iv_value_max"] = float(iv_df["iv_value"].max()) if iv_df["iv_value"].notna().any() else np.nan
        summary["median_presence_share_of_iv"] = float(iv_df["presence_share_of_iv"].median())
        summary["top_feature"] = str(iv_df.iloc[0]["feature"])

    res = GroupResult(axis=axis, group=group, features=features, summary=summary,
                      profiles=profiles, missing_blocks=blocks, association=assoc,
                      clusters=clusters, representatives=sorted(set(reps)), iv=iv_df)
    res.recommendation = recommend_strategy(res, labels)
    return res


# --------------------------------------------------------------------------
# Handling strategy
# --------------------------------------------------------------------------

_SHAPE_ENCODING = {
    BINARY: "Giữ nguyên 0/1, không impute - null ở đây nghĩa là 'chưa được đánh giá', "
            "tức một trạng thái thứ ba chứ không phải giá trị thiếu.",
    COUNT: "Cắt ngọn ở p99 và thêm cờ is_zero; count bị dồn về 0 rất mạnh nên trung bình thô gây hiểu nhầm.",
    TEMPORAL_COUNT: "Cắt ngọn ở p99 và giữ cửa sổ trong tên; so sánh giữa các cửa sổ bằng TỶ LỆ, "
                    "không bằng mức tuyệt đối.",
    SCORE: "Bin về WoE - thang điểm thô không so sánh được giữa các nguồn khác nhau.",
    TECHNICAL: "Loại khỏi mô hình; chỉ giữ để join và truy vết nguồn.",
}


def recommend_strategy(res: GroupResult, labels: pd.DataFrame) -> dict:
    """Turn the group's numbers into a concrete handling decision."""
    s = res.summary
    actions: list[str] = []

    # The structural-missingness finding applies to any grouping, not just the
    # tier axis: a family confined to one tier can still hide several distinct
    # null patterns, and a shape group almost always spans many sources.
    if s["n_features"] > 1 and res.axis in ("missing_tier", "semantic"):
        noun = "tier" if res.axis == "missing_tier" else "họ"
        if s["n_missing_blocks"] == 1:
            actions.append(
                f"Missing mang tính cấu trúc: cả {s['n_features']} feature cùng null trên đúng một tập dòng. "
                f"Thay {s['n_features']} chỉ báo null ngầm bằng MỘT cờ presence duy nhất cho {noun} này."
            )
        else:
            actions.append(
                f"{noun.capitalize()} này tách thành {s['n_missing_blocks']} pattern null khác nhau - KHÔNG phải "
                f"một nguồn upstream duy nhất. Cần một cờ presence cho mỗi block "
                f"(block lớn nhất có {s['largest_missing_block']} feature)."
            )

    if res.axis == "missing_tier":
        info = tier_info(res.group)
        usability = info.usability if info else "unknown"
        if usability == "core":
            actions.append("Độ phủ cho phép dùng trực tiếp dạng số; impute kèm cờ missing.")
        elif usability == "conditional":
            actions.append("Độ phủ thiểu số: để MISSING thành một bin WoE riêng thay vì impute về một con số.")
        elif usability in ("sparse", "rare_event"):
            actions.append("Quá thưa để mô hình hóa giá trị: nhị phân hóa thành cờ presence/hit và roll-up theo họ.")
        elif usability == "drop_candidate":
            actions.append("Loại khỏi ma trận mô hình; chỉ giữ nếu là cột phục vụ audit/lineage.")

    elif res.axis == "shape":
        actions.append(_SHAPE_ENCODING.get(res.group, "no shape-specific rule."))
        if res.group == TECHNICAL:
            actions.append("Tuyệt đối không đưa vào mô hình cây - chúng rò rỉ danh tính batch/lần chạy, "
                           "không phải hành vi của khách hàng.")

    elif res.axis == "semantic":
        sub = labels[labels["semantic"].astype(str) == res.group]
        n_tiers = int((sub["missing_tier"].value_counts() > 0).sum())
        if n_tiers > 1:
            actions.append(
                f"Họ này trải trên {n_tiers} tier missing ({s['missing_pct_min']:.0f}%-{s['missing_pct_max']:.0f}%): "
                "phải coi là nhiều sub-source chứ không phải một khối. Không impute cả họ như một đơn vị."
            )
        # A roll-up is a way to make a SPARSE family usable; on a dense family it
        # would only duplicate members that are already modellable on their own.
        if pd.notna(s["missing_pct_min"]) and s["missing_pct_min"] >= 50 and s["n_features"] > 1:
            actions.append("Dựng biến roll-up ở mức họ (cờ any-hit + tổng count) làm biến đại diện DÀY "
                           "thay cho các thành viên thưa.")

    if s.get("n_redundancy_clusters") and s["n_features"] > s["n_representatives"]:
        actions.append(
            f"Trùng lặp: {s['n_features']} feature gom còn {s['n_representatives']} đại diện "
            f"(giảm {s['compression_pct']:.0f}%) ở ngưỡng liên hệ đang dùng."
        )
    med_share = s.get("median_presence_share_of_iv")
    if med_share is not None and pd.notna(med_share) and med_share > 70:
        actions.append(
            f"{med_share:.0f}% IV của feature trung vị đến từ riêng việc có mặt - giá trị gần như không thêm gì "
            "so với cờ presence. Ưu tiên giữ cờ và bỏ giá trị thô."
        )
    return {"group": res.group, "axis": res.axis, "actions": actions}


# --------------------------------------------------------------------------
# Whole-block driver
# --------------------------------------------------------------------------


def run_full_analysis(
    df: pd.DataFrame,
    features: Optional[list[str]] = None,
    target_col: Optional[str] = None,
    assoc_threshold: float = 0.9,
    comissing_threshold: float = 0.98,
) -> dict:
    feats = list(features) if features is not None else [c for c in df.columns if c != target_col]
    target = df[target_col] if target_col else None

    labels = label_features(df, feats)
    profiles = profile_features(df, labels)
    crosstabs = axis_crosstabs(labels)

    iv_all = ivmod.iv_frame(df, target, feats) if target is not None else None

    groups: dict[str, list[GroupResult]] = {}
    for axis in AXES:
        levels = [str(x) for x in labels[axis].value_counts().index if (labels[axis].astype(str) == str(x)).any()]
        groups[axis] = [
            analyse_group(df, labels, axis, lvl, target,
                          assoc_threshold=assoc_threshold,
                          comissing_threshold=comissing_threshold)
            for lvl in levels
        ]

    return {
        "labels": labels,
        "profiles": profiles,
        "crosstabs": crosstabs,
        "alignment": {
            "tier_by_semantic": axis_alignment(labels, "missing_tier", "semantic"),
            "semantic_by_tier": axis_alignment(labels, "semantic", "missing_tier"),
            "shape_by_semantic": axis_alignment(labels, "shape", "semantic"),
        },
        "spread": spread_report(labels),
        "missingness": red.missingness_summary(df, labels, comissing_threshold),
        "quality": flag_quality_issues(profiles),
        "iv": iv_all,
        "groups": groups,
        "n_rows": len(df),
        "target_col": target_col,
    }
