"""Per-feature discrete profiling, specialised by shape.

A single "describe everything the same way" table is useless for this block:
a Binary flag, a zero-inflated Count and a bounded Score each need different
numbers before anyone can decide what to do with them. ``profile_features``
therefore emits a shared skeleton plus shape-specific columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .taxonomy import BINARY, COUNT, OTHER, SCORE, TECHNICAL, TEMPORAL_COUNT


def _safe_num(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").dropna()


def profile_feature(series: pd.Series, shape: str) -> dict:
    n = len(series)
    values = series.dropna()
    n_obs = len(values)
    out = {
        "n_rows": n,
        "n_obs": n_obs,
        "missing_pct": 100.0 * (n - n_obs) / n if n else np.nan,
        "n_unique": int(values.nunique()) if n_obs else 0,
        "constant_on_obs": bool(n_obs > 0 and values.nunique() == 1),
        "top_value": None,
        "top_share_obs": np.nan,
        "zero_share_obs": np.nan,
        "p50": np.nan,
        "p90": np.nan,
        "p99": np.nan,
        "max": np.nan,
        "positive_rate_all": np.nan,
        "distinct_ratio_obs": np.nan,
    }
    if n_obs == 0:
        return out

    counts = values.value_counts()
    out["top_value"] = counts.index[0]
    out["top_share_obs"] = 100.0 * counts.iloc[0] / n_obs
    out["distinct_ratio_obs"] = counts.size / n_obs

    num = _safe_num(values)
    if not num.empty:
        out["zero_share_obs"] = 100.0 * float((num == 0).mean())
        out["p50"] = float(num.quantile(0.50))
        out["p90"] = float(num.quantile(0.90))
        out["p99"] = float(num.quantile(0.99))
        out["max"] = float(num.max())
        # Share of the WHOLE population that carries a non-zero value. This is
        # the number that matters for sparse tiers: a feature at 95% missing
        # whose observed rows are mostly zero carries almost no signal at all.
        out["positive_rate_all"] = 100.0 * float((num > 0).sum()) / n if n else np.nan

    if shape == BINARY:
        out["minority_rate_all"] = 100.0 * float(min(counts.iloc[0], n_obs - counts.iloc[0])) / n
    if shape in (COUNT, TEMPORAL_COUNT) and not num.empty:
        nz = num[num > 0]
        out["mean_given_positive"] = float(nz.mean()) if len(nz) else np.nan
        out["tail_ratio_p99_p50"] = (
            float(out["p99"] / out["p50"]) if out["p50"] not in (0, np.nan) else np.nan
        )
    if shape == SCORE and not num.empty:
        out["score_min"] = float(num.min())
        out["score_max"] = float(num.max())
        out["score_iqr"] = float(num.quantile(0.75) - num.quantile(0.25))
    if shape == TECHNICAL:
        out["cardinality_ratio"] = out["distinct_ratio_obs"]
    return out


def profile_features(df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Profile every labelled feature. ``labels`` comes from ``label_features``."""
    rows = []
    for rec in labels.itertuples(index=False):
        prof = profile_feature(df[rec.feature], str(rec.shape))
        prof.update(
            feature=rec.feature,
            missing_tier=str(rec.missing_tier),
            shape=str(rec.shape),
            semantic=str(rec.semantic),
            usability=rec.usability,
        )
        rows.append(prof)
    front = ["feature", "missing_tier", "shape", "semantic", "usability"]
    out = pd.DataFrame(rows)
    return out[front + [c for c in out.columns if c not in front]]


def flag_quality_issues(profiles: pd.DataFrame) -> pd.DataFrame:
    """Row-per-feature quality verdict, driven by the shape-aware profile."""
    issues = []
    for r in profiles.itertuples(index=False):
        reasons = []
        if r.n_obs == 0:
            reasons.append("fully empty")
        elif r.constant_on_obs:
            reasons.append("constant where observed")
        if r.shape == TECHNICAL and getattr(r, "cardinality_ratio", np.nan) > 0.5:
            reasons.append("identifier-like cardinality (no predictive content)")
        if r.missing_tier == "M99":
            reasons.append("M99 tier: <1% coverage")
        pos = getattr(r, "positive_rate_all", np.nan)
        if pd.notna(pos) and pos < 0.1 and r.shape != TECHNICAL:
            reasons.append(f"non-zero on only {pos:.3f}% of the population")
        if pd.notna(r.top_share_obs) and r.top_share_obs > 99.5 and not r.constant_on_obs:
            reasons.append(f"near-constant ({r.top_share_obs:.2f}% one value)")
        if reasons:
            issues.append({"feature": r.feature, "missing_tier": r.missing_tier,
                           "shape": r.shape, "semantic": r.semantic,
                           "verdict": "drop_candidate" if r.n_obs == 0 or r.constant_on_obs else "review",
                           "reasons": "; ".join(reasons)})
    return pd.DataFrame(issues, columns=["feature", "missing_tier", "shape", "semantic", "verdict", "reasons"])
