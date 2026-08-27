"""Within-group redundancy and missingness-structure analysis.

Two questions this answers for every group:

1. Is the group's missingness *structural*? If every feature in a missing tier
   goes null on exactly the same rows, the tier is one upstream join, not
   eleven independent gaps - and one presence flag replaces all of them.
2. Which features inside a group are saying the same thing? Same-family
   features are usually built from the same base counter, so keeping all of
   them just inflates the design matrix.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Missingness structure
# --------------------------------------------------------------------------


def comissing_jaccard(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Pairwise Jaccard similarity between null masks."""
    masks = {f: df[f].isna().to_numpy() for f in features}
    out = pd.DataFrame(np.eye(len(features)), index=features, columns=features)
    for a, b in itertools.combinations(features, 2):
        ma, mb = masks[a], masks[b]
        union = np.count_nonzero(ma | mb)
        jac = np.count_nonzero(ma & mb) / union if union else 1.0
        out.loc[a, b] = out.loc[b, a] = jac
    return out


def missingness_blocks(df: pd.DataFrame, features: list[str], threshold: float = 0.98) -> list[list[str]]:
    """Group features whose null masks are (near) identical.

    Each returned block is one upstream source: a single presence flag plus the
    block's values is a complete re-encoding of the block's missingness.
    """
    if not features:
        return []
    signatures: dict[bytes, list[str]] = {}
    if threshold >= 1.0:
        for f in features:
            signatures.setdefault(df[f].isna().to_numpy().tobytes(), []).append(f)
        return list(signatures.values())

    jac = comissing_jaccard(df, features)
    unassigned = list(features)
    blocks: list[list[str]] = []
    while unassigned:
        seed = unassigned.pop(0)
        block = [seed]
        for other in list(unassigned):
            if jac.loc[seed, other] >= threshold:
                block.append(other)
                unassigned.remove(other)
        blocks.append(block)
    return blocks


def missingness_summary(df: pd.DataFrame, labels: pd.DataFrame, threshold: float = 0.98) -> pd.DataFrame:
    """One row per missing tier: is the tier a single source or many?"""
    rows = []
    for tier, grp in labels.groupby("missing_tier", observed=True):
        feats = list(grp["feature"])
        if not feats:
            continue
        blocks = missingness_blocks(df, feats, threshold)
        biggest = max(blocks, key=len)
        rows.append({
            "missing_tier": str(tier),
            "n_features": len(feats),
            "n_missing_blocks": len(blocks),
            "largest_block_size": len(biggest),
            "largest_block_share": 100.0 * len(biggest) / len(feats),
            "structural": len(blocks) == 1,
            "families_in_tier": ", ".join(sorted(set(grp["semantic"].astype(str)))),
            "block_representative": biggest[0],
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Value redundancy
# --------------------------------------------------------------------------


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Bias-corrected Cramer's V for two low-cardinality discrete columns."""
    table = pd.crosstab(a, b)
    if table.size == 0 or table.shape[0] < 2 or table.shape[1] < 2:
        return np.nan
    observed = table.to_numpy(dtype=float)
    n = observed.sum()
    if n == 0:
        return np.nan
    expected = np.outer(observed.sum(1), observed.sum(0)) / n
    with np.errstate(divide="ignore", invalid="ignore"):
        chi2 = np.nansum(np.where(expected > 0, (observed - expected) ** 2 / expected, 0.0))
    phi2 = chi2 / n
    r, k = observed.shape
    phi2corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    return float(np.sqrt(phi2corr / denom)) if denom > 0 else np.nan


def pairwise_association(
    df: pd.DataFrame,
    features: list[str],
    min_overlap: int = 200,
) -> pd.DataFrame:
    """Long-format association table for every pair inside a group.

    Metric is chosen by DATA TYPE, not by cardinality: every count, score and
    flag in this block is ordered, so Spearman applies to all of them and the
    numbers stay comparable inside one group. Cramer's V is reserved for pairs
    where at least one side is genuinely nominal (string identifiers). Mixing
    the two by cardinality would make a single clustering threshold meaningless,
    because the two scales are not calibrated against each other.

    Only rows where BOTH features are observed contribute - otherwise a shared
    missing pattern would masquerade as correlation.
    """
    rows = []
    for a, b in itertools.combinations(features, 2):
        both = df[[a, b]].dropna()
        if len(both) < min_overlap:
            rows.append({"feature_a": a, "feature_b": b, "method": "insufficient_overlap",
                         "assoc": np.nan, "n_overlap": len(both)})
            continue
        sa, sb = both[a], both[b]
        if sa.nunique() < 2 or sb.nunique() < 2:
            rows.append({"feature_a": a, "feature_b": b, "method": "constant_on_overlap",
                         "assoc": np.nan, "n_overlap": len(both)})
            continue
        if pd.api.types.is_numeric_dtype(sa) and pd.api.types.is_numeric_dtype(sb):
            corr = sa.corr(sb, method="spearman")
            assoc = abs(float(corr)) if pd.notna(corr) else np.nan
            method = "spearman_abs"
        else:
            assoc, method = cramers_v(sa, sb), "cramers_v"
        rows.append({"feature_a": a, "feature_b": b, "method": method,
                     "assoc": assoc, "n_overlap": len(both)})
    return pd.DataFrame(rows, columns=["feature_a", "feature_b", "method", "assoc", "n_overlap"])


def redundancy_clusters(assoc: pd.DataFrame, features: list[str], threshold: float = 0.9) -> list[list[str]]:
    """Connected components of the "association >= threshold" graph."""
    parent = {f: f for f in features}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in assoc.itertuples(index=False):
        if pd.notna(r.assoc) and r.assoc >= threshold:
            ra, rb = find(r.feature_a), find(r.feature_b)
            if ra != rb:
                parent[ra] = rb

    groups: dict[str, list[str]] = {}
    for f in features:
        groups.setdefault(find(f), []).append(f)
    return [g for g in groups.values()]


def pick_representative(cluster: list[str], profiles: pd.DataFrame, strength: pd.Series | None = None) -> str:
    """Pick the feature to keep from a redundant cluster.

    Preference order: highest predictive strength (when a target was supplied),
    then best coverage, then fewest characters - short names are usually the
    base counter and the long ones are derived from it.
    """
    sub = profiles[profiles["feature"].isin(cluster)].copy()
    if sub.empty:
        return cluster[0]
    sub["_strength"] = sub["feature"].map(strength) if strength is not None else 0.0
    sub["_strength"] = sub["_strength"].fillna(0.0)
    sub["_len"] = sub["feature"].str.len()
    sub = sub.sort_values(["_strength", "n_obs", "_len"], ascending=[False, False, True])
    return str(sub.iloc[0]["feature"])
