"""WoE / IV with missingness treated as a first-class bin.

For a block where tiers run to 99% missing, the usual "drop the nulls and bin
the rest" recipe throws away the only signal most of these features have. Here
the MISSING rows always form their own bin, so the output separates:

    iv_total    - everything the feature contributes
    iv_presence - the part that comes purely from being present vs absent
    iv_value    - the part that comes from the value, given presence

A feature with ``iv_total`` high but ``iv_value`` near zero should be replaced
by a single presence flag.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MISSING_BIN = "__MISSING__"


def _bin_series(series: pd.Series, max_bins: int = 10, min_bin_frac: float = 0.02) -> pd.Series:
    """Bin one feature, always keeping MISSING as its own level."""
    out = pd.Series(index=series.index, dtype=object)
    na = series.isna()
    out[na] = MISSING_BIN
    obs = series[~na]
    if obs.empty:
        return out

    n_unique = obs.nunique()
    if not pd.api.types.is_numeric_dtype(obs) or n_unique <= max_bins:
        # Discrete: keep levels as-is, fold the long tail together so that no
        # bin is too small to carry a stable rate.
        counts = obs.value_counts()
        keep = set(counts[counts >= max(1, int(min_bin_frac * len(obs)))].index)
        if len(keep) > max_bins:
            keep = set(counts.index[:max_bins])
        out[~na] = obs.map(lambda v: str(v) if v in keep else "__OTHER__")
        return out

    # Counts are heavily zero-inflated: zero deserves its own bin, and the
    # positive part gets quantile-binned on its own support.
    zero = obs == 0
    out[obs.index[zero]] = "0"
    pos = obs[~zero]
    if pos.empty:
        return out
    n_pos_bins = max(1, min(max_bins - 1, int(pos.nunique())))
    try:
        binned = pd.qcut(pos, q=n_pos_bins, duplicates="drop")
        out[pos.index] = binned.astype(str)
    except (ValueError, IndexError):
        out[pos.index] = "positive"
    return out


def woe_table(series: pd.Series, target: pd.Series, max_bins: int = 10) -> pd.DataFrame:
    """Per-bin WoE / IV contribution, including the MISSING bin."""
    bins = _bin_series(series, max_bins=max_bins)
    frame = pd.DataFrame({"bin": bins, "y": target.astype(float)})
    frame = frame[frame["y"].notna()]
    if frame.empty:
        return pd.DataFrame(columns=["bin", "n", "n_bad", "bad_rate", "woe", "iv_part", "is_missing_bin"])

    agg = frame.groupby("bin", observed=True)["y"].agg(n="size", n_bad="sum").reset_index()
    total_bad = float(agg["n_bad"].sum())
    total_good = float((agg["n"] - agg["n_bad"]).sum())
    if total_bad <= 0 or total_good <= 0:
        agg[["bad_rate", "woe", "iv_part"]] = np.nan
        agg["is_missing_bin"] = agg["bin"] == MISSING_BIN
        return agg

    n_good = agg["n"] - agg["n_bad"]
    # Haldane-Anscombe style correction keeps empty cells finite.
    dist_bad = (agg["n_bad"] + 0.5) / (total_bad + 0.5 * len(agg))
    dist_good = (n_good + 0.5) / (total_good + 0.5 * len(agg))
    agg["bad_rate"] = agg["n_bad"] / agg["n"]
    agg["woe"] = np.log(dist_bad / dist_good)
    agg["iv_part"] = (dist_bad - dist_good) * agg["woe"]
    agg["is_missing_bin"] = agg["bin"] == MISSING_BIN
    return agg.sort_values("bin").reset_index(drop=True)


def feature_iv(series: pd.Series, target: pd.Series, max_bins: int = 10,
               min_obs_for_value_iv: int = 500) -> dict:
    """Decompose a feature's IV into a presence part and a value part.

    ``iv_presence`` is the IV of the binary notna() indicator - it counts BOTH
    sides of the split. Taking only the MISSING bin's own ``iv_part`` badly
    understates presence on sparse tiers: at 95% missing that bin holds 95% of
    both goods and bads, so its WoE is near zero no matter how sharply the
    remaining 5% separates.

    ``iv_value`` is recomputed on the observed rows alone, so it answers "given
    the record exists, does the value discriminate?" independently of how rare
    the record is. On very sparse tiers it rests on few rows, so
    ``iv_value_reliable`` reports whether it should be trusted at all.
    """
    table = woe_table(series, target, max_bins=max_bins)
    empty = {"iv_total": np.nan, "iv_presence": np.nan, "iv_value": np.nan,
             "missing_woe": np.nan, "n_bins": 0, "n_obs": 0, "iv_value_reliable": False}
    if table.empty or table["iv_part"].isna().all():
        return empty

    iv_total = float(table["iv_part"].sum())
    miss_rows = table[table["is_missing_bin"]]
    missing_woe = float(miss_rows["woe"].iloc[0]) if len(miss_rows) else np.nan

    # IV of the presence indicator: a two-bin WoE table on notna().
    valid = target.notna()
    presence = series.notna()[valid].map({True: "present", False: MISSING_BIN})
    pres_table = woe_table(presence, target[valid], max_bins=2)
    iv_presence = (
        float(pres_table["iv_part"].sum())
        if not pres_table.empty and not pres_table["iv_part"].isna().all()
        else 0.0
    )

    obs_mask = series.notna() & valid
    n_obs = int(obs_mask.sum())
    if n_obs > 0 and target[obs_mask].nunique() > 1:
        sub = woe_table(series[obs_mask], target[obs_mask], max_bins=max_bins)
        iv_value = float(sub["iv_part"].sum()) if not sub["iv_part"].isna().all() else np.nan
    else:
        iv_value = np.nan

    return {"iv_total": iv_total, "iv_presence": iv_presence, "iv_value": iv_value,
            "missing_woe": missing_woe, "n_bins": int(len(table)), "n_obs": n_obs,
            "iv_value_reliable": bool(n_obs >= min_obs_for_value_iv)}


def iv_strength(iv: float) -> str:
    if pd.isna(iv):
        return "n/a"
    if iv < 0.02:
        return "useless"
    if iv < 0.1:
        return "weak"
    if iv < 0.3:
        return "medium"
    if iv < 0.5:
        return "strong"
    return "suspicious"


def iv_frame(df: pd.DataFrame, target: pd.Series, features: list[str], max_bins: int = 10) -> pd.DataFrame:
    rows = []
    for f in features:
        rec = feature_iv(df[f], target, max_bins=max_bins)
        rec["feature"] = f
        rec["strength"] = iv_strength(rec["iv_total"])
        # What share of the feature's total IV is explained by presence alone?
        # Capped at 100: presence and value bins are not perfectly additive, so
        # a presence-dominated feature can compute marginally above 1.
        total = rec["iv_total"]
        rec["presence_share_of_iv"] = (
            min(100.0, 100.0 * rec["iv_presence"] / total)
            if total and not pd.isna(total) and total > 0 else np.nan
        )
        rows.append(rec)
    cols = ["feature", "iv_total", "iv_presence", "iv_value", "presence_share_of_iv",
            "missing_woe", "n_obs", "iv_value_reliable", "n_bins", "strength"]
    return pd.DataFrame(rows, columns=cols).sort_values("iv_total", ascending=False).reset_index(drop=True)
