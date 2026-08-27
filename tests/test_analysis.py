"""Behavioural tests for the analysis layer.

Each test builds data with a KNOWN structure and asserts the pipeline recovers
it, rather than asserting on whatever numbers the code happens to produce.
"""

import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from eda_cake.group_analysis import analyse_group, run_full_analysis, spread_report  # noqa: E402
from eda_cake.iv import feature_iv, woe_table, MISSING_BIN  # noqa: E402
from eda_cake.redundancy import comissing_jaccard, missingness_blocks, pairwise_association  # noqa: E402
from eda_cake.taxonomy import label_features  # noqa: E402

RNG = np.random.default_rng(20240827)


def _block(n=4000):
    """Two sources: A null on rows 0-999, B null on rows 2000-2999."""
    df = pd.DataFrame({
        "kq_n_30d": RNG.poisson(2, n).astype(float),
        "kq_n_90d": RNG.poisson(4, n).astype(float),
        "af_credit_num_org": RNG.poisson(1, n).astype(float),
        "af_credit_n_90d": RNG.poisson(1, n).astype(float),
    })
    df.loc[df.index[:1000], ["kq_n_30d", "kq_n_90d"]] = np.nan
    df.loc[df.index[2000:3000], ["af_credit_num_org", "af_credit_n_90d"]] = np.nan
    return df


def test_comissing_detects_shared_source():
    df = _block()
    jac = comissing_jaccard(df, list(df.columns))
    assert jac.loc["kq_n_30d", "kq_n_90d"] == 1.0          # same source
    assert jac.loc["kq_n_30d", "af_credit_num_org"] == 0.0  # disjoint sources


def test_missingness_blocks_split_distinct_sources():
    df = _block()
    blocks = missingness_blocks(df, list(df.columns))
    assert len(blocks) == 2
    assert sorted(len(b) for b in blocks) == [2, 2]


def test_association_uses_only_rows_where_both_are_present():
    """Two independent features that share a null pattern must NOT look correlated."""
    n = 4000
    a = RNG.poisson(3, n).astype(float)
    b = RNG.poisson(3, n).astype(float)
    df = pd.DataFrame({"kq_n_30d": a, "kq_n_90d": b})
    df.loc[df.index[:3000], :] = np.nan  # 75% co-missing, values independent
    assoc = pairwise_association(df, list(df.columns))
    assert assoc["n_overlap"].iloc[0] == 1000
    assert abs(assoc["assoc"].iloc[0]) < 0.15


def test_woe_table_always_keeps_a_missing_bin():
    s = pd.Series([1.0, 2.0, np.nan] * 400)
    y = pd.Series(RNG.binomial(1, 0.2, 1200))
    table = woe_table(s, y)
    assert table["is_missing_bin"].sum() == 1
    assert int(table.loc[table["is_missing_bin"], "n"].iloc[0]) == 400


def test_iv_attributes_signal_to_presence_when_only_presence_matters():
    """Value is pure noise; presence fully determines the risk."""
    n = 20000
    present = RNG.random(n) < 0.1
    y = np.where(present, RNG.binomial(1, 0.45, n), RNG.binomial(1, 0.05, n))
    value = RNG.normal(0, 1, n)
    s = pd.Series(np.where(present, value, np.nan))
    rec = feature_iv(s, pd.Series(y))
    assert rec["iv_presence"] > 0.5
    assert rec["iv_value"] < 0.05
    assert rec["iv_presence"] / rec["iv_total"] > 0.9


def test_iv_attributes_signal_to_value_when_presence_is_random():
    """Presence is random; only the value discriminates."""
    n = 20000
    present = RNG.random(n) < 0.5
    value = RNG.normal(0, 1, n)
    y = RNG.binomial(1, 1 / (1 + np.exp(-1.6 * value)))
    s = pd.Series(np.where(present, value, np.nan))
    rec = feature_iv(s, pd.Series(y))
    assert rec["iv_value"] > 0.3
    assert rec["iv_presence"] < 0.02


def test_iv_value_flagged_unreliable_on_a_tiny_observed_subset():
    n = 5000
    s = pd.Series(np.where(RNG.random(n) < 0.99, np.nan, RNG.normal(0, 1, n)))
    rec = feature_iv(s, pd.Series(RNG.binomial(1, 0.2, n)))
    assert rec["n_obs"] < 500
    assert rec["iv_value_reliable"] is False


def test_spread_report_flags_a_family_split_across_tiers():
    n = 3000
    df = pd.DataFrame({
        "af_scoring_num_org": RNG.poisson(1, n).astype(float),
        "af_credit_num_org": RNG.poisson(1, n).astype(float),
        "kq_n_30d": RNG.poisson(1, n).astype(float),
    })
    df.loc[df.index[:int(0.43 * n)], "af_scoring_num_org"] = np.nan
    df.loc[df.index[:int(0.90 * n)], "af_credit_num_org"] = np.nan
    df.loc[df.index[:int(0.33 * n)], "kq_n_30d"] = np.nan
    spread = spread_report(label_features(df)).set_index("semantic")
    assert spread.loc["Anti-fraud", "n_tiers_spanned"] == 2
    assert not spread.loc["Anti-fraud", "single_source"]
    assert spread.loc["KQ", "single_source"]


def test_analyse_group_reports_structural_missingness():
    df = _block()
    labels = label_features(df)
    res = analyse_group(df, labels, "semantic", "KQ")
    assert res.summary["n_features"] == 2
    assert res.summary["n_missing_blocks"] == 1
    assert any("cấu trúc" in a for a in res.recommendation["actions"])


def test_run_full_analysis_labels_every_feature_once():
    df = _block()
    df["target"] = RNG.binomial(1, 0.2, len(df))
    result = run_full_analysis(df, target_col="target")
    assert len(result["labels"]) == 4
    assert result["labels"]["feature"].is_unique
    assert set(result["groups"]) == {"missing_tier", "shape", "semantic"}
    assert result["iv"] is not None and len(result["iv"]) == 4
    # every feature appears in exactly one group per axis
    for axis, groups in result["groups"].items():
        covered = [f for g in groups for f in g.features]
        assert sorted(covered) == sorted(result["labels"]["feature"]), axis
