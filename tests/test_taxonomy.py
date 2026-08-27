"""The taxonomy must reproduce the hand-made grouping it was derived from."""

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from eda_cake.taxonomy import (  # noqa: E402
    BINARY, COUNT, SCORE, TECHNICAL, TEMPORAL_COUNT,
    MISSING_TIERS, assign_missing_tier, assign_semantic, label_features,
    shape_from_name, shape_from_values,
)


@pytest.mark.parametrize("tier", MISSING_TIERS, ids=lambda t: t.name)
def test_anchor_snaps_to_its_own_tier(tier):
    assert assign_missing_tier(tier.anchor) == tier.name


def test_tier_boundaries_are_monotone():
    seen = [assign_missing_tier(p) for p in np.arange(0, 100.01, 0.25)]
    order = [t.name for t in MISSING_TIERS]
    positions = [order.index(s) for s in seen]
    assert positions == sorted(positions), "tier assignment must never go backwards"


def test_full_missing_lands_in_m99():
    assert assign_missing_tier(100.0) == "M99"


@pytest.mark.parametrize("feature,expected", [
    ("kq_n_30d", "KQ"),
    ("kqc_score_pct", "KQC"),          # kqc_ must beat kq_
    ("karma_num_org", "Karma"),
    ("k_ev_30d", "Karma"),
    ("af_scoring_num_org", "Anti-fraud"),
    ("afc_num_org", "Anti-fraud"),
    ("afup_num_org", "Phone identity"),  # afup_ must beat af_
    ("lnk_deg_30d", "Network"),
    ("nc_deg_90d", "Network"),
    ("bl_hit_flag", "Blacklist"),
    ("BLACKLIST_fe_batch_id", "Blacklist"),
    ("flag_rej_hit", "Rejection"),
    ("k_npdl_n_90d", "PDL"),           # k_npdl_ must beat k_
    ("kg_pdl_maxdpd", "PDL"),
    ("bl_pdl_maxdpd", "PDL"),          # bl_pdl_ must beat bl_
])
def test_semantic_prefix_precedence(feature, expected):
    assert assign_semantic(feature) == expected


def test_unknown_prefix_is_flagged_not_silently_bucketed():
    assert assign_semantic("totally_unknown_column") == "Unassigned"


@pytest.mark.parametrize("feature,expected", [
    ("flag_rej_hit", BINARY),
    ("ua_is_mobile", BINARY),
    ("n_flags", COUNT),
    ("kq_n_30d", TEMPORAL_COUNT),
    ("enq_365d", TEMPORAL_COUNT),
    ("ANTIFRAUD_percentile", SCORE),
    ("BLACKLIST_fe_batch_id", TECHNICAL),
    ("M2I_idmatched_proc", TECHNICAL),
    ("ua_chrome_major", TECHNICAL),
    # "scoring" is a qualifier here - the column counts organisations.
    ("af_scoring_num_org", COUNT),
])
def test_shape_from_name(feature, expected):
    assert shape_from_name(feature) == expected


def test_shape_from_values_ignores_the_name():
    assert shape_from_values(pd.Series([0, 1, 1, 0, np.nan])) == BINARY
    assert shape_from_values(pd.Series([0, 3, 7, 2, 11, 4])) == COUNT
    assert shape_from_values(pd.Series([0.12, 0.87, 0.4, 0.55])) == SCORE
    assert shape_from_values(pd.Series([], dtype=float)) == "Other"


def test_temporal_window_is_not_reported_as_a_conflict():
    """Values can never see the time window, so Count-vs-Temporal is expected."""
    df = pd.DataFrame({"kq_n_30d": np.random.default_rng(0).poisson(2, 500).astype(float)})
    labels = label_features(df)
    row = labels.iloc[0]
    assert row["shape"] == TEMPORAL_COUNT
    assert bool(row["shape_agrees"]) is True


def test_label_features_covers_all_three_axes():
    rng = np.random.default_rng(1)
    df = pd.DataFrame({
        "enq_30d": rng.poisson(2, 1000).astype(float),
        "kq_n_90d": rng.poisson(1, 1000).astype(float),
        "bl_pdl_maxdpd": rng.poisson(1, 1000).astype(float),
    })
    df.loc[df.index[:950], "bl_pdl_maxdpd"] = np.nan
    labels = label_features(df)
    assert set(labels["feature"]) == set(df.columns)
    assert labels.loc[labels["feature"] == "bl_pdl_maxdpd", "missing_tier"].iloc[0] == "M95+"
    assert labels.loc[labels["feature"] == "bl_pdl_maxdpd", "semantic"].iloc[0] == "PDL"
    assert labels["missing_pct"].between(0, 100).all()
