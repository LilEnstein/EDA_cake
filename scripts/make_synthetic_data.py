"""Generate a synthetic dataset that mirrors the discrete feature block.

The real dataset is not in this repository. This generator reproduces the
*structure* described in the profiling pass - the same missing-rate anchors,
the same shapes, the same semantic families, and crucially the same
source-driven missingness (features from one upstream table go null together)
- so the analysis pipeline can be executed and validated end to end.

Numbers produced from this file are illustrative. Point the CLI at the real
table to get real numbers.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

# feature, family, source block, missing %, shape kind
SPEC: list[tuple[str, str, str, float, str]] = [
    # --- M0 : always present -------------------------------------------------
    ("enq_30d",              "enq",   "core",      0.0,  "tcount"),
    ("enq_90d",              "enq",   "core",      0.0,  "tcount"),
    ("enq_365d",             "enq",   "core",      0.0,  "tcount"),
    ("n_flags",              "agg",   "core",      0.0,  "count"),
    ("flag_rej_hit",         "rej",   "core",      0.0,  "binary"),
    ("rej_cnt_365d",         "rej",   "core",      0.0,  "tcount"),
    # --- M12 : Karma events --------------------------------------------------
    ("k_ev_30d",             "karma", "karma",    12.0,  "tcount"),
    ("k_ev_90d",             "karma", "karma",    12.0,  "tcount"),
    ("k_ev_365d",            "karma", "karma",    12.0,  "tcount"),
    ("karma_num_org",        "karma", "karma",    12.0,  "count"),
    ("karma_score",          "karma", "karma",    12.0,  "score"),
    # --- M33 : KQ ------------------------------------------------------------
    ("kq_n_30d",             "kq",    "kq",       33.0,  "tcount"),
    ("kq_n_90d",             "kq",    "kq",       33.0,  "tcount"),
    ("kq_n_365d",            "kq",    "kq",       33.0,  "tcount"),
    ("kq_num_org",           "kq",    "kq",       33.0,  "count"),
    ("kqc_n_30d",            "kqc",   "kqc",      35.0,  "tcount"),
    ("kqc_score_pct",        "kqc",   "kqc",      35.0,  "score"),
    # --- M43 : anti-fraud scoring -------------------------------------------
    ("af_scoring_num_org",   "af",    "af_score", 43.0,  "count"),
    ("af_scoring_n_30d",     "af",    "af_score", 43.0,  "tcount"),
    ("af_scoring_percentile","af",    "af_score", 43.0,  "score"),
    # --- M52 : anti-fraud core ----------------------------------------------
    ("af_antifraud_num_org", "af",    "af_core",  52.0,  "count"),
    ("af_antifraud_n_90d",   "af",    "af_core",  52.0,  "tcount"),
    ("afc_num_org",          "af",    "af_core",  52.0,  "count"),
    # --- M56 : identity match / network -------------------------------------
    ("M2I_idmatched_proc",   "m2i",   "m2i",      56.0,  "technical"),
    ("M2I_idmatched_score",  "m2i",   "m2i",      56.0,  "score"),
    ("lnk_deg_30d",          "lnk",   "network",  57.0,  "tcount"),
    ("lnk_num_org",          "lnk",   "network",  57.0,  "count"),
    ("nc_deg_90d",           "nc",    "network",  57.0,  "tcount"),
    # --- M77 : device / user agent ------------------------------------------
    ("ua_chrome_major",      "ua",    "ua",       77.0,  "technical"),
    ("ua_is_mobile",         "ua",    "ua",       77.0,  "binary"),
    ("ua_os_version",        "ua",    "ua",       77.0,  "technical"),
    # --- M88 : anti-fraud institution counters ------------------------------
    ("ANTIFRAUD_ins_numOrg", "af",    "af_ins",   88.0,  "count"),
    ("ANTIFRAUD_percentile", "af",    "af_ins",   88.0,  "score"),
    ("ANTIFRAUD_ins_n_30d",  "af",    "af_ins",   88.0,  "tcount"),
    # --- M90+ : credit + phone identity -------------------------------------
    ("af_credit_num_org",    "af",    "af_credit",90.0,  "count"),
    ("af_credit_n_90d",      "af",    "af_credit",90.0,  "tcount"),
    ("afup_num_org",         "afup",  "afup",     91.0,  "count"),
    ("afup_hit_30d",         "afup",  "afup",     91.0,  "tcount"),
    ("afup_flag",            "afup",  "afup",     91.0,  "binary"),
    # --- M95+ : PDL / blacklist ---------------------------------------------
    ("bl_pdl_maxdpd",        "pdl",   "bl_pdl",   95.0,  "count"),
    ("bl_pdl_num_org",       "pdl",   "bl_pdl",   95.0,  "count"),
    ("k_npdl_n_90d",         "pdl",   "k_pdl",    96.0,  "tcount"),
    ("kg_pdl_maxdpd",        "pdl",   "k_pdl",    96.0,  "count"),
    ("bl_hit_flag",          "bl",    "bl_hit",   96.5,  "binary"),
    # --- M99 : lineage / audit ----------------------------------------------
    ("BLACKLIST_fe_batch_id","bl",    "bl_batch", 99.0,  "technical"),
    ("BLACKLIST_fe_src",     "bl",    "bl_batch", 99.0,  "technical"),
]

#: Families whose presence carries risk signal, and how strong that signal is
#: on the log-odds scale. Blacklist/PDL presence is what a hit-list means.
PRESENCE_EFFECT = {
    "bl_pdl": 1.9, "k_pdl": 1.6, "bl_hit": 2.1, "afup": 0.9,
    "af_credit": 0.5, "af_ins": 0.45, "af_core": 0.25, "af_score": 0.2,
    "network": 0.15, "m2i": -0.3, "ua": -0.1, "kq": 0.0, "kqc": 0.0,
    "karma": 0.1, "core": 0.0, "bl_batch": 0.0,
}
#: Families whose *value* also matters, beyond mere presence.
VALUE_EFFECT = {"karma": 0.35, "kq": 0.30, "kqc": 0.20, "core": 0.55,
                "af_score": 0.25, "af_core": 0.15, "bl_pdl": 0.20}


def _window_days(name: str) -> int | None:
    """Extract the time window encoded in a feature name (``kq_n_90d`` -> 90)."""
    m = re.search(r"_(\d+)d$", name.lower())
    return int(m.group(1)) if m else None


def _draw(kind: str, n: int, rng: np.random.Generator) -> np.ndarray:
    if kind == "binary":
        return rng.binomial(1, 0.28, n).astype(float)
    if kind == "count":
        return rng.negative_binomial(1.2, 0.45, n).astype(float)
    if kind == "tcount":
        return rng.negative_binomial(0.8, 0.42, n).astype(float)
    if kind == "score":
        return np.clip(rng.beta(2.2, 3.0, n) * 100.0, 0, 100)
    if kind == "technical":
        return rng.integers(100000, 999999, n).astype(float)
    raise ValueError(kind)


def generate(n_rows: int = 40000, seed: int = 7, base_rate: float = 0.08) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # One presence mask per SOURCE, shared by every feature from that source.
    # This is what makes missingness structural rather than per-column noise.
    sources: dict[str, float] = {}
    for _, _, source, miss, _ in SPEC:
        sources.setdefault(source, miss)
    latent_risk = rng.normal(0, 1, n_rows)
    present: dict[str, np.ndarray] = {}
    for source, miss in sources.items():
        # Presence is itself risk-correlated for hit-list style sources.
        eff = PRESENCE_EFFECT.get(source, 0.0)
        if miss <= 0:
            present[source] = np.ones(n_rows, dtype=bool)
            continue
        z = rng.normal(0, 1, n_rows) + eff * latent_risk
        cut = np.quantile(z, miss / 100.0)
        present[source] = z > cut

    # Each source has ONE underlying activity intensity. Every counter it emits
    # is a view on that intensity, which is why real blocks are so redundant:
    # the 30d/90d/365d windows are nested and num_org tracks the same activity.
    intensity = {src: rng.gamma(1.4, 1.0, n_rows) for src in sources}

    def window_counts(source: str, days: int) -> np.ndarray:
        return rng.poisson(intensity[source] * days / 120.0).astype(float)

    data: dict[str, np.ndarray] = {}
    cumulative: dict[tuple[str, str], np.ndarray] = {}

    for name, _family, source, _miss, kind in SPEC:
        window = _window_days(name)
        if kind == "tcount" and window is not None:
            # Nested windows: 30d <= 90d <= 365d, built by adding the increment
            # between windows rather than drawing each one independently.
            prev_key = (source, "cum")
            base = cumulative.get(prev_key)
            col = window_counts(source, window)
            if base is not None:
                col = np.maximum(col, base)
            cumulative[prev_key] = col
        elif kind == "count" and "org" in name.lower():
            # Organisation counts saturate: many events, few distinct orgs.
            col = np.minimum(rng.poisson(intensity[source] * 0.9), 12).astype(float)
        else:
            col = _draw(kind, n_rows, rng)
        data[name] = col

    logit = np.log(base_rate / (1 - base_rate)) + 0.9 * latent_risk
    n_value_terms = max(1, sum(1 for _, _, src, _, k in SPEC
                               if VALUE_EFFECT.get(src) and k != "technical"))
    for name, _family, source, _miss, kind in SPEC:
        col = data[name]
        mask = present[source]
        veff = VALUE_EFFECT.get(source, 0.0)
        if veff and kind != "technical":
            scaled = (col - col.mean()) / (col.std() + 1e-9)
            logit += veff * np.where(mask, scaled, 0.0) * 12.0 / n_value_terms
        col = col.copy()
        col[~mask] = np.nan
        data[name] = col

    for source, mask in present.items():
        logit += PRESENCE_EFFECT.get(source, 0.0) * mask.astype(float) / 6.0

    df = pd.DataFrame(data)
    df["target"] = rng.binomial(1, 1 / (1 + np.exp(-logit)))
    df["application_id"] = np.arange(1, n_rows + 1)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", type=int, default=40000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/synthetic_discrete_block.parquet")
    args = ap.parse_args()

    df = generate(args.rows, args.seed)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False) if out.suffix == ".parquet" else df.to_csv(out, index=False)
    print(f"wrote {out}  rows={len(df)}  cols={df.shape[1]}  bad_rate={df['target'].mean():.4f}")


if __name__ == "__main__":
    main()
