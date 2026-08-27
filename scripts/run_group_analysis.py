"""CLI: run the three-axis group analysis over a discrete feature block.

    python scripts/run_group_analysis.py \
        --input data/discrete_block.parquet \
        --target target \
        --outdir reports/

Reads .parquet / .csv, writes a markdown report plus the underlying tables as
CSV so the numbers can be re-checked without re-running the pipeline.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from eda_cake.group_analysis import run_full_analysis  # noqa: E402
from eda_cake.report import write_report  # noqa: E402


def load(path: pathlib.Path) -> pd.DataFrame:
    if path.suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if path.suffix in (".csv", ".txt"):
        return pd.read_csv(path)
    if path.suffix in (".feather", ".ft"):
        return pd.read_feather(path)
    raise SystemExit(f"unsupported input format: {path.suffix}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--target", default=None, help="binary target column (enables the IV decomposition)")
    ap.add_argument("--exclude", nargs="*", default=[], help="columns to leave out (ids, dates, ...)")
    ap.add_argument("--outdir", default="reports")
    ap.add_argument("--assoc-threshold", type=float, default=0.9)
    ap.add_argument("--comissing-threshold", type=float, default=0.98)
    ap.add_argument("--note", default="", help="banner line placed at the top of the report")
    args = ap.parse_args()

    src = pathlib.Path(args.input)
    df = load(src)
    drop = set(args.exclude) | ({args.target} if args.target else set())
    features = [c for c in df.columns if c not in drop]
    if not features:
        raise SystemExit("no feature columns left after --exclude / --target")
    if args.target and args.target not in df.columns:
        raise SystemExit(f"target column '{args.target}' not in {src}")

    print(f"[1/3] loaded {src}  rows={len(df):,}  features={len(features)}")
    result = run_full_analysis(
        df, features=features, target_col=args.target,
        assoc_threshold=args.assoc_threshold,
        comissing_threshold=args.comissing_threshold,
    )
    print("[2/3] analysis done "
          f"(tiers={result['labels']['missing_tier'].nunique()}, "
          f"families={result['labels']['semantic'].nunique()})")

    outdir = pathlib.Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tables = {
        "feature_labels.csv": result["labels"],
        "feature_profiles.csv": result["profiles"],
        "missingness_structure.csv": result["missingness"],
        "semantic_spread.csv": result["spread"],
        "quality_flags.csv": result["quality"],
        "crosstab_tier_x_semantic.csv": result["crosstabs"]["tier_x_semantic"].reset_index(),
        "crosstab_tier_x_shape.csv": result["crosstabs"]["tier_x_shape"].reset_index(),
        "crosstab_semantic_x_shape.csv": result["crosstabs"]["semantic_x_shape"].reset_index(),
    }
    if result.get("iv") is not None:
        tables["feature_iv.csv"] = result["iv"]
    for name, table in tables.items():
        table.to_csv(outdir / name, index=False)

    report_path = outdir / "group_analysis.md"
    write_report(result, str(report_path), data_note=args.note)
    print(f"[3/3] wrote {report_path} and {len(tables)} CSV tables into {outdir}/")


if __name__ == "__main__":
    main()
