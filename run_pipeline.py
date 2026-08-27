"""
Main pipeline: fetch data → engineer features → train models → generate projections.
Run this before the draft to train your models.

Usage:
  python run_pipeline.py              # train on cached data
  python run_pipeline.py --refresh    # re-download all data first
"""
import sys
import argparse
import pathlib
import pandas as pd
import numpy as np

from config import TRAINING_YEARS, PROJECTION_YEAR
from data.fetch import load_all
from features.engineer import (
    build_seasonal_features,
    add_weekly_consistency,
    add_team_context,
    build_position_dataset,
    prepare_xy,
    FEATURE_COLS,
)
from models.projector import train_all, PositionProjector
from models.star_criteria import train_star_predictors


def run(refresh: bool = False):
    print(f"\n{'='*60}")
    print(f"  Fantasy Football Pipeline — {PROJECTION_YEAR}")
    print(f"  Training years: {TRAINING_YEARS[0]}–{TRAINING_YEARS[-1]}")
    print(f"{'='*60}\n")

    # 1. Load data
    print("[1/4] Loading data...")
    data = load_all(refresh=refresh)
    weekly = data["weekly"]
    seasonal = data["seasonal"]
    snaps = data["snaps"]
    rosters = data["rosters"]

    print(f"  Weekly rows: {len(weekly):,}")
    print(f"  Seasonal rows: {len(seasonal):,}")
    print(f"  Snap count rows: {len(snaps):,}")

    # 2. Feature engineering
    print("\n[2/4] Engineering features...")
    features = build_seasonal_features(seasonal, snaps, rosters)
    features = add_weekly_consistency(features, weekly)
    features = add_team_context(features, weekly)
    print(f"  Feature matrix: {len(features):,} rows × {len(features.columns)} columns")

    # Check for key columns
    for col in ["fantasy_pts", "age", "games", "target_share"]:
        pct_filled = features[col].notna().mean() * 100 if col in features.columns else 0
        print(f"  {col}: {pct_filled:.0f}% populated")

    # 3. Build train datasets per position
    print("\n[3/4] Building position datasets...")
    POSITIONS = ["QB", "RB", "WR", "TE"]
    datasets = {}
    for pos in POSITIONS:
        pos_df = build_position_dataset(features, pos)
        if len(pos_df) < 30:
            print(f"  {pos}: only {len(pos_df)} rows — skipping")
            continue
        X, y = prepare_xy(pos_df, pos)
        datasets[pos] = (X, y)
        print(f"  {pos}: {len(X)} samples, {len(X.columns)} features  |  target mean={y.mean():.1f}±{y.std():.1f}")

    # 4. Train projection models
    print("\n[4/5] Training projection models...")
    projectors = train_all(datasets)

    # 5. Train star criteria classifiers (mattgilgo approach)
    print("\n[5/5] Training star criteria classifiers...")
    star_datasets = {}
    for pos in POSITIONS:
        pos_df = build_position_dataset(features, pos)
        if len(pos_df) < 30:
            continue
        X, _ = prepare_xy(pos_df, pos)
        star_datasets[pos] = (X, pos_df.loc[X.index])
    train_star_predictors(star_datasets)

    print("\n--- Feature Importance (top 10 per position) ---")
    for pos, proj in projectors.items():
        if proj.feature_importance is not None:
            print(f"\n  {pos}:")
            for feat, row in proj.feature_importance.head(10).iterrows():
                bar = "█" * int(row["avg"] / proj.feature_importance["avg"].max() * 20)
                print(f"    {feat:<30} {bar}")

    print(f"\n{'='*60}")
    print("  Pipeline complete! Models saved to .models/")
    print("  Run the draft assistant: python draft/assistant.py")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="Re-download all data")
    args = parser.parse_args()
    run(refresh=args.refresh)
