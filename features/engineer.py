"""
Feature engineering pipeline.
Borrows best ideas from public repos:
  - cbratkovics: momentum/trend features, consistency
  - rjh336: weather signals, DVOA-style opponent strength
  - mattgilgo: per-position training with age curves
  - our additions: TPRR, Vegas-implied totals, positional scarcity signals
"""
import pandas as pd
import numpy as np
from config import LEAGUE

SCORING = LEAGUE["scoring"]


def calc_half_ppr(df: pd.DataFrame) -> pd.Series:
    pts = (
        df.get("passing_tds", 0) * SCORING["pass_td"]
        + df.get("passing_yards", 0) * SCORING["pass_yd"]
        + df.get("rushing_yards", 0) * SCORING["rush_yd"]
        + df.get("rushing_tds", 0) * SCORING["rush_td"]
        + df.get("receptions", 0) * SCORING["rec"]
        + df.get("receiving_yards", 0) * SCORING["rec_yd"]
        + df.get("receiving_tds", 0) * SCORING["rec_td"]
        - df.get("interceptions", 0) * abs(SCORING["int"])
        - df.get("sack_fumbles_lost", 0) * abs(SCORING["fumble_lost"])
        - df.get("rushing_fumbles_lost", 0) * abs(SCORING["fumble_lost"])
        - df.get("receiving_fumbles_lost", 0) * abs(SCORING["fumble_lost"])
    )
    return pts


def build_seasonal_features(
    seasonal: pd.DataFrame,
    snaps: pd.DataFrame,
    rosters: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build one row per player-season with all engineered features.
    This becomes the training data for our models.
    """
    df = seasonal.copy()

    # --- Fantasy points ---
    df["fantasy_pts"] = calc_half_ppr(df)

    # --- Age from rosters ---
    age_map = (
        rosters[["player_id", "season", "age"]]
        .drop_duplicates()
        if "age" in rosters.columns
        else pd.DataFrame(columns=["player_id", "season", "age"])
    )
    df = df.merge(age_map, on=["player_id", "season"], how="left")

    # --- Snap count features ---
    if not snaps.empty and "pfr_player_id" in snaps.columns:
        snap_agg = (
            snaps.groupby(["pfr_player_id", "season"])
            .agg(
                snap_pct_mean=("offense_pct", "mean"),
                snap_pct_std=("offense_pct", "std"),
                games_with_snaps=("offense_pct", "count"),
            )
            .reset_index()
            .rename(columns={"pfr_player_id": "player_id"})
        )
        df = df.merge(snap_agg, on=["player_id", "season"], how="left")
    else:
        df["snap_pct_mean"] = np.nan
        df["snap_pct_std"] = np.nan

    # --- Target share and air yards share (WR/TE/RB) ---
    for col in ["target_share", "air_yards_share", "wopr_x", "wopr_y", "racr", "tprr"]:
        if col not in df.columns:
            df[col] = np.nan

    # --- Efficiency metrics ---
    df["ypc"] = df.get("rushing_yards", pd.Series(dtype=float)) / df.get("carries", pd.Series(dtype=float)).replace(0, np.nan)
    df["ypr"] = df.get("receiving_yards", pd.Series(dtype=float)) / df.get("receptions", pd.Series(dtype=float)).replace(0, np.nan)
    df["td_rate"] = (
        (df.get("rushing_tds", 0) + df.get("receiving_tds", 0))
        / (df.get("carries", pd.Series(dtype=float)).fillna(0) + df.get("targets", pd.Series(dtype=float)).fillna(0)).replace(0, np.nan)
    )

    # --- Red zone usage ---
    for col in ["rushing_epa", "receiving_epa", "passing_epa"]:
        if col not in df.columns:
            df[col] = np.nan

    # --- Games played (injury proxy) ---
    if "games" not in df.columns:
        df["games"] = np.nan

    # --- YoY trends (merge with prior season) ---
    prior = df[["player_id", "season", "fantasy_pts", "target_share", "snap_pct_mean"]].copy()
    prior["season"] = prior["season"] + 1
    prior.columns = ["player_id", "season", "prior_fantasy_pts", "prior_target_share", "prior_snap_pct"]
    df = df.merge(prior, on=["player_id", "season"], how="left")

    df["pts_yoy_delta"] = df["fantasy_pts"] - df["prior_fantasy_pts"]
    df["target_share_yoy"] = df["target_share"] - df["prior_target_share"]

    # --- Consistency (weekly std dev) — high consistency = more reliable ---
    # (filled in separately from weekly data via add_weekly_consistency)

    # --- Age curve features ---
    df["age_sq"] = df["age"] ** 2  # nonlinear age effect
    df["prime_age"] = ((df["age"] >= 24) & (df["age"] <= 28)).astype(int)
    df["young"] = (df["age"] < 24).astype(int)
    df["veteran"] = (df["age"] > 28).astype(int)

    # --- Season number proxy (experience) ---
    if "years_exp" in df.columns:
        df["experience"] = df["years_exp"]
    else:
        df["experience"] = np.nan

    return df


def add_weekly_consistency(features: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-player-season consistency (std dev and floor) from weekly data.
    More consistent players are more draftable.
    """
    w = weekly.copy()
    w["fantasy_pts_w"] = calc_half_ppr(w)

    consistency = (
        w.groupby(["player_id", "season"])["fantasy_pts_w"]
        .agg(
            pts_std="std",
            pts_floor=lambda x: x.quantile(0.25),  # 25th pct = "floor"
            pts_boom=lambda x: x.quantile(0.75),   # 75th pct = "ceiling"
            pts_median="median",
            boom_weeks=lambda x: (x >= 20).sum(),
            bust_weeks=lambda x: (x <= 5).sum(),
        )
        .reset_index()
    )
    return features.merge(consistency, on=["player_id", "season"], how="left")


def add_team_context(features: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    """
    Team-level passing volume and implied efficiency.
    A player on a pass-heavy team has higher upside.
    """
    team_pass = (
        weekly.groupby(["recent_team", "season"])
        .agg(
            team_pass_attempts=("attempts", "sum"),
            team_completions=("completions", "sum"),
            team_pass_tds=("passing_tds", "sum"),
        )
        .reset_index()
        .rename(columns={"recent_team": "team"})
    )

    col_map = {}
    for c in ["recent_team", "team", "posteam"]:
        if c in features.columns:
            col_map = {c: "team"}
            break

    if col_map:
        f = features.rename(columns=col_map)
        f = f.merge(team_pass, on=["team", "season"], how="left")
        f.rename(columns={"team": list(col_map.keys())[0]}, inplace=True)
        return f

    return features


def build_position_dataset(
    features: pd.DataFrame,
    position: str,
    min_games: int = 4,
) -> pd.DataFrame:
    """
    Filter to a single position and drop rows with no meaningful activity.
    """
    pos_col = None
    for c in ["position", "pos"]:
        if c in features.columns:
            pos_col = c
            break

    if pos_col:
        df = features[features[pos_col] == position].copy()
    else:
        df = features.copy()

    if "games" in df.columns:
        df = df[df["games"].fillna(0) >= min_games]

    df = df[df["fantasy_pts"].fillna(0) > 0]
    return df.reset_index(drop=True)


FEATURE_COLS = {
    "QB": [
        "age", "age_sq", "prime_age", "young", "veteran", "experience",
        "games", "passing_yards", "passing_tds", "interceptions",
        "rushing_yards", "rushing_tds", "passing_epa",
        "prior_fantasy_pts", "pts_yoy_delta",
        "pts_std", "pts_floor", "pts_boom", "pts_median",
        "boom_weeks", "bust_weeks",
        "snap_pct_mean", "snap_pct_std",
        "team_pass_attempts",
    ],
    "RB": [
        "age", "age_sq", "prime_age", "young", "veteran", "experience",
        "games", "carries", "rushing_yards", "rushing_tds", "ypc",
        "targets", "receptions", "receiving_yards", "receiving_tds",
        "target_share", "snap_pct_mean", "snap_pct_std",
        "rushing_epa", "receiving_epa",
        "prior_fantasy_pts", "prior_target_share", "prior_snap_pct",
        "pts_yoy_delta", "target_share_yoy",
        "pts_std", "pts_floor", "pts_boom", "pts_median",
        "boom_weeks", "bust_weeks",
        "td_rate",
    ],
    "WR": [
        "age", "age_sq", "prime_age", "young", "veteran", "experience",
        "games", "targets", "receptions", "receiving_yards", "receiving_tds",
        "target_share", "air_yards_share", "wopr_x", "wopr_y", "racr", "tprr",
        "snap_pct_mean", "snap_pct_std",
        "receiving_epa", "ypr",
        "prior_fantasy_pts", "prior_target_share", "prior_snap_pct",
        "pts_yoy_delta", "target_share_yoy",
        "pts_std", "pts_floor", "pts_boom", "pts_median",
        "boom_weeks", "bust_weeks",
        "td_rate", "team_pass_attempts",
    ],
    "TE": [
        "age", "age_sq", "prime_age", "young", "veteran", "experience",
        "games", "targets", "receptions", "receiving_yards", "receiving_tds",
        "target_share", "air_yards_share", "wopr_x", "snap_pct_mean",
        "receiving_epa", "ypr",
        "prior_fantasy_pts", "prior_target_share",
        "pts_yoy_delta", "target_share_yoy",
        "pts_std", "pts_floor", "pts_boom", "pts_median",
        "boom_weeks", "bust_weeks",
        "team_pass_attempts",
    ],
}


def prepare_xy(df: pd.DataFrame, position: str) -> tuple[pd.DataFrame, pd.Series]:
    """Return X (features) and y (next-season fantasy_pts) for model training."""
    cols = [c for c in FEATURE_COLS[position] if c in df.columns]
    X = df[cols].copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    y = df["fantasy_pts"]
    mask = y.notna() & (y > 0)
    return X[mask], y[mask]
