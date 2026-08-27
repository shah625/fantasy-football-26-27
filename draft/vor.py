"""
Value Over Replacement (VOR) calculator + draft value scoring.
VOR = player_projection - replacement_level_projection_at_their_position
Replacement level = the projected points of the last "startable" player at that position.

Also implements: positional scarcity adjustment, ADP-based value (projected pts / ADP),
and snake-draft positional awareness for pick 9 in a 10-team league.
"""
import pandas as pd
import numpy as np
from config import REPLACEMENT_RANKS, LEAGUE, MY_PICKS


def compute_vor(players: pd.DataFrame) -> pd.DataFrame:
    """
    Input: players DataFrame with columns [player, team, position, projection, proj_std, adp]
    Output: same DataFrame with VOR, scarcity_adj_vor, value_score, tier columns added.
    """
    df = players.copy()
    df["position"] = df["position"].str.upper().str.strip()
    df["projection"] = pd.to_numeric(df["projection"], errors="coerce").fillna(0)
    df["adp"] = pd.to_numeric(df["adp"], errors="coerce")

    replacement_pts = {}
    for pos, rank in REPLACEMENT_RANKS.items():
        pos_df = df[df["position"] == pos].sort_values("projection", ascending=False)
        if len(pos_df) >= rank:
            replacement_pts[pos] = pos_df.iloc[rank - 1]["projection"]
        elif not pos_df.empty:
            replacement_pts[pos] = pos_df.iloc[-1]["projection"]
        else:
            replacement_pts[pos] = 0

    df["replacement_pts"] = df["position"].map(replacement_pts).fillna(0)
    df["vor"] = df["projection"] - df["replacement_pts"]

    # --- Positional scarcity adjustment ---
    # Positions with fewer elite options get a bonus — reflects real draft pressure
    # RBs get the biggest bonus because top RBs disappear fastest
    scarcity_bonus = {"QB": 0.90, "RB": 1.15, "WR": 1.00, "TE": 0.95}
    df["scarcity_adj_vor"] = df["vor"] * df["position"].map(scarcity_bonus).fillna(1.0)

    # --- ADP-based value (picks where you beat the market) ---
    # Positive = player available later than their projection warrants (value)
    # Negative = player goes earlier than their value (reach)
    df["pos_rank"] = df.groupby("position")["projection"].rank(ascending=False, method="min")
    df["adp_value"] = df["adp"] - df.groupby("position")["adp"].transform(
        lambda x: x.rank(method="min")
    )

    # --- Tier assignment (quartile-based within position) ---
    for pos in df["position"].unique():
        mask = df["position"] == pos
        pos_vor = df.loc[mask, "vor"]
        if len(pos_vor) >= 4:
            df.loc[mask, "tier"] = pd.qcut(
                pos_vor.rank(method="first"), q=4,
                labels=["4", "3", "2", "1"]
            ).astype(str)
        else:
            df.loc[mask, "tier"] = "4"

    # --- Overall draft value score (0–100 scale) ---
    # Combines VOR, scarcity, and consistency (lower std = more reliable)
    std_penalty = df.get("proj_std", pd.Series(0, index=df.index)).fillna(0) * 0.5
    raw_score = df["scarcity_adj_vor"] - std_penalty
    min_s, max_s = raw_score.min(), raw_score.max()
    if max_s > min_s:
        df["value_score"] = ((raw_score - min_s) / (max_s - min_s) * 100).round(1)
    else:
        df["value_score"] = 50.0

    df["vor"] = df["vor"].round(1)
    df["scarcity_adj_vor"] = df["scarcity_adj_vor"].round(1)
    df["value_score"] = df["value_score"].round(1)

    return df.sort_values("value_score", ascending=False).reset_index(drop=True)


def get_best_available(players: pd.DataFrame, drafted: set[str], n: int = 10) -> pd.DataFrame:
    """Return top n undrafted players sorted by value_score."""
    avail = players[~players["player"].isin(drafted)].copy()
    return avail.head(n)


def get_position_available(players: pd.DataFrame, drafted: set[str], position: str, n: int = 5) -> pd.DataFrame:
    avail = players[
        (~players["player"].isin(drafted)) &
        (players["position"] == position.upper())
    ]
    return avail.head(n)


def pick_recommendation(
    players: pd.DataFrame,
    drafted: set[str],
    my_roster: list[dict],
    current_pick: int,
) -> dict:
    """
    Given current board state, return what to draft.
    Considers: roster construction needs, VOR, positional scarcity,
    and snake-draft strategy (what will be available next time you pick).
    """
    avail = players[~players["player"].isin(drafted)].copy()
    if avail.empty:
        return {"recommendation": "No players available", "reason": ""}

    # How many of each position do I already have?
    roster_pos_counts = {}
    for p in my_roster:
        pos = p.get("position", "")
        roster_pos_counts[pos] = roster_pos_counts.get(pos, 0) + 1

    # Roster needs
    needs = {
        "QB": max(0, 2 - roster_pos_counts.get("QB", 0)),
        "RB": max(0, 5 - roster_pos_counts.get("RB", 0)),
        "WR": max(0, 5 - roster_pos_counts.get("WR", 0)),
        "TE": max(0, 2 - roster_pos_counts.get("TE", 0)),
    }

    # Which of MY future picks are coming up (to estimate what will be gone)?
    my_remaining_picks = [p for p in MY_PICKS if p > current_pick]

    # Approximate: players available between now and my next pick
    picks_until_next = (my_remaining_picks[0] - current_pick) if my_remaining_picks else 30
    expected_gone = min(picks_until_next, len(avail))

    # Score: base VOR + need bonus
    need_bonus = {"QB": 0.5, "RB": 1.2, "WR": 1.0, "TE": 0.7}
    avail = avail.copy()
    avail["rec_score"] = (
        avail["scarcity_adj_vor"]
        + avail["position"].map(need_bonus).fillna(1.0) * avail["position"].map(needs).fillna(0)
    )

    # If I already have 2 QBs and no RBs, heavily penalize QB
    if roster_pos_counts.get("QB", 0) >= 2:
        avail.loc[avail["position"] == "QB", "rec_score"] -= 30
    if roster_pos_counts.get("TE", 0) >= 2:
        avail.loc[avail["position"] == "TE", "rec_score"] -= 20

    best = avail.sort_values("rec_score", ascending=False).iloc[0]

    # "Now or never" check — is this player likely to be gone by next pick?
    same_pos = avail[avail["position"] == best["position"]].head(picks_until_next + 1)
    urgency = "high" if len(same_pos) <= picks_until_next else "low"

    return {
        "recommendation": best["player"],
        "position": best["position"],
        "team": best.get("team", ""),
        "projection": best.get("projection", 0),
        "vor": best.get("vor", 0),
        "value_score": best.get("value_score", 0),
        "urgency": urgency,
        "picks_until_next": picks_until_next,
        "reason": _build_reason(best, urgency, picks_until_next, roster_pos_counts),
    }


def _build_reason(player: pd.Series, urgency: str, picks_until_next: int, roster: dict) -> str:
    parts = []
    parts.append(f"Projected {player.get('projection', 0):.0f} pts (VOR +{player.get('vor', 0):.0f})")
    if urgency == "high":
        parts.append(f"likely gone by your next pick in {picks_until_next} slots")
    else:
        parts.append(f"should survive {picks_until_next} picks")

    pos = player.get("position", "")
    count = roster.get(pos, 0)
    if pos == "RB" and count == 0:
        parts.append("fills your biggest need (0 RBs)")
    elif pos == "WR" and count == 0:
        parts.append("fills your biggest need (0 WRs)")

    return "; ".join(parts)
