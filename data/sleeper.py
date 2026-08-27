"""
Sleeper API data fetcher — free, no auth required.
Used for ADP and player metadata as a more reliable alternative to scraping FantasyPros.
Sleeper ADP endpoint reflects actual drafts happening on their platform.
"""
import pathlib
import requests
import pandas as pd
import numpy as np

CACHE = pathlib.Path(__file__).parent.parent / ".cache"
CACHE.mkdir(exist_ok=True)

SLEEPER_BASE = "https://api.sleeper.app/v1"
HEADERS = {"User-Agent": "fantasy-football-model/1.0"}


def fetch_sleeper_players(refresh=False) -> pd.DataFrame:
    """All NFL player metadata from Sleeper — includes position, team, age, status."""
    path = CACHE / "sleeper_players.json"
    if path.exists() and not refresh:
        print("  [cache] Sleeper players")
        return pd.read_json(path).T.reset_index(drop=True)

    print("  [fetch] Sleeper players...")
    r = requests.get(f"{SLEEPER_BASE}/players/nfl", headers=HEADERS, timeout=30)
    r.raise_for_status()
    data = r.json()
    path.write_text(r.text)
    df = pd.DataFrame(data).T.reset_index(drop=True)
    return df


def fetch_sleeper_adp(scoring_type: str = "half_ppr", refresh=False) -> pd.DataFrame:
    """
    Sleeper ADP — derived from real drafts on Sleeper platform.
    scoring_type: 'half_ppr', 'ppr', 'standard'
    """
    path = CACHE / f"sleeper_adp_{scoring_type}.csv"
    if path.exists() and not refresh:
        print(f"  [cache] Sleeper ADP ({scoring_type})")
        return pd.read_csv(path)

    print(f"  [fetch] Sleeper ADP ({scoring_type})...")
    # Sleeper's ADP endpoint
    url = f"{SLEEPER_BASE}/stats/nfl/draft/2026/{scoring_type}"
    try:
        r = requests.get(url, headers=HEADERS, timeout=20)
        r.raise_for_status()
        data = r.json()
        if isinstance(data, list) and data:
            df = pd.DataFrame(data)
            df.to_csv(path, index=False)
            return df
    except Exception as e:
        print(f"  [warn] Sleeper ADP endpoint failed: {e}")

    # Fallback: use trending players endpoint
    return _sleeper_trending_fallback(scoring_type, path)


def _sleeper_trending_fallback(scoring_type: str, path: pathlib.Path) -> pd.DataFrame:
    """Use Sleeper trending + player data to approximate ADP."""
    try:
        r = requests.get(
            f"{SLEEPER_BASE}/players/nfl/trending/add?lookback_hours=168&limit=200",
            headers=HEADERS, timeout=15
        )
        r.raise_for_status()
        trending = r.json()

        players_r = requests.get(f"{SLEEPER_BASE}/players/nfl", headers=HEADERS, timeout=30)
        players_r.raise_for_status()
        all_players = players_r.json()

        rows = []
        for i, item in enumerate(trending):
            pid = item.get("player_id", "")
            p = all_players.get(pid, {})
            rows.append({
                "player_id": pid,
                "player": f"{p.get('first_name','')} {p.get('last_name','')}".strip(),
                "team": p.get("team", ""),
                "position": p.get("position", ""),
                "adp_approx": i + 1,
                "source": "sleeper_trending",
            })

        df = pd.DataFrame(rows)
        df.to_csv(path, index=False)
        return df
    except Exception as e:
        print(f"  [warn] Sleeper fallback also failed: {e}")
        return pd.DataFrame()


def fetch_sleeper_projections(year: int = 2026, refresh=False) -> pd.DataFrame:
    """Sleeper season projections (if available for the year)."""
    path = CACHE / f"sleeper_proj_{year}.csv"
    if path.exists() and not refresh:
        print(f"  [cache] Sleeper {year} projections")
        return pd.read_csv(path)

    print(f"  [fetch] Sleeper {year} projections...")
    try:
        url = f"{SLEEPER_BASE}/stats/nfl/regular/{year}"
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        data = r.json()
        if data:
            df = pd.DataFrame(data).T.reset_index()
            df.columns = ["player_id"] + [c for c in df.columns[1:]]
            df.to_csv(path, index=False)
            return df
    except Exception as e:
        print(f"  [warn] Sleeper projections failed: {e}")

    return pd.DataFrame()


def get_sleeper_adp_clean(refresh=False) -> pd.DataFrame:
    """
    Returns a clean player/adp DataFrame ready to merge with our player list.
    Tries live fetch, falls back to empty DF gracefully.
    """
    try:
        adp = fetch_sleeper_adp(refresh=refresh)
        players = fetch_sleeper_players(refresh=refresh)

        if adp.empty or players.empty:
            return pd.DataFrame()

        # Normalize
        if "player_id" in adp.columns and "player_id" in players.columns:
            merged = adp.merge(
                players[["player_id", "first_name", "last_name", "position", "team"]],
                on="player_id", how="left"
            )
            merged["player"] = (
                merged.get("first_name", "").fillna("") + " " + merged.get("last_name", "").fillna("")
            ).str.strip()

            adp_col = next((c for c in adp.columns if "adp" in c.lower()), None)
            if adp_col:
                merged["adp"] = pd.to_numeric(merged[adp_col], errors="coerce")
            elif "adp_approx" in merged.columns:
                merged["adp"] = merged["adp_approx"]

            return merged[["player", "team", "position", "adp"]].dropna(subset=["player"])

    except Exception as e:
        print(f"  [warn] Sleeper ADP clean failed: {e}")

    return pd.DataFrame()
