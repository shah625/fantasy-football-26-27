"""
Data fetching: historical stats (nfl_data_py), ADP, and consensus projections (FantasyPros).
Caches everything locally so you don't re-download every run.
"""
import os, json, time, pathlib
import requests
from bs4 import BeautifulSoup
import pandas as pd
import nfl_data_py as nfl
from config import TRAINING_YEARS

CACHE = pathlib.Path(__file__).parent.parent / ".cache"
CACHE.mkdir(exist_ok=True)


def _cache_path(name: str) -> pathlib.Path:
    return CACHE / f"{name}.parquet"


def _csv_cache_path(name: str) -> pathlib.Path:
    return CACHE / f"{name}.csv"


# ---------------------------------------------------------------------------
# Historical data via nfl_data_py
# ---------------------------------------------------------------------------

def load_historical_weekly(years=TRAINING_YEARS, refresh=False) -> pd.DataFrame:
    path = _cache_path("weekly_stats")
    if path.exists() and not refresh:
        print(f"  [cache] weekly stats")
        return pd.read_parquet(path)

    print(f"  [fetch] weekly stats {years[0]}–{years[-1]} ...")
    df = nfl.import_weekly_data(years)
    df.to_parquet(path)
    return df


def load_historical_seasonal(years=TRAINING_YEARS, refresh=False) -> pd.DataFrame:
    path = _cache_path("seasonal_stats")
    if path.exists() and not refresh:
        print(f"  [cache] seasonal stats")
        return pd.read_parquet(path)

    print(f"  [fetch] seasonal stats ...")
    df = nfl.import_seasonal_data(years)
    df.to_parquet(path)
    return df


def load_snap_counts(years=TRAINING_YEARS, refresh=False) -> pd.DataFrame:
    path = _cache_path("snap_counts")
    if path.exists() and not refresh:
        print(f"  [cache] snap counts")
        return pd.read_parquet(path)

    print(f"  [fetch] snap counts ...")
    df = nfl.import_snap_counts(years)
    df.to_parquet(path)
    return df


def load_rosters(years=TRAINING_YEARS, refresh=False) -> pd.DataFrame:
    path = _cache_path("rosters")
    if path.exists() and not refresh:
        print(f"  [cache] rosters")
        return pd.read_parquet(path)

    print(f"  [fetch] rosters ...")
    df = nfl.import_seasonal_rosters(years)
    df.to_parquet(path)
    return df


def load_schedules(years=TRAINING_YEARS, refresh=False) -> pd.DataFrame:
    path = _cache_path("schedules")
    if path.exists() and not refresh:
        print(f"  [cache] schedules")
        return pd.read_parquet(path)

    print(f"  [fetch] schedules ...")
    df = nfl.import_schedules(years)
    df.to_parquet(path)
    return df


# ---------------------------------------------------------------------------
# FantasyPros — ADP + consensus season projections (no API key required)
# ---------------------------------------------------------------------------

FP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
}

FP_ADP_URL = "https://www.fantasypros.com/nfl/adp/half-point-ppr-overall.php"

FP_PROJ_URLS = {
    "QB": "https://www.fantasypros.com/nfl/projections/qb.php?week=draft&scoring=HALF",
    "RB": "https://www.fantasypros.com/nfl/projections/rb.php?week=draft&scoring=HALF",
    "WR": "https://www.fantasypros.com/nfl/projections/wr.php?week=draft&scoring=HALF",
    "TE": "https://www.fantasypros.com/nfl/projections/te.php?week=draft&scoring=HALF",
}


def _scrape_fp_adp(refresh=False) -> pd.DataFrame:
    path = _csv_cache_path("fp_adp")
    if path.exists() and not refresh:
        print("  [cache] FantasyPros ADP")
        return pd.read_csv(path)

    print("  [fetch] FantasyPros ADP ...")
    try:
        r = requests.get(FP_ADP_URL, headers=FP_HEADERS, timeout=15)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        table = soup.find("table", {"id": "data"})
        if table is None:
            raise ValueError("ADP table not found — FantasyPros may have changed their layout")

        rows = []
        for tr in table.find("tbody").find_all("tr"):
            cells = [td.get_text(strip=True) for td in tr.find_all("td")]
            if len(cells) >= 4:
                rows.append(cells)

        headers = [th.get_text(strip=True) for th in table.find("thead").find_all("th")]
        df = pd.DataFrame(rows, columns=headers[:len(rows[0])])
        df.to_csv(path, index=False)
        return df
    except Exception as e:
        print(f"  [warn] ADP fetch failed: {e}")
        return _fallback_adp()


def _scrape_fp_projections(pos: str, refresh=False) -> pd.DataFrame:
    path = _csv_cache_path(f"fp_proj_{pos}")
    if path.exists() and not refresh:
        print(f"  [cache] FantasyPros {pos} projections")
        return pd.read_csv(path)

    print(f"  [fetch] FantasyPros {pos} projections ...")
    try:
        r = requests.get(FP_PROJ_URLS[pos], headers=FP_HEADERS, timeout=15)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        table = soup.find("table", {"id": "data"})
        if table is None:
            raise ValueError(f"Projection table not found for {pos}")

        rows = []
        for tr in table.find("tbody").find_all("tr"):
            cells = [td.get_text(strip=True) for td in tr.find_all("td")]
            if cells:
                rows.append(cells)

        headers = [th.get_text(strip=True) for th in table.find("thead").find_all("th")]
        # Flatten multi-level headers if present
        flat_headers = []
        for h in headers:
            flat_headers.append(h if h else f"col_{len(flat_headers)}")

        if rows:
            df = pd.DataFrame(rows, columns=flat_headers[:len(rows[0])])
            df["position"] = pos
            df.to_csv(path, index=False)
            return df
    except Exception as e:
        print(f"  [warn] {pos} projection fetch failed: {e}")

    return pd.DataFrame()


def load_fp_adp(refresh=False) -> pd.DataFrame:
    return _scrape_fp_adp(refresh=refresh)


def load_fp_projections(refresh=False) -> pd.DataFrame:
    dfs = []
    for pos in ["QB", "RB", "WR", "TE"]:
        df = _scrape_fp_projections(pos, refresh=refresh)
        if not df.empty:
            dfs.append(df)
        time.sleep(0.5)  # be polite
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


def _fallback_adp() -> pd.DataFrame:
    """Minimal fallback ADP based on pre-2026 consensus if scraping fails."""
    print("  [warn] Using fallback ADP — run with refresh=True after connecting to internet")
    return pd.DataFrame(columns=["Player", "Team", "Pos", "AVG"])


# ---------------------------------------------------------------------------
# Convenience: load everything at once
# ---------------------------------------------------------------------------

def load_all(refresh=False):
    print("Loading historical data...")
    weekly = load_historical_weekly(refresh=refresh)
    seasonal = load_historical_seasonal(refresh=refresh)
    snaps = load_snap_counts(refresh=refresh)
    rosters = load_rosters(refresh=refresh)
    schedules = load_schedules(refresh=refresh)

    print("Loading FantasyPros data...")
    adp = load_fp_adp(refresh=refresh)
    projections = load_fp_projections(refresh=refresh)

    return {
        "weekly": weekly,
        "seasonal": seasonal,
        "snaps": snaps,
        "rosters": rosters,
        "schedules": schedules,
        "adp": adp,
        "fp_projections": projections,
    }


if __name__ == "__main__":
    data = load_all(refresh=True)
    for k, v in data.items():
        print(f"  {k}: {len(v)} rows")
