"""
Build the 2026 player universe: real ADP + real projections.
Fetches live from FantasyPros, merges, and saves to .cache/players_2026.csv
Run this before the draft: python data/build_2026_players.py
"""
import sys, pathlib, re, io, time
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import requests
import pandas as pd
import numpy as np
from bs4 import BeautifulSoup

CACHE = pathlib.Path(__file__).parent.parent / ".cache"
CACHE.mkdir(exist_ok=True)

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/124.0.0.0 Safari/537.36"}

TEAMS = set(["BUF","MIA","NE","NYJ","BAL","CIN","CLE","PIT","HOU","IND","JAX","TEN",
             "DEN","KC","LV","LAC","DAL","NYG","PHI","WAS","CHI","DET","GB","MIN",
             "ATL","CAR","NO","TB","ARI","LAR","SF","SEA"])
TEAM_PAT = re.compile(r"(" + "|".join(sorted(TEAMS, key=len, reverse=True)) + r")$")


def split_name_team(s):
    m = TEAM_PAT.search(str(s))
    if m:
        return s[:m.start()].strip(), m.group(1)
    return str(s).strip(), ""


def fetch_adp() -> pd.DataFrame:
    print("  Fetching ADP...")
    r = requests.get(
        "https://partners.fantasypros.com/api/v1/consensus-rankings.php"
        "?sport=NFL&year=2026&week=0&id=225&position=ALL&type=ST&scoring=HALF&filters=&export=csv",
        headers=HEADERS, timeout=15
    )
    lines = r.text.split("\n")
    rows = []
    for l in lines:
        parts = l.strip().split(",")
        if parts and parts[0].strip().isdigit():
            rows.append(parts)
    df = pd.DataFrame(rows, columns=["adp", "player", "team", "position", "x", "y"][:max(len(r) for r in rows)])
    df = df[["adp", "player", "team", "position"]].copy()
    df["adp"] = pd.to_numeric(df["adp"], errors="coerce")
    df["player"] = df["player"].str.strip()
    df["position"] = df["position"].str.strip().str.upper()
    df = df[df["position"].isin(["QB","RB","WR","TE"])].copy()
    print(f"    {len(df)} players with ADP")
    return df.sort_values("adp").reset_index(drop=True)


def fetch_projections(pos: str) -> pd.DataFrame:
    url = f"https://www.fantasypros.com/nfl/projections/{pos.lower()}.php?week=draft&scoring=HALF"
    r = requests.get(url, headers=HEADERS, timeout=15)
    soup = BeautifulSoup(r.text, "html.parser")
    table = soup.find("table", {"id": "data"})
    if not table:
        return pd.DataFrame()
    rows = []
    for tr in table.find("tbody").find_all("tr"):
        tds = tr.find_all("td")
        if not tds:
            continue
        vals = [td.get_text(strip=True) for td in tds]
        name, team = split_name_team(vals[0])
        fpts = vals[-1]
        rows.append({"player": name, "team": team, "position": pos.upper(), "projection": fpts})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["projection"] = pd.to_numeric(df["projection"].str.replace(",", ""), errors="coerce")
    return df[df["projection"].notna() & (df["projection"] > 0)].copy()


def interpolate_projections(adp_df: pd.DataFrame, proj_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge real projections onto ADP list. For players with ADP but no projection,
    interpolate using a power-law decay curve fit to the known projection points.
    """
    # Normalize player names for fuzzy matching
    def norm(s):
        return str(s).lower().strip().replace(".", "").replace("'", "").replace("-", " ").replace(" jr", "").replace(" sr", "").replace(" iii", "").replace(" ii", "").strip()

    proj_df = proj_df.copy()
    proj_df["norm"] = proj_df["player"].apply(norm)
    adp_df = adp_df.copy()
    adp_df["norm"] = adp_df["player"].apply(norm)

    merged = adp_df.merge(proj_df[["norm", "projection"]], on="norm", how="left")

    # For each position, fit a curve and fill in missing projections
    for pos in ["QB", "RB", "WR", "TE"]:
        mask = merged["position"] == pos
        pos_df = merged[mask].copy().reset_index()
        pos_df["pos_rank"] = range(1, len(pos_df) + 1)

        known = pos_df[pos_df["projection"].notna()]
        if len(known) < 3:
            # Just linear decay if not enough anchors
            top_val = known["projection"].max() if not known.empty else 200
            pos_df.loc[pos_df["projection"].isna(), "projection"] = np.maximum(
                top_val - pos_df.loc[pos_df["projection"].isna(), "pos_rank"] * 8, 30
            )
        else:
            # Fit power law: pts = a * rank^b
            from scipy.optimize import curve_fit
            def power_law(x, a, b):
                return a * np.power(x, b)
            try:
                popt, _ = curve_fit(
                    power_law,
                    known["pos_rank"].values,
                    known["projection"].values,
                    p0=[400, -0.3], maxfev=2000
                )
                missing = pos_df["projection"].isna()
                pos_df.loc[missing, "projection"] = np.maximum(
                    power_law(pos_df.loc[missing, "pos_rank"].values, *popt), 20
                )
            except Exception:
                # Fallback linear
                top = known["projection"].max()
                slope = (known["projection"].max() - known["projection"].min()) / max(known["pos_rank"].max() - 1, 1)
                missing = pos_df["projection"].isna()
                pos_df.loc[missing, "projection"] = np.maximum(
                    top - pos_df.loc[missing, "pos_rank"] * slope, 20
                )

        merged.loc[mask, "projection"] = pos_df["projection"].values

    merged["projection"] = merged["projection"].round(1)
    merged["proj_std"] = (merged["projection"] * 0.18).round(1)  # ~18% std is typical
    return merged.drop(columns=["norm"], errors="ignore")


def build_and_save() -> pd.DataFrame:
    print("\n[build_2026_players] Fetching live 2026 data...\n")

    adp = fetch_adp()

    all_proj = []
    for pos in ["QB", "RB", "WR", "TE"]:
        print(f"  Fetching {pos} projections...")
        df = fetch_projections(pos)
        print(f"    {len(df)} players projected")
        all_proj.append(df)
        time.sleep(0.4)

    proj = pd.concat(all_proj, ignore_index=True) if all_proj else pd.DataFrame()

    print("\n  Merging and interpolating...")
    players = interpolate_projections(adp, proj)

    # Only keep top ~200 (realistic draft pool)
    players = players[players["adp"] <= 250].copy()

    players.to_csv(CACHE / "players_2026.csv", index=False)
    print(f"  Saved {len(players)} players to .cache/players_2026.csv\n")

    return players


def load_2026_players() -> pd.DataFrame:
    path = CACHE / "players_2026.csv"
    if path.exists():
        return pd.read_csv(path)
    return build_and_save()


if __name__ == "__main__":
    players = build_and_save()

    print("=" * 65)
    print("TOP 60 PLAYERS — 2026 HALF PPR ADP")
    print("=" * 65)
    print(players.head(60)[["adp","player","team","position","projection"]].to_string(index=False))

    print("\nPOSITION BREAKDOWN:")
    for pos in ["QB","RB","WR","TE"]:
        sub = players[players["position"] == pos]
        print(f"  {pos}: {len(sub)} players  | top proj: {sub['projection'].max():.0f}  | ADP range: {sub['adp'].min():.0f}–{sub['adp'].max():.0f}")
