"""
Interactive draft board CLI.
Run this on draft day: python draft/assistant.py

Features:
  - Tracks all picks (yours and others)
  - Shows best available by VOR + positional need
  - Gives a pick recommendation with urgency signal
  - Filterable by position
  - Highlights your upcoming picks
  - Blends our model projections with FantasyPros consensus
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.columns import Columns
from rich.text import Text
from rich.prompt import Prompt
from rich import box

from config import LEAGUE, MY_PICKS, DRAFT_ORDER, MY_NAME, manager_at_pick
from draft.vor import compute_vor, get_best_available, get_position_available, pick_recommendation

console = Console()
N_TEAMS = LEAGUE["teams"]
MY_SLOT = LEAGUE["my_pick"]


def load_players() -> pd.DataFrame:
    """Load merged projection + ADP data, compute VOR, attach star grades."""
    from data.fetch import load_fp_adp, load_fp_projections
    from data.sleeper import get_sleeper_adp_clean
    from models.projector import load_all_projectors
    from models.star_criteria import load_all_star_predictors
    from features.engineer import FEATURE_COLS

    console.print("[bold cyan]Loading player data...[/]")

    # FantasyPros projections (primary)
    adp_df = load_fp_adp()
    proj_df = load_fp_projections()

    # Sleeper ADP as backup/supplement
    sleeper_adp = get_sleeper_adp_clean()
    if not sleeper_adp.empty:
        console.print(f"[green]  Sleeper ADP loaded: {len(sleeper_adp)} players[/]")
        if adp_df.empty:
            adp_df = sleeper_adp.rename(columns={"adp": "AVG"})

    # Try real 2026 data first (from build_2026_players.py)
    real_path = pathlib.Path(__file__).parent.parent / ".cache" / "players_2026.csv"
    if real_path.exists():
        console.print("[green]  Real 2026 player data loaded[/]")
        players = pd.read_csv(real_path)
        if "proj_std" not in players.columns:
            players["proj_std"] = players["projection"] * 0.18
    else:
        console.print("[yellow]  Real data not found — run: python3 data/build_2026_players.py[/]")
        players = _build_player_list(adp_df, proj_df)

    # Try blending with our trained model projections
    projectors = load_all_projectors()
    if projectors:
        console.print(f"[green]  Model projectors loaded: {list(projectors.keys())}[/]")
        players = _blend_model_projections(players, projectors)
    else:
        console.print("[yellow]  No trained models found — using consensus projections only[/]")
        console.print("[yellow]  Run: python run_pipeline.py to train models first[/]")

    # Attach star grades (mattgilgo approach)
    star_preds = load_all_star_predictors()
    if star_preds:
        console.print(f"[green]  Star predictors loaded: {list(star_preds.keys())}[/]")
        players = _attach_star_grades(players, star_preds)
    else:
        players["elite_prob"] = 0.0
        players["bust_prob"] = 0.0
        players["star_grade"] = "?"

    players = compute_vor(players)
    return players


def _blend_model_projections(players: pd.DataFrame, projectors: dict) -> pd.DataFrame:
    """
    Where we have trained models, blend 50/50 with consensus projection.
    Our model adds signal on top of the market consensus.
    """
    import numpy as np
    for pos, proj in projectors.items():
        mask = players["position"] == pos
        if mask.sum() == 0:
            continue
        pos_players = players[mask].copy()
        # Build a minimal feature row — use what we have (projection as proxy features)
        # Full feature blending happens post-pipeline; here we use projection as a signal check
        X_proxy = pd.DataFrame({
            "projection": pos_players["projection"].fillna(0),
            "adp": pos_players.get("adp", pd.Series(dtype=float)).fillna(100),
        })
        # Extend with any overlapping feature cols
        for col in proj.feature_cols:
            if col not in X_proxy.columns:
                X_proxy[col] = np.nan

        try:
            model_pts = proj.predict(X_proxy)
            # Blend: weight model 30%, consensus 70% (consensus is more current for in-season ADP)
            blended = 0.7 * pos_players["projection"].fillna(0) + 0.3 * model_pts
            players.loc[mask, "projection"] = np.clip(blended, 0, None)
            players.loc[mask, "model_proj"] = model_pts
        except Exception:
            pass

    return players


def _attach_star_grades(players: pd.DataFrame, star_preds: dict) -> pd.DataFrame:
    """Add elite_prob, bust_prob, star_grade columns from star criteria models."""
    players["elite_prob"] = 0.0
    players["bust_prob"] = 0.0
    players["star_grade"] = "?"

    for pos, sp in star_preds.items():
        mask = players["position"] == pos
        if mask.sum() == 0:
            continue
        pos_p = players[mask].copy()
        X_proxy = pd.DataFrame({"projection": pos_p["projection"].fillna(0)})
        for col in sp.feature_cols:
            if col not in X_proxy.columns:
                X_proxy[col] = 0.0
        try:
            grades = sp.predict_proba(X_proxy)
            players.loc[mask, "elite_prob"] = grades["elite_prob"].values
            players.loc[mask, "bust_prob"] = grades["bust_prob"].values
            players.loc[mask, "star_grade"] = grades["star_grade"].values
        except Exception:
            pass

    return players


def _build_player_list(adp_df: pd.DataFrame, proj_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge ADP + projections into a unified player list.
    Falls back to a reasonable hand-crafted list if scraping failed.
    """
    if adp_df.empty or proj_df.empty:
        console.print("[yellow]  FantasyPros data unavailable — using placeholder data[/]")
        console.print("[yellow]  Tip: run 'python data/fetch.py' to refresh data[/]")
        return _placeholder_players()

    # Parse ADP
    adp_clean = _parse_adp(adp_df)

    # Parse projections
    proj_clean = _parse_projections(proj_df)

    if adp_clean.empty and proj_clean.empty:
        return _placeholder_players()

    # Merge on player name (fuzzy ok for now, use exact)
    if not adp_clean.empty and not proj_clean.empty:
        merged = proj_clean.merge(
            adp_clean[["player", "adp"]],
            on="player",
            how="left"
        )
    elif not proj_clean.empty:
        merged = proj_clean
        merged["adp"] = range(1, len(merged) + 1)
    else:
        merged = adp_clean
        merged["projection"] = 150.0

    merged["adp"] = pd.to_numeric(merged.get("adp", pd.Series(dtype=float)), errors="coerce")
    merged = merged.sort_values("adp").reset_index(drop=True)
    if "adp" not in merged.columns or merged["adp"].isna().all():
        merged["adp"] = range(1, len(merged) + 1)

    return merged


def _parse_adp(df: pd.DataFrame) -> pd.DataFrame:
    """Extract player name, team, position, ADP from FantasyPros ADP table."""
    try:
        player_col = next((c for c in df.columns if "player" in c.lower()), df.columns[0])
        adp_col = next((c for c in df.columns if "avg" in c.lower() or "adp" in c.lower()), None)
        pos_col = next((c for c in df.columns if "pos" in c.lower()), None)

        out = pd.DataFrame()
        out["player"] = df[player_col].str.replace(r"\s*\(.*?\)", "", regex=True).str.strip()
        out["adp"] = pd.to_numeric(df[adp_col], errors="coerce") if adp_col else np.nan
        out["position"] = df[pos_col].str.upper().str.strip() if pos_col else "UNK"
        out["team"] = ""

        # Extract team from player string if embedded e.g. "CMC (SF - RB)"
        team_pos = df[player_col].str.extract(r"\((\w{2,3})\s*-\s*(\w{1,2})\)")
        if not team_pos.empty:
            out["team"] = team_pos[0].fillna("")
            if pos_col is None:
                out["position"] = team_pos[1].str.upper().fillna("UNK")

        return out[out["player"].notna() & (out["player"] != "")].reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def _parse_projections(df: pd.DataFrame) -> pd.DataFrame:
    """Extract player, team, position, projected points from FantasyPros projection table."""
    try:
        player_col = next((c for c in df.columns if "player" in c.lower()), df.columns[0])
        pts_col = next(
            (c for c in df.columns if any(x in c.lower() for x in ["fpts", "pts", "fantasy"])),
            None
        )
        pos_col = "position" if "position" in df.columns else None

        out = pd.DataFrame()
        out["player"] = df[player_col].str.replace(r"\s*\(.*?\)", "", regex=True).str.strip()
        out["projection"] = pd.to_numeric(df[pts_col], errors="coerce") if pts_col else np.nan
        out["position"] = df[pos_col].str.upper() if pos_col else "UNK"
        out["team"] = ""
        out["proj_std"] = 0.0

        return out[out["player"].notna() & out["projection"].notna()].reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def _placeholder_players() -> pd.DataFrame:
    """
    Hand-crafted 2026 consensus top players for when scraping is offline.
    Based on pre-2026 ADP consensus. Run fetch.py to get live data.
    """
    players = [
        # RBs
        {"player": "Christian McCaffrey", "team": "SF", "position": "RB", "projection": 380, "adp": 1.0},
        {"player": "Bijan Robinson", "team": "ATL", "position": "RB", "projection": 340, "adp": 2.0},
        {"player": "Jahmyr Gibbs", "team": "DET", "position": "RB", "projection": 330, "adp": 3.0},
        {"player": "De'Von Achane", "team": "MIA", "position": "RB", "projection": 310, "adp": 5.0},
        {"player": "Breece Hall", "team": "NYJ", "position": "RB", "projection": 295, "adp": 8.0},
        {"player": "Kyren Williams", "team": "LAR", "position": "RB", "projection": 285, "adp": 9.0},
        {"player": "Jonathan Taylor", "team": "IND", "position": "RB", "projection": 280, "adp": 10.0},
        {"player": "Saquon Barkley", "team": "PHI", "position": "RB", "projection": 275, "adp": 12.0},
        {"player": "Tony Pollard", "team": "TEN", "position": "RB", "projection": 240, "adp": 20.0},
        {"player": "Derrick Henry", "team": "BAL", "position": "RB", "projection": 230, "adp": 22.0},
        {"player": "James Cook", "team": "BUF", "position": "RB", "projection": 250, "adp": 18.0},
        {"player": "David Montgomery", "team": "DET", "position": "RB", "projection": 220, "adp": 35.0},
        {"player": "Rhamondre Stevenson", "team": "NE", "position": "RB", "projection": 200, "adp": 40.0},
        {"player": "Rachaad White", "team": "TB", "position": "RB", "projection": 195, "adp": 45.0},
        {"player": "Isiah Pacheco", "team": "KC", "position": "RB", "projection": 210, "adp": 30.0},
        {"player": "Aaron Jones", "team": "MIN", "position": "RB", "projection": 190, "adp": 55.0},
        {"player": "Zack Moss", "team": "CIN", "position": "RB", "projection": 180, "adp": 65.0},
        # WRs
        {"player": "CeeDee Lamb", "team": "DAL", "position": "WR", "projection": 340, "adp": 4.0},
        {"player": "Tyreek Hill", "team": "MIA", "position": "WR", "projection": 310, "adp": 6.0},
        {"player": "Puka Nacua", "team": "LAR", "position": "WR", "projection": 290, "adp": 7.0},
        {"player": "Amon-Ra St. Brown", "team": "DET", "position": "WR", "projection": 290, "adp": 11.0},
        {"player": "Justin Jefferson", "team": "MIN", "position": "WR", "projection": 295, "adp": 13.0},
        {"player": "Ja'Marr Chase", "team": "CIN", "position": "WR", "projection": 300, "adp": 14.0},
        {"player": "Davante Adams", "team": "LV", "position": "WR", "projection": 260, "adp": 19.0},
        {"player": "Stefon Diggs", "team": "HOU", "position": "WR", "projection": 240, "adp": 25.0},
        {"player": "Mike Evans", "team": "TB", "position": "WR", "projection": 235, "adp": 27.0},
        {"player": "Brandon Aiyuk", "team": "SF", "position": "WR", "projection": 245, "adp": 23.0},
        {"player": "Chris Olave", "team": "NO", "position": "WR", "projection": 230, "adp": 28.0},
        {"player": "DeVonta Smith", "team": "PHI", "position": "WR", "projection": 225, "adp": 32.0},
        {"player": "Keenan Allen", "team": "CHI", "position": "WR", "projection": 215, "adp": 38.0},
        {"player": "DJ Moore", "team": "CHI", "position": "WR", "projection": 220, "adp": 36.0},
        {"player": "Tee Higgins", "team": "CIN", "position": "WR", "projection": 210, "adp": 42.0},
        {"player": "Courtland Sutton", "team": "DEN", "position": "WR", "projection": 200, "adp": 50.0},
        {"player": "Jaylen Waddle", "team": "MIA", "position": "WR", "projection": 200, "adp": 48.0},
        # QBs
        {"player": "Lamar Jackson", "team": "BAL", "position": "QB", "projection": 420, "adp": 15.0},
        {"player": "Josh Allen", "team": "BUF", "position": "QB", "projection": 410, "adp": 16.0},
        {"player": "Patrick Mahomes", "team": "KC", "position": "QB", "projection": 390, "adp": 21.0},
        {"player": "Jalen Hurts", "team": "PHI", "position": "QB", "projection": 385, "adp": 24.0},
        {"player": "Dak Prescott", "team": "DAL", "position": "QB", "projection": 340, "adp": 50.0},
        {"player": "Tua Tagovailoa", "team": "MIA", "position": "QB", "projection": 330, "adp": 55.0},
        {"player": "Anthony Richardson", "team": "IND", "position": "QB", "projection": 340, "adp": 52.0},
        {"player": "Jordan Love", "team": "GB", "position": "QB", "projection": 345, "adp": 48.0},
        # TEs
        {"player": "Sam LaPorta", "team": "DET", "position": "TE", "projection": 200, "adp": 17.0},
        {"player": "Travis Kelce", "team": "KC", "position": "TE", "projection": 210, "adp": 26.0},
        {"player": "Trey McBride", "team": "ARI", "position": "TE", "projection": 195, "adp": 29.0},
        {"player": "Mark Andrews", "team": "BAL", "position": "TE", "projection": 185, "adp": 33.0},
        {"player": "Dallas Goedert", "team": "PHI", "position": "TE", "projection": 175, "adp": 41.0},
        {"player": "Evan Engram", "team": "JAX", "position": "TE", "projection": 165, "adp": 52.0},
        {"player": "Cole Kmet", "team": "CHI", "position": "TE", "projection": 155, "adp": 65.0},
        {"player": "Pat Freiermuth", "team": "PIT", "position": "TE", "projection": 145, "adp": 75.0},
    ]
    df = pd.DataFrame(players)
    df["proj_std"] = df["projection"] * 0.15
    return df


class DraftBoard:
    def __init__(self, players: pd.DataFrame):
        self.players = players
        self.drafted: set[str] = set()
        self.my_roster: list[dict] = []
        self.pick_number = 1
        self.pick_log: list[dict] = []

    def _current_round(self) -> int:
        return (self.pick_number - 1) // N_TEAMS + 1

    def _is_my_pick(self) -> bool:
        return self.pick_number in MY_PICKS

    def _next_my_pick(self) -> int | None:
        future = [p for p in MY_PICKS if p > self.pick_number]
        return future[0] if future else None

    def display_board(self, position_filter: str | None = None):
        avail = self.players[~self.players["player"].isin(self.drafted)].copy()
        if position_filter:
            avail = avail[avail["position"] == position_filter.upper()]

        round_num = self._current_round()
        is_mine = self._is_my_pick()
        cur_manager, cur_team = manager_at_pick(self.pick_number)

        header = f"[bold]Pick {self.pick_number}  |  Round {round_num}  |  "
        if is_mine:
            header += "[bold green]YOUR PICK — Ishan Shah[/bold green][/bold]"
        else:
            header += f"[yellow]{cur_manager}[/yellow] ({cur_team})[/bold]"

        console.print(Panel(header, expand=False))

        # Best available table
        table = Table(
            title="Best Available",
            box=box.ROUNDED,
            show_lines=False,
            header_style="bold magenta",
        )
        table.add_column("#", style="dim", width=4)
        table.add_column("Player", min_width=22)
        table.add_column("Pos", width=5)
        table.add_column("Team", width=6)
        table.add_column("Proj", width=7, justify="right")
        table.add_column("VOR", width=7, justify="right")
        table.add_column("ADP", width=6, justify="right")
        table.add_column("Score", width=7, justify="right")
        table.add_column("★", width=5, justify="center")   # star grade
        table.add_column("Elite%", width=7, justify="right")

        for i, row in avail.head(20).iterrows():
            pos_style = {
                "QB": "bold yellow", "RB": "bold green",
                "WR": "bold cyan", "TE": "bold magenta"
            }.get(str(row.get("position", "")), "white")

            vor_val = row.get("vor", 0)
            vor_str = f"+{vor_val:.0f}" if vor_val >= 0 else f"{vor_val:.0f}"
            vor_style = "green" if vor_val > 20 else "yellow" if vor_val > 0 else "red"

            adp = row.get("adp", "?")
            adp_str = f"{adp:.1f}" if isinstance(adp, float) and not pd.isna(adp) else str(adp)

            # Star grade styling
            sg = str(row.get("star_grade", "?"))
            sg_style = {"S": "bold bright_green", "A": "bold green", "B": "yellow",
                        "C": "dim", "D": "dim red"}.get(sg, "dim")

            elite_pct = row.get("elite_prob", 0)
            elite_str = f"{elite_pct*100:.0f}%" if elite_pct > 0 else "—"
            elite_style = "green" if elite_pct >= 0.5 else "yellow" if elite_pct >= 0.25 else "dim"

            rank = list(avail.index).index(i) + 1
            table.add_row(
                str(rank),
                f"[{pos_style}]{row['player']}[/]",
                f"[{pos_style}]{row.get('position', '?')}[/]",
                str(row.get("team", "")),
                f"{row.get('projection', 0):.0f}",
                f"[{vor_style}]{vor_str}[/]",
                adp_str,
                f"{row.get('value_score', 0):.0f}",
                f"[{sg_style}]{sg}[/]",
                f"[{elite_style}]{elite_str}[/]",
            )

        console.print(table)

    def display_my_roster(self):
        if not self.my_roster:
            console.print("[dim]Your roster is empty[/]")
            return

        table = Table(title="My Roster", box=box.SIMPLE, header_style="bold blue")
        table.add_column("Round", width=7)
        table.add_column("Player", min_width=22)
        table.add_column("Pos", width=5)
        table.add_column("Team", width=6)
        table.add_column("Proj", width=7, justify="right")

        for p in self.my_roster:
            table.add_row(
                str(p.get("round", "?")),
                p["player"], p.get("position", "?"),
                p.get("team", ""),
                f"{p.get('projection', 0):.0f}",
            )

        console.print(table)

    def display_recommendation(self):
        rec = pick_recommendation(
            self.players, self.drafted, self.my_roster, self.pick_number
        )
        style = "bold green" if rec.get("urgency") == "high" else "bold yellow"
        urgency_tag = "🔥 GRAB NOW" if rec.get("urgency") == "high" else "✓ Good value"

        # Grab star info for recommended player
        rec_row = self.players[self.players["player"] == rec.get("recommendation", "")]
        star_grade = rec_row["star_grade"].iloc[0] if not rec_row.empty and "star_grade" in rec_row else "?"
        elite_pct = rec_row["elite_prob"].iloc[0] if not rec_row.empty and "elite_prob" in rec_row else 0
        star_tag = f"★{star_grade}  Elite: {elite_pct*100:.0f}%"

        lines = [
            f"[{style}]→ {rec['recommendation']}[/]  [{rec.get('position','')}  {rec.get('team','')}]",
            f"   Proj: {rec.get('projection',0):.0f} pts  |  VOR: +{rec.get('vor',0):.0f}  |  Score: {rec.get('value_score',0):.0f}  |  {urgency_tag}",
            f"   {star_tag}  |  {rec.get('reason', '')}",
        ]
        next_pick = self._next_my_pick()
        if next_pick:
            lines.append(f"   Your next pick: #{next_pick} ({next_pick - self.pick_number} picks away)")

        console.print(Panel("\n".join(lines), title="[bold]My Recommendation[/bold]", border_style=style))

    def record_pick(self, player_name: str, is_mine: bool = False):
        match = self.players[
            self.players["player"].str.lower().str.strip() == player_name.lower().strip()
        ]
        if match.empty:
            # Fuzzy: partial match
            match = self.players[
                self.players["player"].str.lower().str.contains(player_name.lower(), na=False)
            ]

        if match.empty:
            console.print(f"[red]Player '{player_name}' not found — check spelling[/]")
            return False

        player = match.iloc[0]
        drafter_name, drafter_team = manager_at_pick(self.pick_number)
        self.drafted.add(player["player"])
        self.pick_log.append({
            "pick": self.pick_number,
            "round": self._current_round(),
            "player": player["player"],
            "position": player.get("position", "?"),
            "nfl_team": player.get("team", ""),
            "drafted_by": drafter_name,
            "fantasy_team": drafter_team,
            "mine": is_mine,
        })

        if is_mine:
            self.my_roster.append({
                "player": player["player"],
                "position": player.get("position", "?"),
                "team": player.get("team", ""),
                "projection": player.get("projection", 0),
                "round": self._current_round(),
            })
            console.print(f"[bold green]✓ Drafted: {player['player']} ({player.get('position','?')})[/]")
        else:
            console.print(f"[dim]  Pick {self.pick_number}: {player['player']} ({player.get('position','?')}) → {drafter_name}[/]")

        self.pick_number += 1
        return True

    def run(self):
        console.print(Panel(
            f"[bold cyan]Fantasy Football Draft Assistant 2026[/bold cyan]\n"
            f"League: {N_TEAMS} teams  |  Scoring: Half PPR  |  Manager: [bold]{MY_NAME}[/bold]  |  Slot: [bold]#{MY_SLOT}[/bold]\n"
            f"Your picks: {', '.join(str(p) for p in MY_PICKS[:8])}...\n"
            f"Draft order: {' → '.join(name for name, _ in [DRAFT_ORDER[s] for s in sorted(DRAFT_ORDER)])}",
            border_style="cyan"
        ))

        console.print("\n[bold]Commands:[/]")
        console.print("  [cyan]b[/]              → Show best available")
        console.print("  [cyan]b QB/RB/WR/TE[/]  → Filter by position")
        console.print("  [cyan]r[/]              → Show my roster")
        console.print("  [cyan]rec[/]            → Get pick recommendation")
        console.print("  [cyan]d <name>[/]       → Record someone else's pick")
        console.print("  [cyan]m <name>[/]       → Record MY pick")
        console.print("  [cyan]skip[/]           → Skip a pick (unknown player)")
        console.print("  [cyan]q[/]              → Quit\n")

        while True:
            is_mine = self._is_my_pick()
            round_num = self._current_round()
            cur_manager, _ = manager_at_pick(self.pick_number)

            if is_mine:
                prompt_label = "[bold green]YOUR PICK[/]"
            else:
                prompt_label = f"[yellow]{cur_manager}[/]  [dim]Pick {self.pick_number}[/dim]"
            cmd = Prompt.ask(f"\n{prompt_label} [dim](Round {round_num})[/dim]").strip()

            if not cmd:
                continue

            parts = cmd.split(None, 1)
            action = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if action == "q":
                console.print("[dim]Draft complete. Good luck![/]")
                self._save_results()
                break

            elif action in ("b", "board"):
                pos_filter = arg.upper() if arg in ("QB", "RB", "WR", "TE") else None
                if is_mine:
                    self.display_recommendation()
                self.display_board(position_filter=pos_filter)

            elif action == "r":
                self.display_my_roster()

            elif action == "rec":
                self.display_recommendation()

            elif action == "d":
                if not arg:
                    console.print("[red]Usage: d <player name>[/]")
                else:
                    self.record_pick(arg, is_mine=False)

            elif action == "m":
                if not arg:
                    console.print("[red]Usage: m <player name>[/]")
                else:
                    self.record_pick(arg, is_mine=True)

            elif action == "skip":
                self.pick_number += 1
                console.print(f"[dim]Skipped pick {self.pick_number - 1}[/]")

            else:
                console.print("[red]Unknown command. Type 'b' to see board, 'rec' for recommendation.[/]")

    def _save_results(self):
        import json, pathlib
        out = pathlib.Path(__file__).parent.parent / "draft_results.json"
        data = {
            "my_roster": self.my_roster,
            "all_picks": self.pick_log,
        }
        with open(out, "w") as f:
            json.dump(data, f, indent=2)
        console.print(f"[dim]Draft saved → {out}[/]")


def main():
    players = load_players()
    board = DraftBoard(players)
    board.run()


if __name__ == "__main__":
    main()
