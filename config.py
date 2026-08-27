LEAGUE = {
    "platform": "ESPN",
    "teams": 10,
    "my_pick": 9,
    "scoring": {
        "pass_td": 4,
        "pass_yd": 0.04,      # 1 pt per 25 yds
        "rush_yd": 0.1,       # 1 pt per 10 yds
        "rush_td": 6,
        "rec": 0.5,           # half PPR
        "rec_yd": 0.1,
        "rec_td": 6,
        "int": -2,
        "fumble_lost": -2,
    },
    "roster": {
        "QB": 1, "RB": 2, "WR": 2, "TE": 1, "FLEX": 1,
        "K": 1, "DEF": 1, "BENCH": 6,
    },
    "total_roster": 15,
    "rounds": 15,
}

# Replacement-level picks for VOR (starters needed across all teams)
REPLACEMENT_RANKS = {
    "QB":  LEAGUE["teams"] + 2,       # QB12 — wait on QB
    "RB":  LEAGUE["teams"] * 2 + 3,   # RB23 — scarce
    "WR":  LEAGUE["teams"] * 2 + 5,   # WR25 — deep
    "TE":  LEAGUE["teams"] + 2,       # TE12 — wait on TE
}

TRAINING_YEARS = list(range(2018, 2025))
PROJECTION_YEAR = 2026

# Draft order — slot: (manager_name, team_name)
DRAFT_ORDER = {
    1:  ("Ilan Alcalay",       "NIPS IS GOD"),
    2:  ("Jack Poppell",       "Ion run it"),
    3:  ("Ben Russell",        "LAMARMVP"),
    4:  ("Sebastian Quintero", "Jalen my P$$y Hurts"),
    5:  ("Alejandro Castro",   "Tony Montana's Militia"),
    6:  ("Connor Valdes",      "Turd Ferguson"),
    7:  ("M Mckean",           "I Chase Brown Kids"),
    8:  ("Jaime Esquenazi",    "Jaime's Scary Team"),
    9:  ("Ishan Shah",         "Ishan's Injured Team"),   # you
    10: ("Gabriel Reiter",     "Coronaville Gay Priders"),
}

MY_NAME = "Ishan Shah"


def manager_at_pick(overall_pick: int, n_teams: int = LEAGUE["teams"]) -> tuple[str, str]:
    """Return (manager_name, team_name) for any overall pick number in a snake draft."""
    round_num = (overall_pick - 1) // n_teams
    pick_in_round = (overall_pick - 1) % n_teams + 1
    slot = pick_in_round if round_num % 2 == 0 else (n_teams - pick_in_round + 1)
    return DRAFT_ORDER.get(slot, (f"Team {slot}", f"Team {slot}"))


# Your snake draft pick numbers (1-indexed overall picks)
def my_picks(n_teams: int = LEAGUE["teams"], my_slot: int = LEAGUE["my_pick"], rounds: int = LEAGUE["rounds"]):
    picks = []
    for r in range(rounds):
        if r % 2 == 0:
            picks.append(r * n_teams + my_slot)
        else:
            picks.append(r * n_teams + (n_teams - my_slot + 1))
    return picks

MY_PICKS = my_picks()
