"""Build the analysis datasets (team level and winner-loser pairs) from the processed CSV files."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

MATCH_KEYS = ["season_id", "league_gender", "match_id"]
TEAM_KEYS = MATCH_KEYS + ["team_id"]
PLAYER_KEYS = TEAM_KEYS + ["player_id"]

COUNT_COLS = [
    "serv_tot",
    "serv_err",
    "serv_pt",
    "rec_tot",
    "rec_err",
    "rec_pos_n",
    "rec_per_n",
    "att_tot",
    "att_err",
    "att_blo",
    "att_pt",
    "blo_pt",
]

RATE_COLS = [
    "ace_rate",
    "serve_error_rate",
    "positive_reception_rate",
    "perfect_reception_rate",
    "reception_error_rate",
    "attack_kill_rate",
    "attack_error_rate",
    "attack_blocked_rate",
    "attack_efficiency",
    "blocks_per_set",
]


def aggregate_team_stats(matchstats):
    """Remove duplicate player rows and sum player statistics to one row per team and match."""
    matchstats = matchstats.drop_duplicates(subset=PLAYER_KEYS)
    assert matchstats.duplicated(PLAYER_KEYS).sum() == 0

    matchstats = matchstats.drop(columns=["vote"])
    matchstats["rec_pos_n"] = (matchstats["rec_tot"] * matchstats["rec_pos"] / 100).round()
    matchstats["rec_per_n"] = (matchstats["rec_tot"] * matchstats["rec_per"] / 100).round()

    team_stats = matchstats.groupby(TEAM_KEYS)[COUNT_COLS].sum().reset_index()
    assert len(team_stats) == 3356
    assert team_stats.duplicated(TEAM_KEYS).sum() == 0
    return team_stats


def build_team_matches(matches, team_stats):
    """Join team stats with match results, remove incomplete matches and compute skill rates."""
    matches = matches.copy()
    matches["win"] = (matches["set_won"] == 3).astype(int)
    matches["n_sets"] = matches.groupby(MATCH_KEYS)["set_won"].transform("sum")
    matches = matches[TEAM_KEYS + ["team_name", "match", "competition_stage", "win", "n_sets"]]

    team_matches = matches.merge(team_stats, on=TEAM_KEYS, how="inner", validate="one_to_one")
    assert len(team_matches) == 3356
    assert team_matches.groupby(MATCH_KEYS).size().eq(2).all()
    assert team_matches.groupby(MATCH_KEYS)["win"].sum().eq(1).all()

    too_few_attacks = team_matches["att_tot"] / team_matches["n_sets"] < 10
    bad_matches = team_matches.loc[too_few_attacks, MATCH_KEYS].drop_duplicates()
    team_matches = team_matches.merge(bad_matches, on=MATCH_KEYS, how="left", indicator=True)
    team_matches = team_matches[team_matches["_merge"] == "left_only"].drop(columns="_merge")
    assert len(team_matches) == 3350
    assert team_matches.groupby(MATCH_KEYS).size().eq(2).all()

    tm = team_matches
    tm["ace_rate"] = tm["serv_pt"] / tm["serv_tot"]
    tm["serve_error_rate"] = tm["serv_err"] / tm["serv_tot"]
    tm["positive_reception_rate"] = tm["rec_pos_n"] / tm["rec_tot"]
    tm["perfect_reception_rate"] = tm["rec_per_n"] / tm["rec_tot"]
    tm["reception_error_rate"] = tm["rec_err"] / tm["rec_tot"]
    tm["attack_kill_rate"] = tm["att_pt"] / tm["att_tot"]
    tm["attack_error_rate"] = tm["att_err"] / tm["att_tot"]
    tm["attack_blocked_rate"] = tm["att_blo"] / tm["att_tot"]
    tm["attack_efficiency"] = (tm["att_pt"] - tm["att_err"] - tm["att_blo"]) / tm["att_tot"]
    tm["blocks_per_set"] = tm["blo_pt"] / tm["n_sets"]
    assert tm[RATE_COLS].notna().all().all()
    return tm


def build_match_pairs(team_matches):
    """Put the winner and loser of each match side by side and compute their differences."""
    winners = team_matches[team_matches["win"] == 1]
    losers = team_matches[team_matches["win"] == 0]

    winners = winners[MATCH_KEYS + ["competition_stage", "n_sets", "team_name", "match"] + RATE_COLS]
    losers = losers[MATCH_KEYS + ["team_name", "match"] + RATE_COLS]

    match_pairs = winners.merge(losers, on=MATCH_KEYS, suffixes=("_w", "_l"), validate="one_to_one")
    assert len(match_pairs) == 1675
    assert match_pairs.duplicated(MATCH_KEYS).sum() == 0

    for col in RATE_COLS:
        match_pairs[col + "_diff"] = match_pairs[col + "_w"] - match_pairs[col + "_l"]
    return match_pairs


def main():
    matches = pd.read_csv(DATA / "matches.csv")
    matchstats = pd.read_csv(DATA / "matchstats.csv")

    team_stats = aggregate_team_stats(matchstats)
    team_matches = build_team_matches(matches, team_stats)
    match_pairs = build_match_pairs(team_matches)

    team_matches.to_csv(DATA / "team_matches.csv", index=False)
    match_pairs.to_csv(DATA / "match_pairs.csv", index=False)
    print(f"Saved {len(team_matches)} team rows and {len(match_pairs)} matches.")


if __name__ == "__main__":
    main()
