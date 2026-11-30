"""Streamlit report: How winners and losers differ in the German Volleyball Bundesliga."""
import pandas as pd
import streamlit as st

from src.load_data import convert_rda_to_csv
from src.prepare_data import DATA, aggregate_team_stats, build_match_pairs, build_team_matches

st.set_page_config(page_title="Winners vs. Losers – Volleyball Bundesliga")


@st.cache_data
def load_data():
    """Build the analysis datasets; convert the raw data first if necessary."""
    if not (DATA / "matches.csv").exists():
        convert_rda_to_csv()
    matches = pd.read_csv(DATA / "matches.csv")
    matchstats = pd.read_csv(DATA / "matchstats.csv")
    team_stats = aggregate_team_stats(matchstats)
    team_matches = build_team_matches(matches, team_stats)
    match_pairs = build_match_pairs(team_matches)
    return team_matches, match_pairs


team_matches, match_pairs = load_data()

st.title("Winners vs. Losers in the German Volleyball Bundesliga")
st.markdown(
    "An analysis of 1,675 matches from the German Volleyball Bundesliga (2013/14 to 2018/19): "
    "which skills separate winners from losers, and is it the same for men and women?"
)
col1, col2, col3 = st.columns(3)
col1.metric("Matches", len(match_pairs))
col2.metric("Seasons", team_matches["season_id"].nunique())
col3.metric("Leagues", team_matches["league_gender"].nunique())


st.header("1. Research Question")
with st.container(border=True):
    st.markdown(
        "*How do winners and losers differ in serving, receiving, attacking, and blocking "
        "statistics within the same German volleyball match, and do these differences vary "
        "between men's and women's leagues?*"
    )


# ---------- 2. Data and Cleaning ----------
st.header("2. Data and Cleaning")
st.markdown(
    "The data comes from the R package [volleystat](https://github.com/bozhinvi/volleystat), "
    "which contains match statistics of the German men's and women's Volleyball Bundesliga "
    "from 2013/14 to 2018/19. Two tables are used: `matches` (the result of each team in each match) "
    "and `matchstats` (the statistics of each player in each match)."
)

st.subheader("Cleaning steps")
cleaning = pd.DataFrame({
    "Step": [
        "Player statistics (raw)",
        "Remove duplicate player rows",
        "Sum players to team level",
        "Join with match results (season, league, match ID, team ID)",
        "Remove matches with incomplete statistics",
        "Winner and loser side by side (one row per match)",
    ],
    "Rows": [32755, 32751, 3356, 3356, 3350, 1675],
})
cleaning["Rows"] = cleaning["Rows"].map("{:,}".format)
st.table(cleaning.set_index("Step"))
st.markdown(
    "Each match appears twice in the data, once from the perspective of each team. "
    "To keep both teams without counting a match twice, the tables were joined on four keys."
    " After every step, row counts and key uniqueness "
    "were checked with `assert` statements. Matches without player statistics (18) or with "
    "clearly incomplete statistics were removed for both teams."
)

st.subheader("Skill rates")
st.markdown(
    "Counts depend on match length (a 3:2 match has more rallies than a 3:0 match), so all skills are "
    "compared as rates."
)
rates = pd.DataFrame({
    "Skill": ["Serving", "Serving",
              "Receiving", "Receiving", "Receiving",
              "Attacking", "Attacking", "Attacking", "Attacking",
              "Blocking"],
    "Rate": ["Ace rate", "Serve error rate",
             "Positive reception rate", "Perfect reception rate", "Reception error rate",
             "Attack kill rate", "Attack error rate", "Attack blocked rate", "Attack efficiency",
             "Blocks per set"],
    "Definition": ["aces / serves", "serve errors / serves",
                   "positive receptions / receptions", "perfect receptions / receptions",
                   "reception errors / receptions",
                   "attack points / attacks", "attack errors / attacks",
                   "blocked attacks / attacks", "(points − errors − blocked) / attacks",
                   "block points / sets played"],
})
st.table(rates.set_index("Skill"))
st.header("3. Exploratory Analysis")
st.header("4. Statistical Tests")
st.header("5. Machine Learning")
st.header("6. AI Summary")
st.header("7. Conclusion")