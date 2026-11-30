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
    
st.header("2. Data and Cleaning")
st.header("3. Exploratory Analysis")
st.header("4. Statistical Tests")
st.header("5. Machine Learning")
st.header("6. AI Summary")
st.header("7. Conclusion")