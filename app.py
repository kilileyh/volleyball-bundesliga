"""Streamlit report: How winners and losers differ in the German Volleyball Bundesliga."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import ConfusionMatrixDisplay

from src.analysis import league_comparison, paired_tests
from src.llm import build_facts, generate_summary
from src.load_data import convert_rda_to_csv
from src.model import compare_models, holdout_confusion_matrix, league_coefficients
from src.prepare_data import DATA, RATE_COLS, aggregate_team_stats, build_match_pairs, build_team_matches

st.set_page_config(page_title="Winners vs. Losers – Volleyball Bundesliga")

LABELS = {
    "ace_rate": "Ace rate",
    "serve_error_rate": "Serve error rate",
    "positive_reception_rate": "Positive reception",
    "perfect_reception_rate": "Perfect reception",
    "reception_error_rate": "Reception error rate",
    "attack_kill_rate": "Attack kill rate",
    "attack_error_rate": "Attack error rate",
    "attack_blocked_rate": "Attack blocked rate",
    "attack_efficiency": "Attack efficiency",
    "blocks_per_set": "Blocks per set",
}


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
    team_matches["result"] = team_matches["win"].map({1: "Winner", 0: "Loser"})
    return team_matches, match_pairs


team_matches, match_pairs = load_data()


@st.cache_data
def run_tests(match_pairs):
    """Paired tests (winners vs. losers) and league comparison (men vs. women)."""
    return paired_tests(match_pairs), league_comparison(match_pairs)


tests, comparison = run_tests(match_pairs)


@st.cache_data
def run_models(team_matches):
    """Model comparison, confusion matrix and league-specific coefficients."""
    coef_table, league_accuracy = league_coefficients(team_matches)
    return compare_models(team_matches), holdout_confusion_matrix(team_matches), coef_table, league_accuracy


model_scores, conf_matrix, coef_table, league_accuracy = run_models(team_matches)


def get_secret(name, default=None):
    """Read a value from .streamlit/secrets.toml; return the default if there is no secrets file."""
    try:
        return st.secrets.get(name, default)
    except FileNotFoundError:
        return default


@st.cache_data(show_spinner="The AI is writing the summary...")
def ai_summary(facts, provider, api_key, model):
    """Cached call to the language model, so the summary is generated only once."""
    return generate_summary(facts, provider, api_key, model)


st.title("Winners vs. Losers in the German Volleyball Bundesliga")
st.markdown(
    "An analysis of 1,675 matches from the German Volleyball Bundesliga (2013/14 to 2018/19): "
    "which skills separate winners from losers, and is it the same for men and women?"
)
col1, col2, col3 = st.columns(3)
col1.metric("Matches", len(match_pairs))
col2.metric("Seasons", team_matches["season_id"].nunique())
col3.metric("Leagues", team_matches["league_gender"].nunique())

# ---------- 1. Research Question ----------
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
cleaning = pd.DataFrame(
    {
        "Step": [
            "Player statistics (raw)",
            "Remove duplicate player rows",
            "Sum players to team level",
            "Join with match results (season, league, match ID, team ID)",
            "Remove matches with incomplete statistics",
            "Winner and loser side by side (one row per match)",
        ],
        "Rows": [32755, 32751, 3356, 3356, 3350, 1675],
    }
)
cleaning["Rows"] = cleaning["Rows"].map("{:,}".format)
st.table(cleaning.set_index("Step"))
st.markdown(
    "Each match appears twice in the data, once from the perspective of each team. "
    "To keep both teams without counting a match twice, the tables were joined on four keys "
    "(season, league, match ID and team ID). After every step, row counts and key uniqueness "
    "were checked with `assert` statements. Matches without player statistics (18) or with "
    "clearly incomplete statistics (3, fewer than 10 attacks per set) were removed for both teams."
)

st.subheader("Skill rates")
st.markdown(
    "Counts depend on match length (a 3:2 has more rallies than a 3:0), so all skills are compared as rates."
)
rates = pd.DataFrame(
    {
        "Skill": [
            "Serving",
            "Serving",
            "Receiving",
            "Receiving",
            "Receiving",
            "Attacking",
            "Attacking",
            "Attacking",
            "Attacking",
            "Blocking",
        ],
        "Rate": [
            "Ace rate",
            "Serve error rate",
            "Positive reception rate",
            "Perfect reception rate",
            "Reception error rate",
            "Attack kill rate",
            "Attack error rate",
            "Attack blocked rate",
            "Attack efficiency",
            "Blocks per set",
        ],
        "Definition": [
            "aces / serves",
            "serve errors / serves",
            "positive receptions / receptions",
            "perfect receptions / receptions",
            "reception errors / receptions",
            "attack points / attacks",
            "attack errors / attacks",
            "blocked attacks / attacks",
            "(points − errors − blocked) / attacks",
            "block points / sets played",
        ],
    }
)
st.table(rates.set_index("Skill"))

# ---------- 3. Exploratory Analysis ----------
st.header("3. Exploratory Analysis")

st.subheader("Average skill rates")
overview = team_matches.groupby("result")[RATE_COLS].mean().T
overview["Difference"] = overview["Winner"] - overview["Loser"]
overview.index = overview.index.map(LABELS)
st.table(overview.map("{:.3f}".format))
st.markdown(
    "Winners are better than losers in all ten skill rates: higher success rates and lower error "
    "rates. The largest gap is in attacking (attack efficiency 0.32 vs. 0.19), the smallest in serving."
)
st.subheader("Winners vs. losers by league")
fig, axes = plt.subplots(2, 5, figsize=(18, 7))
for ax, col in zip(axes.flat, RATE_COLS):
    sns.boxplot(
        data=team_matches,
        x="result",
        y=col,
        hue="league_gender",
        order=["Loser", "Winner"],
        legend=(col == RATE_COLS[0]),
        ax=ax,
    )
    ax.set_title(LABELS[col])
    ax.set_xlabel("")
    ax.set_ylabel("")
axes.flat[0].legend(title="League")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.markdown(
    "The leagues play differently: men have higher attack and reception rates but more serve errors, "
    "women have more aces. Within both leagues, winners and losers are separated most clearly by "
    "attacking, while the serving and receiving boxes overlap strongly."
)

st.subheader("Correlations between skill rates")
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, gender in zip(axes, ["Men", "Women"]):
    league = team_matches[team_matches["league_gender"] == gender]
    corr = league[RATE_COLS].corr().rename(index=LABELS, columns=LABELS)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, vmin=-1, vmax=1, cbar=False, ax=ax)
    ax.set_title(gender)
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.markdown(
    "Attack kill rate and attack efficiency are almost identical (r ≈ 0.9), because efficiency is "
    "calculated from kills. Reception is linked to attacking (a good pass enables a good attack), "
    "and this link is stronger in the men's league. Serving is nearly independent of the other skills."
)


# ---------- 4. Statistical Tests ----------
st.header("4. Statistical Tests")

st.subheader("Which skills separate winners from losers?")
st.markdown(
    "For each skill, a paired t-test compares the winner and the loser of the same match, so match "
    "conditions are held constant. With 1,675 matches even small differences are significant, so the "
    "effect size (Cohen's d) shows how large each difference is: 0.2 small, 0.5 medium, 0.8 large."
)
tests["Skill"] = tests["skill"].map(LABELS)
order = tests[tests["league"] == "Men"].sort_values("abs_d", ascending=False)["Skill"]

fig, ax = plt.subplots(figsize=(9, 6))
sns.barplot(data=tests, x="abs_d", y="Skill", hue="league", order=order, ax=ax)
for threshold in [0.2, 0.5, 0.8]:
    ax.axvline(threshold, color="grey", linestyle="--", linewidth=0.8)
ax.set_xlabel("Effect size |Cohen's d|")
ax.set_ylabel("")
ax.legend(title="League")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.markdown(
    "All 20 differences are significant, also after Bonferroni correction. Attacking separates winners "
    "and losers most in both leagues (large effects, d > 1), followed by blocking. The biggest league "
    "difference is reception: a medium effect for men, but only a small one for women, where serving "
    "matters more than reception."
)

st.subheader("Do the differences vary between leagues?")
league_table = pd.DataFrame(
    {
        "Skill": comparison["skill"].map(LABELS),
        "Gap men": comparison["men_mean_diff"].round(3),
        "Gap women": comparison["women_mean_diff"].round(3),
        "p (Bonferroni)": comparison["p_bonferroni"].map("{:.4f}".format),
        "Significant": comparison["significant"].map({True: "Yes", False: "No"}),
    }
)
st.table(league_table.set_index("Skill"))
st.markdown(
    "Welch t-tests compare the winner–loser gaps between the leagues. Four differences remain "
    "significant after Bonferroni correction, all with larger gaps for men: positive and perfect "
    "reception, blocked attacks and attack efficiency. The serving gap is the same in both leagues."
)


# ---------- 5. Machine Learning ----------
st.header("5. Machine Learning")
st.markdown(
    "A logistic regression and a random forest predict whether a team won from its eight skill rates "
    "(attack efficiency and perfect reception are left out because they duplicate other rates). "
    "Both teams of a match are always kept in the same training or test fold, so the model cannot "
    "learn from the opponent of a test match. The model explains results after a match; it does not "
    "forecast matches in advance."
)

st.subheader("Model performance")
lr = model_scores.iloc[0]
rf = model_scores.iloc[1]
col1, col2, col3 = st.columns(3)
col1.metric(
    "Logistic regression", f"{lr['mean_accuracy']:.1%}", f"± {lr['std_accuracy']:.1%}", delta_color="off"
)
col2.metric("Random forest", f"{rf['mean_accuracy']:.1%}", f"± {rf['std_accuracy']:.1%}", delta_color="off")
col3.metric("Random guessing", "50.0%")
st.caption("Accuracy from grouped 5-fold cross-validation (mean ± standard deviation across folds).")

fig, ax = plt.subplots(figsize=(4, 3.5))
ConfusionMatrixDisplay(conf_matrix, display_labels=["Loser", "Winner"]).plot(
    ax=ax, cmap="Blues", colorbar=False
)
ax.set_title("Logistic regression, test set (20% of matches)")
fig.tight_layout()
left, _ = st.columns([2, 3])
with left:
    st.pyplot(fig)
plt.close(fig)
st.markdown(
    "Both models classify about 85% of teams correctly, and the errors are balanced between winners "
    "and losers. The random forest is not better, so the simpler and more interpretable logistic "
    "regression is used to explain which skills matter."
)

st.subheader("Which skills matter when all are considered together?")
coefs = coef_table.rename(index=LABELS).reset_index(names="Skill")
coefs = coefs.melt(id_vars="Skill", var_name="League", value_name="Coefficient")
order = coef_table.rename(index=LABELS)["Men"].sort_values(ascending=False).index

fig, ax = plt.subplots(figsize=(9, 5))
sns.barplot(data=coefs, x="Coefficient", y="Skill", hue="League", order=order, ax=ax)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Standardized coefficient (positive = higher chance of winning)")
ax.set_ylabel("")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)
st.markdown(
    f"Separate models per league reach {league_accuracy['Men']:.0%} accuracy for men and "
    f"{league_accuracy['Women']:.0%} for women. In both leagues, attack kill rate has the largest "
    "effect, followed by blocks and aces. Positive reception adds information for men (coefficient 0.47) "
    "but hardly for women (0.08): once attacking is known, reception mainly matters through the attack "
    "it enables, and more so in the men's league."
)


# ---------- 6. AI Summary ----------
st.header("6. AI Summary")
provider = get_secret("LLM_PROVIDER", "groq")
provider_name = {"groq": "Groq", "gemini": "Google Gemini"}.get(provider, provider)
st.markdown(
    "To make the results accessible to coaches, the computed results (not the raw data) are passed to "
    f"a large language model ({provider_name}, via LangChain), which writes a plain-language summary. "
    "The model only receives the numbers shown above and is instructed not to add statistics of its own."
)
facts = build_facts(tests, comparison, model_scores, coef_table, league_accuracy, len(match_pairs))
api_key = get_secret("LLM_API_KEY")

if api_key is None:
    st.info("No API key found. Add `LLM_API_KEY` to `.streamlit/secrets.toml` to generate the AI summary.")
else:
    try:
        summary = ai_summary(facts, provider, api_key, get_secret("LLM_MODEL"))
        with st.container(border=True):
            st.caption(
                f"AI-generated summary ({provider_name} via LangChain). "
                "It interprets the results above and may contain errors."
            )
            st.markdown(summary)
    except Exception as error:
        st.warning(
            f"The AI summary could not be generated ({type(error).__name__}). "
            "Please check the API key and quota."
        )

with st.expander("Information sent to the model"):
    st.code(facts, language=None, wrap_lines=True)


# ---------- 7. Conclusion ----------
st.header("7. Conclusion")

st.markdown("""
**Which skills separate winners from losers?**
Winners are better than losers in every skill, in both leagues. Attacking makes by far the
largest difference (large effects), followed by blocking (medium effects). Serving and receiving
show smaller differences. A logistic regression using only the skill rates identifies the winner
in about 85% of cases, and a more complex random forest does not improve on this.

**Do the differences vary between leagues?**
Yes, mainly in reception. The winners' reception advantage is about twice as large in the men's
league, and reception still adds information there once attacking is known. In the women's
league, reception matters mainly through the attack it enables, and serving plays a relatively
larger role. Attack efficiency and blocked attacks also separate winners more strongly among men,
while the serving gap is the same in both leagues.
""")

st.subheader("Limitations")
st.markdown("""
- The statistics describe a match after it was played, so they show associations, not causes.
- Opponent strength, home advantage and in-match momentum are not taken into account.
- The data covers six seasons (2013/14 to 2018/19) of the German Bundesliga only.
- A few matches with missing or clearly incomplete statistics had to be excluded.
""")

st.subheader("Code and data")
st.markdown(
    "The full code (data pipeline, notebooks, statistical tests, models and this report) is available "
    "on GitHub: [github.com/kilileyh/volleyball-bundesliga](https://github.com/kilileyh/volleyball-bundesliga)"
)
st.caption(
    "Data: volleystat R package (CC0). Analysis in Python with pandas, SciPy, scikit-learn, "
    "Streamlit and LangChain."
)
