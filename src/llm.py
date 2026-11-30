"""AI-generated interpretation of the results with a large language model via LangChain."""

DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-120b",
    "gemini": "gemini-2.5-flash",
}

PROMPT = """You are a sports data analyst writing for volleyball coaches without a statistics background.

Below are the results of a study on the German Volleyball Bundesliga (men and women, 2013/14 to 2018/19).
Write a short summary (about 200 words) in English with these parts, using Markdown headings (###):
1. Key findings: which skills separate winners from losers most.
2. Men vs. women: where the leagues differ.
3. What coaches could take from this.
4. Limitations: what the data cannot show.

Rules:
- Use only the numbers and facts given below. Do not invent statistics.
- Use the effect size labels given in brackets (small, medium, large). Do not reclassify them.
- Present practical advice as suggestions, not as proven causes.

Results:
{facts}
"""


def effect_size_label(d):
    """Classify Cohen's d as negligible, small, medium or large."""
    d = abs(d)
    if d >= 0.8:
        return "large"
    if d >= 0.5:
        return "medium"
    if d >= 0.2:
        return "small"
    return "negligible"


def build_facts(tests, comparison, model_scores, coef_table, league_accuracy, n_matches):
    """Turn the computed results into a short plain-text list for the language model."""
    lines = [f"- Matches analysed: {n_matches} (winner and loser of the same match compared)."]

    for league in ["Men", "Women"]:
        top = tests[tests["league"] == league].sort_values("abs_d", ascending=False)
        ranking = ", ".join(
            f"{row.skill} (d = {row.cohens_d:.2f}, {effect_size_label(row.cohens_d)})"
            for row in top.itertuples()
        )
        lines.append(f"- {league}: effect sizes of winner-loser differences, largest first: {ranking}.")

    significant = comparison[comparison["significant"]]["skill"].tolist()
    lines.append(
        "- League differences in the winner-loser gap that are significant after Bonferroni "
        f"correction (all larger for men): {', '.join(significant)}. Serving gaps do not differ."
    )

    lr = model_scores.iloc[0]
    rf = model_scores.iloc[1]
    lines.append(
        f"- Logistic regression predicts the winner from the skill rates with {lr['mean_accuracy']:.1%} "
        f"accuracy, random forest {rf['mean_accuracy']:.1%} (random guessing: 50%)."
    )
    lines.append(
        f"- Separate models: men {league_accuracy['Men']:.1%}, women {league_accuracy['Women']:.1%} accuracy."
    )
    coef_text = "; ".join(
        f"{skill}: men {row['Men']:.2f}, women {row['Women']:.2f} "
        f"(stronger for {'men' if abs(row['Men']) > abs(row['Women']) else 'women'})"
        for skill, row in coef_table.iterrows()
    )
    lines.append(f"- Standardized logistic regression coefficients: {coef_text}.")
    return "\n".join(lines)


def make_llm(provider, api_key, model=None):
    """Create a LangChain chat model for the chosen provider ("groq" or "gemini")."""
    model = model or DEFAULT_MODELS[provider]
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, api_key=api_key, temperature=0.2, max_retries=2, timeout=60)
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model, google_api_key=api_key, temperature=0.2, max_retries=2, timeout=60
        )
    raise ValueError(f"Unknown provider: {provider}")


def generate_summary(facts, provider, api_key, model=None):
    """Ask the language model to interpret the results and return its answer as Markdown text."""
    llm = make_llm(provider, api_key, model)
    response = llm.invoke(PROMPT.format(facts=facts))
    return response.content
