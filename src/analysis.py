"""Statistical tests comparing winners and losers within the same match."""

import pandas as pd
from scipy import stats

from src.prepare_data import DATA, RATE_COLS


def paired_tests(match_pairs):
    """Paired t-tests and Cohen's d for the winner-loser difference in each skill, per league."""
    rows = []

    for gender in ["Men", "Women"]:
        league = match_pairs[match_pairs["league_gender"] == gender]
        for col in RATE_COLS:
            diff = league[col + "_diff"]
            test = stats.ttest_rel(league[col + "_w"], league[col + "_l"])
            rows.append(
                {
                    "league": gender,
                    "skill": col,
                    "mean_diff": diff.mean(),
                    "cohens_d": diff.mean() / diff.std(),
                    "p_value": test.pvalue,
                }
            )

    results = pd.DataFrame(rows)
    results["p_bonferroni"] = (results["p_value"] * len(results)).clip(upper=1)
    results["abs_d"] = results["cohens_d"].abs()
    results = results.sort_values(["league", "abs_d"], ascending=[True, False])
    return results


def league_comparison(match_pairs):
    """Welch t-tests: do the winner-loser differences differ between the men's and women's leagues?"""
    men = match_pairs[match_pairs["league_gender"] == "Men"]
    women = match_pairs[match_pairs["league_gender"] == "Women"]

    rows = []

    for col in RATE_COLS:
        men_diff = men[col + "_diff"]
        women_diff = women[col + "_diff"]
        test = stats.ttest_ind(men_diff, women_diff, equal_var=False)
        rows.append(
            {
                "skill": col,
                "men_mean_diff": men_diff.mean(),
                "women_mean_diff": women_diff.mean(),
                "p_value": test.pvalue,
            }
        )

    comparison = pd.DataFrame(rows)
    comparison["p_bonferroni"] = (comparison["p_value"] * len(comparison)).clip(upper=1)
    comparison["significant"] = comparison["p_bonferroni"] < 0.05
    return comparison


def main():
    match_pairs = pd.read_csv(DATA / "match_pairs.csv")
    print(paired_tests(match_pairs).round(3))
    print(league_comparison(match_pairs).round(4))


if __name__ == "__main__":
    main()
