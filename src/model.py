"""Machine learning models that explain match outcomes from team skill rates."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.prepare_data import DATA

FEATURES = [
    "ace_rate",
    "serve_error_rate",
    "positive_reception_rate",
    "reception_error_rate",
    "attack_kill_rate",
    "attack_error_rate",
    "attack_blocked_rate",
    "blocks_per_set",
]


def match_groups(team_matches):
    """Return one ID per match, so both teams of a match always stay in the same split."""
    return (
        team_matches["season_id"].astype(str)
        + "_"
        + team_matches["league_gender"]
        + "_"
        + team_matches["match_id"].astype(str)
    )


def make_logistic_regression():
    """Logistic regression with standardized features."""
    return make_pipeline(StandardScaler(), LogisticRegression())


def compare_models(team_matches):
    """Grouped 5-fold cross-validated accuracy of logistic regression and random forest."""
    X = team_matches[FEATURES]
    y = team_matches["win"]
    groups = match_groups(team_matches)
    cv = GroupKFold(n_splits=5)

    models = {
        "Logistic regression": make_logistic_regression(),
        "Random forest": RandomForestClassifier(n_estimators=300, random_state=42),
    }

    rows = []
    for name, model in models.items():
        scores = cross_val_score(model, X, y, groups=groups, cv=cv, scoring="accuracy")
        rows.append(
            {
                "model": name,
                "mean_accuracy": scores.mean(),
                "std_accuracy": scores.std(),
            }
        )
    return pd.DataFrame(rows)


def holdout_confusion_matrix(team_matches):
    """Train logistic regression on 80% of matches and return the confusion matrix on the other 20%."""
    X = team_matches[FEATURES]
    y = team_matches["win"]
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, match_groups(team_matches)))

    model = make_logistic_regression()
    model.fit(X.iloc[train_idx], y.iloc[train_idx])
    y_pred = model.predict(X.iloc[test_idx])
    return confusion_matrix(y.iloc[test_idx], y_pred)


def league_coefficients(team_matches):
    """Fit one logistic regression per league; return standardized coefficients and accuracy."""
    coefficients = {}
    accuracy = {}

    for gender in ["Men", "Women"]:
        league = team_matches[team_matches["league_gender"] == gender]
        model = make_logistic_regression()
        scores = cross_val_score(
            model,
            league[FEATURES],
            league["win"],
            groups=match_groups(league),
            cv=GroupKFold(n_splits=5),
            scoring="accuracy",
        )
        accuracy[gender] = scores.mean()
        model.fit(league[FEATURES], league["win"])
        coefficients[gender] = model[-1].coef_[0]

    coef_table = pd.DataFrame(coefficients, index=FEATURES)
    return coef_table, pd.Series(accuracy)


def main():
    team_matches = pd.read_csv(DATA / "team_matches.csv")
    print(compare_models(team_matches).round(3))
    print(holdout_confusion_matrix(team_matches))
    coef_table, accuracy = league_coefficients(team_matches)
    print(coef_table.round(2))
    print(accuracy.round(3))


if __name__ == "__main__":
    main()
