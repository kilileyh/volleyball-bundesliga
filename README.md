# Winners vs. Losers in the German Volleyball Bundesliga

Which skills separate winning from losing teams in volleyball, and is it the same for men and women?
This project analyses 1,675 matches with statistical tests and machine learning and presents the
results in an interactive Streamlit report.

![Effect sizes of winner–loser differences by league](images/report_preview.png)

## Research Question
How do winners and losers differ in serving, receiving, attacking, and blocking statistics within the same German volleyball match, and do these differences vary between men's and women's leagues?

## Key Findings
- **Attacking separates winners from losers most** in both leagues (attack efficiency: Cohen's d ≈ 1.2
  for men, 1.1 for women; large effects), followed by blocking (medium effects).
- **Reception is the main difference between the leagues:** the winners' reception advantage is about
  twice as large in the men's league (significant after Bonferroni correction).
- **Serving matters equally in both leagues**, and relatively more than reception for women.
- A logistic regression identifies the winner from the skill rates with **85% accuracy**
  (grouped 5-fold cross-validation); a random forest does not perform better.

## Methods
- **Data cleaning:** player statistics summed to team level; tables joined on season, league, match ID
  and team ID; row counts and key uniqueness checked with `assert` after every step; duplicate rows
  and matches with missing or incomplete statistics removed.
- **Statistical tests:** paired t-tests (winner vs. loser of the same match) with Cohen's d as effect
  size; Welch t-tests to compare the leagues; Bonferroni correction for multiple testing.
- **Machine learning:** logistic regression and random forest, evaluated with grouped cross-validation
  so that both teams of a match always stay in the same fold (no data leakage).
- **AI summary:** the computed results are passed to a large language model via LangChain (Groq by
  default, Gemini optional), which writes a plain-language summary for coaches. Effect size labels are
  computed in code and passed to the model, so it only phrases the results and does not classify them.

## Data
Match statistics of the German Volleyball Bundesliga (men and women), seasons 2013/14 to 2018/19, from the [volleystat](https://github.com/bozhinvi/volleystat) R package (CC0 license).

## Project Structure
- `app.py`: Streamlit report
- `src/load_data.py`: convert the raw `.rda` files to CSV
- `src/prepare_data.py`: cleaning, joins and skill rates
- `src/analysis.py`: statistical tests
- `src/model.py`: machine learning models
- `src/llm.py`: AI summary via LangChain
- `notebooks/`: data checks, exploratory analysis, statistical tests and machine learning (01–04)
- `data/raw/`: original `.rda` files
- `data/processed/`: cleaned data (generated, not tracked by Git)

## How to Run
Requires Python 3.10 or newer (developed with Python 3.14).

```bash
git clone https://github.com/kilileyh/volleyball-bundesliga.git
cd volleyball-bundesliga
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app converts the raw data automatically on the first start. For the optional AI summary, copy
`.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add a free API key from
[Groq](https://console.groq.com). Without a key, the report works without the AI section.

## Author
Kilian Leyh, data science project at the University of North Carolina at Greensboro (UNCG).