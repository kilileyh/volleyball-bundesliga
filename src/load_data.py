"""Convert the raw R data files (.rda) to CSV."""

from pathlib import Path

import pyreadr

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
TABLES = ["matches", "matchstats", "players", "sets"]


def convert_rda_to_csv():
    """Read each .rda file from data/raw and save it as CSV in data/processed."""
    PROCESSED.mkdir(parents=True, exist_ok=True)

    for name in TABLES:
        result = pyreadr.read_r(RAW / f"{name}.rda")
        df = result[name]
        df.to_csv(PROCESSED / f"{name}.csv", index=False)
        print(name, df.shape)


if __name__ == "__main__":
    convert_rda_to_csv()
