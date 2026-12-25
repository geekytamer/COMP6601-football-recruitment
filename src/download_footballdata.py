"""Download football-data results since 1993/94 from the GitHub mirror."""
from pathlib import Path
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "footballdata"
MIRROR = "https://raw.githubusercontent.com/datasets/football-datasets/main/datasets/{league}/season-{code}.csv"

DIVISIONS = {"E0": "premier-league", "SP1": "la-liga", "D1": "bundesliga",
             "I1": "serie-a", "F1": "ligue-1"}
FIRST, LAST = 1993, 2015


def season_code(start_year: int) -> str:
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fetched = 0
    for year in range(FIRST, LAST + 1):
        code = season_code(year)
        for div, league in DIVISIONS.items():
            dest = OUT / f"{code}_{div}.csv"
            if dest.exists() and dest.stat().st_size > 0:
                continue
            r = requests.get(MIRROR.format(league=league, code=code), timeout=30,
                             headers={"User-Agent": "academic-research-script"})
            if r.status_code == 404:
                print(f"  missing on mirror: {league} {code}")
                continue
            r.raise_for_status()
            dest.write_bytes(r.content)
            fetched += 1
            time.sleep(0.2)
    print(f"fetched {fetched} files; {len(list(OUT.glob('*.csv')))} on disk")


if __name__ == "__main__":
    main()
