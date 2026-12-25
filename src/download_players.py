"""Download FIFA 15-23 player data and Transfermarkt data."""
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UA = {"User-Agent": "academic-research-script/1.0"}

FIFA_URL = "https://huggingface.co/datasets/jsulz/FIFA23/resolve/main/male_players%20(legacy).csv"
TM_URL = "https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/{}.csv.gz"
TM_TABLES = ["player_valuations", "players", "transfers", "clubs"]


def stream(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, headers=UA, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(dest)
    print(f"{dest.relative_to(ROOT)}: {dest.stat().st_size:,} bytes")


def main() -> None:
    stream(FIFA_URL, RAW / "fifa" / "male_players_legacy.csv")
    for t in TM_TABLES:
        stream(TM_URL.format(t), RAW / "transfermarkt" / f"{t}.csv.gz")


if __name__ == "__main__":
    main()
