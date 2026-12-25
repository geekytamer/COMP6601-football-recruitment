"""Download the European Soccer Database from Kaggle."""
from pathlib import Path
import shutil
import zipfile

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "raw" / "esd"
URL = "https://www.kaggle.com/api/v1/datasets/download/hugomathien/soccer"


def unpack(archive: Path, out: Path = OUT) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    dest, tmp = out / "database.sqlite", out / "database.sqlite.part"
    with zipfile.ZipFile(archive) as z, z.open("database.sqlite") as src, open(tmp, "wb") as f:
        shutil.copyfileobj(src, f, 1 << 20)
    tmp.replace(dest)
    return dest


def main() -> None:
    dest = OUT / "database.sqlite"
    if dest.exists() and dest.stat().st_size > 0:
        print("database.sqlite is already there")
        return
    OUT.mkdir(parents=True, exist_ok=True)
    archive = OUT / "archive.zip"
    with requests.get(URL, headers={"User-Agent": "academic-research-script/1.0"}, stream=True,
                      timeout=120) as r:
        r.raise_for_status()
        with open(archive, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    unpack(archive)
    archive.unlink()
    print(f"data/raw/esd/database.sqlite: {dest.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
