"""Load the raw data sources."""
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

ESD_LEAGUE_TO_DIV = {
    "England Premier League": "E0",
    "Spain LIGA BBVA": "SP1",
    "Germany 1. Bundesliga": "D1",
    "Italy Serie A": "I1",
    "France Ligue 1": "F1",
}
DIV_TO_COUNTRY = {"E0": "ENG", "SP1": "ESP", "D1": "GER", "I1": "ITA", "F1": "FRA"}
FIRST_SEASON = "2010/2011"

FD_COLUMNS = {
    "FTHG": "fd_home_goals", "FTAG": "fd_away_goals",
    "HTHG": "ht_home_goals", "HTAG": "ht_away_goals",
    "HS": "home_shots", "AS": "away_shots",
    "HST": "home_shots_target", "AST": "away_shots_target",
    "HC": "home_corners", "AC": "away_corners",
    "HF": "home_fouls", "AF": "away_fouls",
    "HY": "home_yellow", "AY": "away_yellow",
    "HR": "home_red", "AR": "away_red",
}

# Bookmaker odds taken from the ESD Match table (benchmarks only, never model inputs).
ESD_ODDS = {"B365H": "b365_h", "B365D": "b365_d", "B365A": "b365_a",
            "PSH": "pin_h", "PSD": "pin_d", "PSA": "pin_a",
            "BWH": "bw_h", "BWD": "bw_d", "BWA": "bw_a"}


def find_esd(path: str | Path | None = None) -> Path:
    candidates = [Path(path)] if path else []
    candidates += [RAW / "esd" / "database.sqlite",
                   Path.home() / "Downloads" / "database.sqlite",
                   Path.home() / "Downloads" / "archive" / "database.sqlite"]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "European Soccer Database not found. Download it from "
        "https://www.kaggle.com/datasets/hugomathien/soccer and put database.sqlite "
        f"in {RAW / 'esd'}")


def load_esd_matches(db_path: Path) -> pd.DataFrame:
    leagues = ", ".join(f"'{n}'" for n in ESD_LEAGUE_TO_DIV)
    odds = ", ".join(f"m.{src} AS {dst}" for src, dst in ESD_ODDS.items())
    query = f"""
        SELECT m.match_api_id, l.name AS league, m.season, m.stage, m.date,
               m.home_team_api_id, m.away_team_api_id,
               ht.team_long_name AS home_team, at.team_long_name AS away_team,
               m.home_team_goal AS home_goals, m.away_team_goal AS away_goals, {odds}
        FROM Match m
        JOIN League l ON l.id = m.league_id
        JOIN Team ht ON ht.team_api_id = m.home_team_api_id
        JOIN Team at ON at.team_api_id = m.away_team_api_id
        WHERE l.name IN ({leagues}) AND m.season >= '{FIRST_SEASON}'
    """
    with sqlite3.connect(db_path) as con:
        df = pd.read_sql_query(query, con)
    df["div"] = df["league"].map(ESD_LEAGUE_TO_DIV)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df


def _parse_fd_dates(s: pd.Series) -> pd.Series:
    parsed = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        parsed = parsed.fillna(pd.to_datetime(s, format=fmt, errors="coerce"))
    return parsed


def season_start_from_code(code: str) -> int:
    yy = int(code[:2])
    return 1900 + yy if yy >= 90 else 2000 + yy


def load_footballdata(raw_dir: Path = RAW / "footballdata") -> pd.DataFrame:
    frames = []
    for f in sorted(raw_dir.glob("*_*.csv")):
        code, div = f.stem.split("_")
        start = season_start_from_code(code)
        df = pd.read_csv(f, encoding="latin-1", on_bad_lines="skip")
        df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG"])
        out = pd.DataFrame({
            "div": div,
            "season": f"{start}/{start + 1}",
            "season_start": start,
            "date": _parse_fd_dates(df["Date"].astype(str)),
            "fd_home": df["HomeTeam"].str.strip(),
            "fd_away": df["AwayTeam"].str.strip(),
        })
        for src, dst in FD_COLUMNS.items():
            out[dst] = pd.to_numeric(df[src], errors="coerce") if src in df.columns else np.nan
        out[["fd_home_goals", "fd_away_goals"]] = out[["fd_home_goals", "fd_away_goals"]].astype(int)
        frames.append(out)
    if not frames:
        raise FileNotFoundError(f"No football-data CSVs in {raw_dir}; run download_footballdata.py")
    fd = pd.concat(frames, ignore_index=True)
    bad = fd["date"].isna().sum()
    if bad:
        raise ValueError(f"{bad} football-data rows have unparseable dates")
    return fd
