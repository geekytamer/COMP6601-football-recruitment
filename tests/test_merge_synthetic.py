"""Elo and match linking on made-up data."""
import json
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from itertools import permutations
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
from elo import compute_elo

TEAMS = [
    (1, "Manchester United", "Man United"),
    (2, "Atlético Madrid", "Ath Madrid"),
    (3, "Borussia Mönchengladbach", "M'gladbach"),
    (4, "Chelsea", "Chelsea"),
]


def season_frame(start: int, teams: list[str], first_day: str) -> pd.DataFrame:
    fixtures = list(permutations(teams, 2))
    dates = pd.date_range(first_day, periods=len(fixtures), freq="7D")
    return pd.DataFrame({
        "div": "E0", "season": f"{start}/{start + 1}", "season_start": start, "date": dates,
        "fd_home": [h for h, _ in fixtures], "fd_away": [a for _, a in fixtures],
        "fd_home_goals": [i % 3 for i in range(len(fixtures))],
        "fd_away_goals": [(i * 2) % 3 for i in range(len(fixtures))],
    })


def test_elo() -> None:
    s1 = season_frame(2008, ["A", "B", "C", "D"], "2008-08-01")
    s2 = season_frame(2009, ["A", "B", "C", "E"], "2009-08-01")
    m = pd.concat([s1, s2], ignore_index=True)
    r = compute_elo(m, k=20, hfa=60, regress=0.0)

    first = r[r["season_start"] == 2008].iloc[0]
    assert first["home_elo"] == first["away_elo"] == 1500.0

    m2 = m.copy()
    m2.loc[m2.index[-1], ["fd_home_goals", "fd_away_goals"]] = [5, 0]
    r2 = compute_elo(m2, k=20, hfa=60, regress=0.0)
    pd.testing.assert_frame_equal(r[["home_elo", "away_elo"]], r2[["home_elo", "away_elo"]])

    end_s1 = {}
    for row in r[r["season_start"] == 2008].itertuples():
        e = row.elo_exp_home
        w = 1.0 if row.fd_home_goals > row.fd_away_goals else 0.5 if row.fd_home_goals == row.fd_away_goals else 0.0
        g = abs(row.fd_home_goals - row.fd_away_goals)
        mult = 1.0 if g <= 1 else 1.5 if g == 2 else (11 + g) / 8
        end_s1[row.fd_home] = row.home_elo + 20 * mult * (w - e)
        end_s1[row.fd_away] = row.away_elo - 20 * mult * (w - e)
    assert abs(sum(end_s1.values()) / 4 - 1500) < 1e-9

    e_first = r[(r["season_start"] == 2009) & ((r["fd_home"] == "E") | (r["fd_away"] == "E"))].iloc[0]
    e_rating = e_first["home_elo"] if e_first["fd_home"] == "E" else e_first["away_elo"]
    assert abs(e_rating - end_s1["D"]) < 1e-9
    print("Elo checks passed")


def build_world(root: Path) -> None:
    raw = root / "data" / "raw"
    for d in ("esd", "footballdata"):
        (raw / d).mkdir(parents=True)
    (root / "data" / "interim").mkdir(parents=True)
    (root / "data" / "interim" / "elo_params.json").write_text(
        json.dumps({"k": 20, "hfa": 60, "regress": 0.1}))

    by_fd = {t[2]: t for t in TEAMS}
    warmup = season_frame(2009, [t[2] for t in TEAMS], "2009-08-15")
    study = season_frame(2010, [t[2] for t in TEAMS], "2010-08-14")

    con = sqlite3.connect(raw / "esd" / "database.sqlite")
    con.execute("CREATE TABLE League (id INT, country_id INT, name TEXT)")
    con.execute("INSERT INTO League VALUES (1729, 1729, 'England Premier League')")
    con.execute("CREATE TABLE Team (team_api_id INT, team_long_name TEXT)")
    con.executemany("INSERT INTO Team VALUES (?, ?)", [(t[0], t[1]) for t in TEAMS])
    con.execute("""CREATE TABLE Match (match_api_id INT, league_id INT, season TEXT, stage INT,
                   date TEXT, home_team_api_id INT, away_team_api_id INT,
                   home_team_goal INT, away_team_goal INT,
                   B365H REAL, B365D REAL, B365A REAL, PSH REAL, PSD REAL, PSA REAL,
                   BWH REAL, BWD REAL, BWA REAL)""")
    rows = []
    for season in (warmup, study):
        for i, r in season.iterrows():
            rows.append((len(rows) + 1000, 1729, r["season"], i + 1, f"{r['date']:%Y-%m-%d} 00:00:00",
                         by_fd[r["fd_home"]][0], by_fd[r["fd_away"]][0],
                         r["fd_home_goals"], r["fd_away_goals"], 2.0, 3.3, 4.0, 2.1, 3.4, 4.1, 2.0, 3.2, 3.9))
    con.executemany(f"INSERT INTO Match VALUES ({','.join('?' * 18)})", rows)
    con.commit()
    con.close()

    for season, code in ((warmup, "0910"), (study, "1011")):
        s = season.copy()
        if code == "1011":
            s = s.drop(index=5)
            s.loc[3, "date"] = s.loc[3, "date"] + pd.Timedelta(days=1)
        out = pd.DataFrame({"Date": s["date"].dt.strftime("%Y-%m-%d"), "HomeTeam": s["fd_home"],
                            "AwayTeam": s["fd_away"], "FTHG": s["fd_home_goals"],
                            "FTAG": s["fd_away_goals"], "HS": 10, "AS": 8, "HST": 4, "AST": 3})
        out.to_csv(raw / "footballdata" / f"{code}_E0.csv", index=False)


def test_merge() -> None:
    tmp = Path(tempfile.mkdtemp())
    try:
        shutil.copytree(HERE / "src", tmp / "src")
        build_world(tmp)
        r = subprocess.run([sys.executable, str(tmp / "src" / "build_merged.py"),
                            str(tmp / "data" / "raw" / "esd" / "database.sqlite")],
                           capture_output=True, text=True, cwd=tmp)
        print(r.stdout)
        assert r.returncode == 0, r.stderr

        m = pd.read_csv(tmp / "data" / "processed" / "matches_merged.csv", parse_dates=["date"])
        assert len(m) == 12, f"expected only the 12 study-season matches, got {len(m)}"
        assert m["fd_match"].sum() == 11
        assert m.loc[m["fd_match"], "score_agrees"].all()
        assert (m["date_diff_days"].fillna(0) != 0).sum() == 1
        tmap = pd.read_csv(tmp / "data" / "interim" / "team_map_esd_fd.csv")
        assert dict(zip(tmap["team_api_id"], tmap["fd_name"])) == {t[0]: t[2] for t in TEAMS}
        assert m["home_elo"].notna().all() and m["away_elo"].notna().all(), "every match needs Elo"
        assert m["home_elo"].ne(1500).any(), "warm-up season should have moved the ratings"
        assert m["pin_h"].notna().all() and m["result"].isin(["H", "D", "A"]).all()
        print("Merge checks passed")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    test_elo()
    test_merge()
    print("ALL CHECKS PASSED")
