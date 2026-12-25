"""Elo ratings, tuned on seasons before 2010."""
from itertools import product
import json

import numpy as np
import pandas as pd

from sources import ROOT, load_footballdata

INTERIM = ROOT / "data" / "interim"
INIT = 1500.0


def goal_multiplier(gd: int) -> float:
    gd = abs(gd)
    return 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8


def compute_elo(matches: pd.DataFrame, k: float = 20, hfa: float = 60,
                regress: float = 0.2) -> pd.DataFrame:
    m = matches.sort_values(["div", "date"], kind="stable")
    home_pre = np.empty(len(m))
    away_pre = np.empty(len(m))
    pos = {idx: i for i, idx in enumerate(m.index)}

    for _, league in m.groupby("div", sort=False):
        ratings: dict[str, float] = {}
        prev: set[str] = set()
        for _, season in league.groupby("season_start", sort=True):
            teams = set(season["fd_home"]) | set(season["fd_away"])
            if prev:
                mean = np.mean([ratings[t] for t in prev])
                gone = prev - teams
                promoted_rating = np.mean([ratings[t] for t in gone]) if gone else mean
                for t in prev & teams:
                    ratings[t] = mean + (1 - regress) * (ratings[t] - mean)
                for t in teams - prev:
                    ratings[t] = promoted_rating
            else:
                for t in teams:
                    ratings[t] = INIT
            prev = teams

            for idx, h, a, hg, ag in season[["fd_home", "fd_away", "fd_home_goals",
                                             "fd_away_goals"]].itertuples():
                rh, ra = ratings[h], ratings[a]
                i = pos[idx]
                home_pre[i], away_pre[i] = rh, ra
                e = 1 / (1 + 10 ** (-(rh + hfa - ra) / 400))
                w = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
                delta = k * goal_multiplier(hg - ag) * (w - e)
                ratings[h] = rh + delta
                ratings[a] = ra - delta

    out = m.assign(home_elo=home_pre, away_elo=away_pre)
    out["elo_exp_home"] = 1 / (1 + 10 ** (-(out["home_elo"] + hfa - out["away_elo"]) / 400))
    return out.loc[matches.index]


def score(rated: pd.DataFrame, first_season: int, last_season: int) -> float:
    r = rated[rated["season_start"].between(first_season, last_season)]
    w = np.where(r["fd_home_goals"] > r["fd_away_goals"], 1.0,
                 np.where(r["fd_home_goals"] == r["fd_away_goals"], 0.5, 0.0))
    return float(np.mean((w - r["elo_exp_home"]) ** 2))


def tune(fd: pd.DataFrame) -> dict:
    pre = fd[fd["season_start"] <= 2009]
    grid = product([5, 7.5, 10, 12.5, 15, 20, 30], [50, 60, 70, 80, 90, 100], [0.0, 0.1, 0.2, 0.33])
    results = []
    for k, hfa, reg in grid:
        results.append((score(compute_elo(pre, k, hfa, reg), 1995, 2009), k, hfa, reg))
    results.sort()
    best = results[0]
    print("best 5 (mse, K, HFA, regress):")
    for r in results[:5]:
        print(f"  {r[0]:.5f}  K={r[1]}  HFA={r[2]}  regress={r[3]}")
    return {"k": best[1], "hfa": best[2], "regress": best[3], "tuning_mse": best[0],
            "tuned_on": "1995/96-2009/10 (1993/94-1994/95 burn-in)"}


def load_params() -> dict:
    f = INTERIM / "elo_params.json"
    if not f.exists():
        raise FileNotFoundError("Run python src/elo.py first to tune the Elo parameters")
    return json.loads(f.read_text())


if __name__ == "__main__":
    INTERIM.mkdir(parents=True, exist_ok=True)
    fd = load_footballdata()
    params = tune(fd)
    (INTERIM / "elo_params.json").write_text(json.dumps(params, indent=2))
    rated = compute_elo(fd, params["k"], params["hfa"], params["regress"])
    print(f"study-period MSE (2010/11-2015/16, not used for tuning): "
          f"{score(rated, 2010, 2015):.5f}")
    t = rated[rated["season_start"].between(1995, 2009)]
    home_rate = float(np.mean(np.where(t["fd_home_goals"] > t["fd_away_goals"], 1.0,
                                       np.where(t["fd_home_goals"] == t["fd_away_goals"], 0.5, 0.0))))
    print(f"home-advantage-only MSE on the same seasons (constant {home_rate:.3f}): "
          f"{score(rated.assign(elo_exp_home=home_rate), 2010, 2015):.5f}")
