"""Inputs for the neural networks."""
import sqlite3

import numpy as np
import pandas as pd

from features import UNITS, unit_from_y
from sources import ROOT, find_esd

PROCESSED = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"

SKILLS = ["crossing", "finishing", "heading_accuracy", "short_passing", "volleys", "dribbling",
          "curve", "free_kick_accuracy", "long_passing", "ball_control", "acceleration",
          "sprint_speed", "agility", "reactions", "balance", "shot_power", "jumping", "stamina",
          "strength", "long_shots", "aggression", "interceptions", "positioning", "vision",
          "penalties", "marking", "standing_tackle", "sliding_tackle", "gk_diving",
          "gk_handling", "gk_kicking", "gk_positioning", "gk_reflexes"]
PLAYER_NUM = ["overall_rating", "potential"] + SKILLS + ["age", "x", "y"]
PLAYER_FEATURES = PLAYER_NUM + [f"unit_{u}" for u in UNITS]
CONTEXT = ["elo_diff", "form_pts_diff", "form_gd_diff", "form_sotd_diff"]
LEAGUES = ["D1", "F1", "I1", "SP1"]


def main() -> None:
    feats = pd.read_csv(PROCESSED / "features.csv", parse_dates=["date"])
    feats = feats[feats["result"].isin(["A", "D", "H"])].reset_index(drop=True)
    lu = pd.read_csv(INTERIM / "lineups.csv", parse_dates=["date"]).dropna(subset=["player_api_id"])
    lu["player_api_id"] = lu["player_api_id"].astype("int64")

    with sqlite3.connect(find_esd()) as con:
        pa = pd.read_sql_query(
            f"SELECT player_api_id, date, overall_rating, potential, {', '.join(SKILLS)} "
            "FROM Player_Attributes WHERE overall_rating IS NOT NULL", con, parse_dates=["date"])
        born = pd.read_sql_query("SELECT player_api_id, birthday FROM Player", con,
                                 parse_dates=["birthday"])
    pa = pa.rename(columns={"date": "rating_date"}).sort_values("rating_date")
    lu = pd.merge_asof(lu.sort_values("date"), pa, left_on="date", right_on="rating_date",
                       by="player_api_id", allow_exact_matches=False,
                       tolerance=pd.Timedelta(days=730))
    lu = lu.merge(born, on="player_api_id", how="left")
    lu["age"] = (lu["date"] - lu["birthday"]).dt.days / 365.25
    unit = unit_from_y(lu["y"])
    for u in UNITS:
        lu[f"unit_{u}"] = (unit == u).astype(float)

    index = {m: i for i, m in enumerate(feats["match_api_id"])}
    lu = lu[lu["match_api_id"].isin(index)]
    N, F = len(feats), len(PLAYER_FEATURES)
    X = np.zeros((N, 2, 11, F), dtype=np.float32)
    mask = np.zeros((N, 2, 11), dtype=np.float32)
    i = lu["match_api_id"].map(index).values
    s = (lu["side"] == "away").astype(int).values
    k = lu["slot"].astype(int).values - 1
    vals = lu[PLAYER_FEATURES].astype(float).values
    present = ~np.isnan(lu["overall_rating"].values)
    X[i[present], s[present], k[present]] = np.nan_to_num(vals[present], nan=0.0)
    mask[i[present], s[present], k[present]] = 1.0

    ctx = feats[CONTEXT].astype(float).values
    league = np.stack([(feats["div"] == d).values for d in LEAGUES], axis=1).astype(np.float32)
    y = feats["result"].map({"A": 0, "D": 1, "H": 2}).values

    np.savez_compressed(PROCESSED / "nn_lineups.npz", X=X, mask=mask, ctx=ctx.astype(np.float32),
                        league=league, y=y, match_api_id=feats["match_api_id"].values,
                        season=feats["season"].values.astype(str),
                        player_features=np.array(PLAYER_FEATURES), context=np.array(CONTEXT))
    print(f"matches {N:,}; player slots filled {mask.mean():.1%}; features per player {F}; "
          f"missing skill values among present players: "
          f"{np.isnan(vals[present]).mean():.2%} (set to 0 before standardising)")


if __name__ == "__main__":
    main()
