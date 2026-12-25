"""Pre-match features: Elo, form, squad ratings, tactics and matchups."""
import sqlite3

import numpy as np
import pandas as pd

from sources import ROOT, find_esd, load_footballdata

PROCESSED = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
RAW = ROOT / "data" / "raw"

STYLE = ["buildUpPlaySpeed", "buildUpPlayPassing", "chanceCreationPassing",
         "chanceCreationCrossing", "chanceCreationShooting", "defencePressure",
         "defenceAggression", "defenceTeamWidth"]
UNITS = ["GK", "DEF", "MID", "FWD"]
FORM_N, FORM_DAYS = 6, 365

FIFA_ROLE_TO_UNIT = {
    "GK": "GK",
    **{r: "DEF" for r in ["CB", "LCB", "RCB", "LB", "RB", "LWB", "RWB", "SW"]},
    **{r: "MID" for r in ["CDM", "LDM", "RDM", "CM", "LCM", "RCM", "LM", "RM", "CAM", "LAM", "RAM"]},
    **{r: "FWD" for r in ["ST", "LS", "RS", "CF", "LF", "RF", "LW", "RW"]},
}


def unit_from_y(y: pd.Series) -> pd.Series:
    return pd.cut(y, [0, 1.5, 4.5, 8.5, 12], labels=UNITS).astype(str)


def rolling_form(fd: pd.DataFrame) -> pd.DataFrame:
    home = pd.DataFrame({"team": fd["fd_home"], "date": fd["date"],
                         "gf": fd["fd_home_goals"], "ga": fd["fd_away_goals"],
                         "stf": fd["home_shots_target"], "sta": fd["away_shots_target"]})
    away = pd.DataFrame({"team": fd["fd_away"], "date": fd["date"],
                         "gf": fd["fd_away_goals"], "ga": fd["fd_home_goals"],
                         "stf": fd["away_shots_target"], "sta": fd["home_shots_target"]})
    long = pd.concat([home, away], ignore_index=True).sort_values(["team", "date"])
    long["pts"] = np.select([long["gf"] > long["ga"], long["gf"] == long["ga"]], [3, 1], 0)
    long["gd"] = long["gf"] - long["ga"]
    long["sotd"] = long["stf"] - long["sta"]

    stats = ["pts", "gd", "sotd"]
    g = long.groupby("team", sort=False)
    lag_vals = {s: [] for s in stats}
    lag_ok = []
    for k in range(1, FORM_N + 1):
        d_k = g["date"].shift(k)
        ok = (long["date"] - d_k).dt.days.le(FORM_DAYS)
        lag_ok.append(ok)
        for s in stats:
            lag_vals[s].append(g[s].shift(k).where(ok))
    out = long[["team", "date"]].copy()
    for s in stats:
        out[f"form_{s}"] = pd.concat(lag_vals[s], axis=1).mean(axis=1)
    out["form_n"] = pd.concat(lag_ok, axis=1).sum(axis=1)
    return out


def squad_ratings(lineups: pd.DataFrame, con) -> pd.DataFrame:
    pa = pd.read_sql_query("SELECT player_api_id, date, overall_rating FROM Player_Attributes "
                           "WHERE overall_rating IS NOT NULL", con, parse_dates=["date"])
    pa = pa.rename(columns={"date": "rating_date"}).sort_values("rating_date")
    lu = lineups.dropna(subset=["player_api_id"]).copy()
    lu["player_api_id"] = lu["player_api_id"].astype("int64")
    lu = pd.merge_asof(lu.sort_values("date"), pa, left_on="date", right_on="rating_date",
                       by="player_api_id", allow_exact_matches=False,
                       tolerance=pd.Timedelta(days=730))
    lu["unit"] = unit_from_y(lu["y"])
    return summarise_squads(lu), lu


def summarise_squads(lu: pd.DataFrame) -> pd.DataFrame:
    keys = ["match_api_id", "side"]
    team = lu.groupby(keys).agg(ovr=("overall_rating", "mean"), weakest=("overall_rating", "min"),
                                n_rated=("overall_rating", "count"), n_start=("player_api_id", "size"))
    units = lu.pivot_table(index=keys, columns="unit", values="overall_rating", aggfunc="mean")
    units = units.reindex(columns=UNITS)
    team = team.join(units)
    for u in UNITS:
        team[u] = team[u].fillna(team["ovr"])
        team[f"{u}_rel"] = team[u] - team["ovr"]
    team["weakest_rel"] = team["weakest"] - team["ovr"]
    return team.reset_index()


def position_check(lu: pd.DataFrame) -> pd.DataFrame:
    fifa = pd.read_csv(RAW / "fifa" / "male_players_legacy.csv", low_memory=False,
                       usecols=["player_id", "fifa_version", "club_position"])
    fifa = fifa[fifa["fifa_version"].isin([15, 16])].copy()
    fifa["fifa_unit"] = fifa["club_position"].map(FIFA_ROLE_TO_UNIT)
    fifa = fifa.dropna(subset=["fifa_unit"])
    with sqlite3.connect(find_esd()) as con:
        ids = pd.read_sql_query("SELECT player_api_id, player_fifa_api_id FROM Player", con)
    x = lu[lu["season"].isin(["2014/2015", "2015/2016"])].merge(ids, on="player_api_id")
    x["fifa_version"] = np.where(x["season"] == "2014/2015", 15, 16)
    x = x.merge(fifa, left_on=["player_fifa_api_id", "fifa_version"],
                right_on=["player_id", "fifa_version"])
    return pd.crosstab(x["unit"], x["fifa_unit"])


def team_style(matches: pd.DataFrame, con) -> pd.DataFrame:
    ta = pd.read_sql_query(f"SELECT team_api_id, date, {', '.join(STYLE)} FROM Team_Attributes",
                           con, parse_dates=["date"])
    ta = ta.rename(columns={"date": "style_date"}).sort_values("style_date")
    out = {}
    for side in ("home", "away"):
        left = matches[["match_api_id", "date", f"{side}_team_api_id"]].rename(
            columns={f"{side}_team_api_id": "team_api_id"}).sort_values("date")
        j = pd.merge_asof(left, ta, left_on="date", right_on="style_date", by="team_api_id",
                          allow_exact_matches=False, tolerance=pd.Timedelta(days=600))
        j = j.set_index("match_api_id")[STYLE]
        out[side] = (j - 50) / 10
    return out["home"].add_prefix("h_").join(out["away"].add_prefix("a_"))


def main() -> None:
    m = pd.read_csv(PROCESSED / "matches_merged.csv", parse_dates=["date", "fd_date"])
    lineups = pd.read_csv(INTERIM / "lineups.csv", parse_dates=["date"])

    f = m[["match_api_id", "div", "season", "stage", "date", "home_team_api_id", "away_team_api_id",
           "result", "home_goals", "away_goals", "b365_h", "b365_d", "b365_a",
           "pin_h", "pin_d", "pin_a"]].copy()
    f["elo_diff"] = m["home_elo"] - m["away_elo"]
    form = rolling_form(load_footballdata())
    for side in ("home", "away"):
        key = m[[f"fd_{side}_name", "fd_date"]].set_axis(["team", "date"], axis=1)
        j = key.merge(form, on=["team", "date"], how="left")
        for s in ("pts", "gd", "sotd", "n"):
            f[f"{side}_form_{s}"] = j[f"form_{s}"].values
    for s in ("pts", "gd", "sotd"):
        f[f"form_{s}_diff"] = f[f"home_form_{s}"] - f[f"away_form_{s}"]

    with sqlite3.connect(find_esd()) as con:
        squads, lu = squad_ratings(lineups, con)
        style = team_style(f, con)

    for side in ("home", "away"):
        s = squads[squads["side"] == side].drop(columns="side").set_index("match_api_id")
        s = s[["ovr", "weakest_rel", "n_rated", "n_start"] + [f"{u}_rel" for u in UNITS]]
        f = f.join(s.add_prefix(f"{side}_"), on="match_api_id")
    f["ovr_diff"] = f["home_ovr"] - f["away_ovr"]
    for c in [f"{u}_rel" for u in UNITS] + ["weakest_rel"]:
        f[f"{c}_diff"] = f[f"home_{c}"] - f[f"away_{c}"]

    f = f.join(style, on="match_api_id")

    def anti(h_own, a_opp, a_own, h_opp):
        return f[h_own] * f[a_opp] - f[a_own] * f[h_opp]
    f["mx_speed_press"] = anti("h_buildUpPlaySpeed", "a_defencePressure",
                               "a_buildUpPlaySpeed", "h_defencePressure")
    f["mx_mid_press"] = anti("home_MID_rel", "a_defencePressure", "away_MID_rel", "h_defencePressure")
    f["mx_def_speed"] = anti("home_DEF_rel", "a_buildUpPlaySpeed", "away_DEF_rel", "h_buildUpPlaySpeed")
    f["mx_fwd_width"] = anti("home_FWD_rel", "a_defenceTeamWidth", "away_FWD_rel", "h_defenceTeamWidth")
    f["mx_gk_shoot"] = anti("home_GK_rel", "a_chanceCreationShooting",
                            "away_GK_rel", "h_chanceCreationShooting")

    f = f.sort_values(["date", "match_api_id"]).reset_index(drop=True)
    f.to_csv(PROCESSED / "features.csv", index=False)

    print(f"matches: {len(f):,}")
    print(f"starters with a rating dated before kickoff: {lu['overall_rating'].notna().mean():.1%}")
    print(f"matches with >= 10 rated starters on both sides: "
          f"{((f['home_n_rated'] >= 10) & (f['away_n_rated'] >= 10)).mean():.1%}")
    print(f"matches with style for both teams: {f[['h_' + STYLE[0], 'a_' + STYLE[0]]].notna().all(axis=1).mean():.1%}")
    print(f"form available (>=1 recent match) for both: "
          f"{((f['home_form_n'] > 0) & (f['away_form_n'] > 0)).mean():.1%}; "
          f"full 6-match window: {((f['home_form_n'] == 6) & (f['away_form_n'] == 6)).mean():.1%}")
    print("\nunit sizes per XI (mean):",
          lu.groupby(["match_api_id", "side", "unit"]).size().groupby("unit").mean().round(2).to_dict())
    ct = position_check(lu)
    ct.to_csv(PROCESSED / "position_check.csv")
    agree = np.trace(ct.reindex(index=UNITS, columns=UNITS).fillna(0).values) / ct.values.sum()
    print(f"\nposition check vs FIFA 15/16 team sheets (rows: coordinates, cols: FIFA role), "
          f"agreement {agree:.1%}:")
    print(ct.reindex(index=UNITS, columns=UNITS).to_string())


if __name__ == "__main__":
    main()
