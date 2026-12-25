"""Link the players in the line-ups to FIFA and Transfermarkt."""
import sqlite3

import pandas as pd
from rapidfuzz import fuzz

from player_matching import match_players, norm
from sources import ESD_LEAGUE_TO_DIV, FIRST_SEASON, ROOT, find_esd

RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
FIFA_VERSION_FOR_SEASON = {"2014/2015": 15, "2015/2016": 16}


def load_lineups(db) -> pd.DataFrame:
    slots = range(1, 12)
    cols = [f"{side}_player_{kind}{i}" for side in ("home", "away") for kind in ("", "X", "Y")
            for i in slots]
    leagues = ", ".join(f"'{n}'" for n in ESD_LEAGUE_TO_DIV)
    q = f"""SELECT m.match_api_id, m.season, m.date, l.name AS league,
                   m.home_team_api_id, m.away_team_api_id, {", ".join("m." + c for c in cols)}
            FROM Match m JOIN League l ON l.id = m.league_id
            WHERE l.name IN ({leagues}) AND m.season >= '{FIRST_SEASON}'"""
    with sqlite3.connect(db) as con:
        wide = pd.read_sql_query(q, con)
    rows = []
    for side in ("home", "away"):
        for i in slots:
            part = wide[["match_api_id", "season", "date", "league", f"{side}_team_api_id",
                         f"{side}_player_{i}", f"{side}_player_X{i}", f"{side}_player_Y{i}"]]
            part = part.set_axis(["match_api_id", "season", "date", "league", "team_api_id",
                                  "player_api_id", "x", "y"], axis=1)
            rows.append(part.assign(side=side, slot=i))
    lu = pd.concat(rows, ignore_index=True)
    lu["div"] = lu["league"].map(ESD_LEAGUE_TO_DIV)
    lu["date"] = pd.to_datetime(lu["date"]).dt.normalize()
    return lu.drop(columns="league")


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    db = find_esd()

    lineups = load_lineups(db)
    lineups.to_csv(INTERIM / "lineups.csv", index=False)
    starts = lineups.dropna(subset=["player_api_id"])
    print(f"line-up slots: {len(lineups):,}; filled: {len(starts):,} ({len(starts) / len(lineups):.1%})")

    with sqlite3.connect(db) as con:
        esd_players = pd.read_sql_query(
            "SELECT player_api_id, player_name, player_fifa_api_id, birthday FROM Player", con)
    starters = esd_players[esd_players["player_api_id"].isin(starts["player_api_id"])].copy()

    fifa = pd.read_csv(RAW / "fifa" / "male_players_legacy.csv", low_memory=False,
                       usecols=["player_id", "fifa_version", "long_name", "dob"])
    fifa_names = fifa.sort_values("fifa_version").drop_duplicates("player_id").set_index("player_id")
    starters["fifa_long_name"] = starters["player_fifa_api_id"].map(fifa_names["long_name"])
    starters["in_fifa_15_23"] = starters["fifa_long_name"].notna()
    dob_check = starters.dropna(subset=["fifa_long_name"])
    same_dob = (pd.to_datetime(dob_check["birthday"]).dt.normalize()
                == pd.to_datetime(dob_check["player_fifa_api_id"].map(fifa_names["dob"])))
    print(f"FIFA ID join: {starters['in_fifa_15_23'].sum():,} of {len(starters):,} starters appear in "
          f"FIFA 15-23; same date of birth in both: {same_dob.mean():.1%}")

    tm = pd.read_csv(RAW / "transfermarkt" / "players.csv.gz", encoding="utf-8",
                     encoding_errors="replace",
                     usecols=["player_id", "name", "first_name", "last_name", "date_of_birth"])
    links = match_players(starters, tm, left_id="player_api_id",
                          left_names=["player_name", "fifa_long_name"], left_dob="birthday",
                          right_id="player_id", right_names=["name"], right_dob="date_of_birth",
                          right_surname="last_name", right_first="first_name")
    starters = starters.merge(links.rename(columns={"left_id": "player_api_id",
                                                    "right_id": "tm_player_id",
                                                    "score": "tm_score", "method": "tm_method"})
                              [["player_api_id", "tm_player_id", "tm_score", "tm_method"]],
                              on="player_api_id", how="left")
    apps = starts["player_api_id"].value_counts()
    starters["starts"] = starters["player_api_id"].map(apps)
    starters.to_csv(INTERIM / "player_links.csv", index=False)

    vals = pd.read_csv(RAW / "transfermarkt" / "player_valuations.csv.gz", parse_dates=["date"],
                       usecols=["player_id", "date", "market_value_in_eur", "current_club_name"])
    vals = vals.rename(columns={"player_id": "tm_player_id", "date": "value_date"}).sort_values("value_date")
    a = starts.merge(starters[["player_api_id", "player_fifa_api_id", "tm_player_id"]],
                     on="player_api_id", how="left")
    a["has_tm"] = a["tm_player_id"].notna()
    withtm = a[a["has_tm"]].astype({"tm_player_id": "int64"}).sort_values("date")
    v = pd.merge_asof(withtm, vals, left_on="date", right_on="value_date", by="tm_player_id",
                      allow_exact_matches=False)  # strictly before kickoff
    v["fresh_value"] = (v["date"] - v["value_date"]).dt.days.le(365)
    a = a.merge(v[["match_api_id", "player_api_id", "fresh_value", "current_club_name"]],
                on=["match_api_id", "player_api_id"], how="left")
    a["fresh_value"] = a["fresh_value"].fillna(False).astype(bool)

    fifa_ids = fifa.groupby("fifa_version")["player_id"].apply(set)
    a["in_fifa_version"] = [pid in fifa_ids.get(FIFA_VERSION_FOR_SEASON.get(s), set())
                            for pid, s in zip(a["player_fifa_api_id"], a["season"])]

    audit = (a.groupby(["div", "season"])
             .agg(starts=("player_api_id", "size"), tm_linked=("has_tm", "mean"),
                  tm_value_within_year=("fresh_value", "mean"), in_same_season_fifa=("in_fifa_version", "mean"))
             .round(3).reset_index())
    audit.loc[~audit["season"].isin(FIFA_VERSION_FOR_SEASON), "in_same_season_fifa"] = float("nan")
    audit.to_csv(PROCESSED / "player_link_audit.csv", index=False)
    print("\nShare of starting appearances covered")
    print(audit.to_string(index=False))

    with sqlite3.connect(db) as con:
        teams = pd.read_sql_query("SELECT team_api_id, team_long_name FROM Team", con)
    chk = a[a["current_club_name"].notna()].merge(teams, on="team_api_id")
    chk = chk.sample(min(5000, len(chk)), random_state=0)
    chk["club_sim"] = [fuzz.token_set_ratio(norm(x), norm(y))
                       for x, y in zip(chk["team_long_name"], chk["current_club_name"])]
    print(f"\nclub check on {len(chk):,} sampled starts: Transfermarkt club at kickoff matches the "
          f"ESD team in {(chk['club_sim'] >= 60).mean():.1%} (the rest include recent transfers "
          f"and club-name differences)")
    print(f"\nTransfermarkt link methods: {starters['tm_method'].value_counts().to_dict()}; "
          f"starters not linked: {starters['tm_player_id'].isna().sum():,} of {len(starters):,}")


if __name__ == "__main__":
    main()
