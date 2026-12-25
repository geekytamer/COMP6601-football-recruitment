"""Link the European Soccer Database matches to football-data and add Elo ratings."""
import sys

import pandas as pd

from elo import compute_elo, load_params
from sources import ROOT, find_esd, load_esd_matches, load_footballdata
from team_mapping import map_esd_to_fd

INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
STUDY_START = 2010


def elo_for_unmatched(rows: pd.DataFrame, rated: pd.DataFrame, side: str) -> pd.Series:
    timeline = pd.concat([
        rated[["fd_home", "date", "home_elo"]].set_axis(["team", "date", "elo"], axis=1),
        rated[["fd_away", "date", "away_elo"]].set_axis(["team", "date", "elo"], axis=1),
    ]).sort_values("date")
    left = (rows[["match_api_id", f"fd_{side}_name", "date"]]
            .rename(columns={f"fd_{side}_name": "team"}).dropna(subset=["team"]).sort_values("date"))
    j = pd.merge_asof(left, timeline, on="date", by="team", direction="forward",
                      tolerance=pd.Timedelta(days=30))
    return j.set_index("match_api_id")["elo"]


def main(db_arg: str | None = None) -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    esd = load_esd_matches(find_esd(db_arg))
    fd_all = load_footballdata()
    p = load_params()
    rated = compute_elo(fd_all, p["k"], p["hfa"], p["regress"])
    fd = rated[rated["season_start"] >= STUDY_START].copy()
    print(f"ESD matches: {len(esd):,}   football-data rows in study seasons: {len(fd):,}   "
          f"Elo: K={p['k']} HFA={p['hfa']} regress={p['regress']}")

    esd_fd = map_esd_to_fd(esd, fd)
    esd_fd.to_csv(INTERIM / "team_map_esd_fd.csv", index=False)
    flagged = esd_fd[esd_fd["flag"].fillna("").str.len() > 0]
    print(f"ESD->football-data: {len(esd_fd)} teams, {len(flagged)} flagged for review")
    if len(flagged):
        print(flagged.to_string(index=False))
    low_sim = esd_fd[(esd_fd["name_sim"] < 60) & (esd_fd["flag"] == "")]
    if len(low_sim):
        print("Linked by fixtures but with dissimilar names (check by eye):")
        print(low_sim[["esd_name", "fd_name", "n", "share", "name_sim"]].to_string(index=False))

    fd_ids = esd_fd.dropna(subset=["fd_name"]).set_index("fd_name")["team_api_id"]
    fd["home_team_api_id"] = fd["fd_home"].map(fd_ids)
    fd["away_team_api_id"] = fd["fd_away"].map(fd_ids)
    fd = fd.rename(columns={"date": "fd_date"}).drop(columns=["div", "season_start"])
    merged = esd.merge(fd, on=["season", "home_team_api_id", "away_team_api_id"],
                       how="left", indicator="fd_match")
    if merged["match_api_id"].duplicated().any():
        raise ValueError("A match joined to more than one football-data row; check the team map")
    merged["fd_match"] = merged["fd_match"].eq("both")
    merged["date_diff_days"] = (merged["fd_date"] - merged["date"]).dt.days
    merged["score_agrees"] = ((merged["home_goals"] == merged["fd_home_goals"])
                              & (merged["away_goals"] == merged["fd_away_goals"]))

    id_to_fd = esd_fd.dropna(subset=["fd_name"]).set_index("team_api_id")["fd_name"]
    merged["fd_home_name"] = merged["home_team_api_id"].map(id_to_fd)
    merged["fd_away_name"] = merged["away_team_api_id"].map(id_to_fd)
    missing = ~merged["fd_match"]
    if missing.any():
        for side in ("home", "away"):
            fill = elo_for_unmatched(merged[missing], rated, side)
            merged.loc[missing, f"{side}_elo"] = merged.loc[missing, "match_api_id"].map(fill)

    merged["result"] = pd.cut(merged["home_goals"] - merged["away_goals"],
                              [-99, -0.5, 0.5, 99], labels=["A", "D", "H"])
    merged = merged.drop(columns=["fd_home", "fd_away"]).sort_values(
        ["date", "div", "match_api_id"]).reset_index(drop=True)
    merged.to_csv(PROCESSED / "matches_merged.csv", index=False)

    both_elo = merged["home_elo"].notna() & merged["away_elo"].notna()
    audit = (merged.assign(both_elo=both_elo,
                           date_off=merged["date_diff_days"].fillna(0).ne(0),
                           has_shots=merged["home_shots_target"].notna(),
                           has_b365=merged["b365_h"].notna(),
                           has_pinnacle=merged["pin_h"].notna())
             .groupby(["div", "season"])
             .agg(esd_matches=("match_api_id", "size"), fd_matched=("fd_match", "sum"),
                  score_agrees=("score_agrees", "sum"), date_off=("date_off", "sum"),
                  both_elo=("both_elo", "sum"), has_shots=("has_shots", "sum"),
                  has_b365=("has_b365", "sum"), has_pinnacle=("has_pinnacle", "sum"))
             .reset_index())
    audit.to_csv(PROCESSED / "merge_audit.csv", index=False)
    print("\nCoverage by league and season")
    print(audit.to_string(index=False))
    m = merged[merged["fd_match"]]
    print(f"\nTotal: {len(merged):,} ESD matches; {merged['fd_match'].sum():,} matched to "
          f"football-data ({merged['fd_match'].mean():.1%}); score disagreements: "
          f"{(~m['score_agrees']).sum()}; both Elo ratings: {both_elo.mean():.1%}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
