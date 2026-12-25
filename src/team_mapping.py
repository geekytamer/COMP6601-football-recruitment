"""Link team names between sources from their shared fixtures."""
import re
import unicodedata

import pandas as pd
from rapidfuzz import fuzz


def _norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def map_esd_to_fd(esd: pd.DataFrame, fd: pd.DataFrame) -> pd.DataFrame:
    j = esd.merge(
        fd, left_on=["div", "season", "date", "home_goals", "away_goals"],
        right_on=["div", "season", "date", "fd_home_goals", "fd_away_goals"])
    cols = ["team_api_id", "esd_name", "fd_name"]
    pairs = pd.concat([
        j[["home_team_api_id", "home_team", "fd_home"]].set_axis(cols, axis=1),
        j[["away_team_api_id", "away_team", "fd_away"]].set_axis(cols, axis=1),
    ])
    counts = pairs.value_counts().rename("n").reset_index()
    counts["share"] = counts["n"] / counts.groupby("team_api_id")["n"].transform("sum")
    counts = counts.sort_values("n", ascending=False)
    runner_up = counts.groupby("team_api_id")["n"].apply(lambda s: s.iloc[1] if len(s) > 1 else 0)
    best = counts.drop_duplicates("team_api_id").copy()
    best["runner_up_n"] = best["team_api_id"].map(runner_up)
    best["name_sim"] = [fuzz.WRatio(_norm(a), _norm(b))
                        for a, b in zip(best["esd_name"], best["fd_name"])]

    flags = []
    dup_fd = best["fd_name"].duplicated(keep=False)
    for n, n2, dup in zip(best["n"], best["runner_up_n"], dup_fd):
        f = []
        if n < 3 * n2:
            f.append("weak_margin")
        if dup:
            f.append("fd_name_used_twice")
        flags.append(";".join(f))
    best["flag"] = flags

    all_ids = set(esd["home_team_api_id"]) | set(esd["away_team_api_id"])
    unmapped = sorted(all_ids - set(best["team_api_id"]))
    if unmapped:
        names = (esd.loc[esd["home_team_api_id"].isin(unmapped), ["home_team_api_id", "home_team"]]
                 .drop_duplicates().set_index("home_team_api_id")["home_team"])
        print(f"WARNING: {len(unmapped)} ESD teams never matched a fixture: {list(names)}")
        extra = pd.DataFrame({"team_api_id": unmapped, "esd_name": names.reindex(unmapped).values,
                              "fd_name": None, "n": 0, "share": 0.0, "runner_up_n": 0, "name_sim": 0.0,
                              "flag": "unmapped"})
        best = pd.concat([best, extra], ignore_index=True)
    return best.sort_values("esd_name").reset_index(drop=True)
