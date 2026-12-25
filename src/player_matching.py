"""Match players between FIFA and Transfermarkt by birth date and name."""
import re
import unicodedata

import pandas as pd
from rapidfuzz import fuzz

from sources import ROOT


def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", s)).strip()


def name_score(left_names: list[str], right_names: list[str], right_surname: str,
               right_first: str = "", need_initial: bool = False) -> float:
    best = max((fuzz.token_set_ratio(a, b) for a in left_names for b in right_names if a and b),
               default=0.0)
    if len(right_surname) >= 4:
        for a in left_names:
            words = a.split()
            if right_surname in words[1:]:
                if need_initial and not (right_first and words[0][:1] == right_first[:1]):
                    continue
                best = max(best, 90.0)
    return best


def _prepare(df: pd.DataFrame, id_col: str, name_cols: list[str], dob_col: str,
             surname_col: str | None, first_col: str | None = None) -> pd.DataFrame:
    out = pd.DataFrame({"id": df[id_col].values})
    out["names"] = [[norm(v) for v in row if isinstance(v, str)] for row in df[name_cols].values]
    out["surname"] = df[surname_col].map(norm).values if surname_col else ""
    out["first"] = df[first_col].map(norm).values if first_col else ""
    out["dob"] = pd.to_datetime(df[dob_col], errors="coerce").dt.normalize().values
    return out.dropna(subset=["dob"])


def _alt_dobs(d: pd.Timestamp) -> list[pd.Timestamp]:
    alts = [d - pd.Timedelta(days=1), d + pd.Timedelta(days=1)]
    if d.day <= 12 and d.day != d.month:
        try:
            alts.append(d.replace(month=d.day, day=d.month))
        except ValueError:
            pass
    return alts


def _pick(cands: pd.DataFrame, min_score: float) -> pd.DataFrame:
    cands = cands.sort_values("score", ascending=False)
    g = cands.groupby("left_id")
    top = g.head(1).set_index("left_id")
    second = g["score"].apply(lambda s: s.iloc[1] if len(s) > 1 else 0.0)
    top["runner_up"] = second
    return top[(top["score"] >= min_score) & (top["score"] - top["runner_up"] >= 10)]


def _score_pairs(pairs: pd.DataFrame, need_initial: bool) -> pd.DataFrame:
    pairs["score"] = [name_score(ln, rn, rs, rf, need_initial) for ln, rn, rs, rf
                      in zip(pairs["names_l"], pairs["names_r"], pairs["surname_r"], pairs["first_r"])]
    return pairs.rename(columns={"id_l": "left_id", "id_r": "right_id"})


def match_players(left: pd.DataFrame, right: pd.DataFrame, *, left_id: str, left_names: list[str],
                  left_dob: str, right_id: str, right_names: list[str], right_dob: str,
                  right_surname: str | None = None, right_first: str | None = None) -> pd.DataFrame:
    L = _prepare(left, left_id, left_names, left_dob, None)
    R = _prepare(right, right_id, right_names, right_dob, right_surname, right_first)

    exact = _score_pairs(L.merge(R, on="dob", suffixes=("_l", "_r")), need_initial=False)
    m1 = _pick(exact, 80).assign(method="dob_exact")

    rest = L[~L["id"].isin(m1.index)]
    alt = rest.assign(dob=rest["dob"].map(_alt_dobs)).explode("dob")
    alt["dob"] = pd.to_datetime(alt["dob"])
    near = _score_pairs(alt.merge(R, on="dob", suffixes=("_l", "_r")), need_initial=True)
    m2 = _pick(near, 90).assign(method="dob_near") if len(near) else m1.iloc[:0]

    out = pd.concat([m1, m2])[["right_id", "score", "runner_up", "method"]]
    dup = out["right_id"].duplicated(keep=False)
    if dup.any():
        print(f"dropping {dup.sum()} matches that share a target player")
    return out[~dup].reset_index().rename(columns={"index": "left_id"})


if __name__ == "__main__":
    raw = ROOT / "data" / "raw"
    fifa = pd.read_csv(raw / "fifa" / "male_players_legacy.csv", low_memory=False,
                       usecols=["player_id", "fifa_version", "league_id", "long_name",
                                "short_name", "dob", "club_position", "club_name"])
    fifa = fifa[(fifa["fifa_version"] == 16) & fifa["league_id"].isin([13, 53, 19, 31, 16])]
    tm = pd.read_csv(raw / "transfermarkt" / "players.csv.gz", encoding="utf-8",
                     encoding_errors="replace",
                     usecols=["player_id", "name", "first_name", "last_name", "date_of_birth"])
    m = match_players(fifa, tm, left_id="player_id", left_names=["long_name", "short_name"],
                      left_dob="dob", right_id="player_id", right_names=["name"],
                      right_dob="date_of_birth", right_surname="last_name",
                      right_first="first_name")
    starters = fifa[~fifa["club_position"].isin(["SUB", "RES"])]["player_id"]
    print(f"FIFA 16 top-5 players: {len(fifa):,}  matched: {len(m):,} ({len(m) / len(fifa):.1%})  "
          f"starters matched: {starters.isin(m['left_id']).mean():.1%}")
    print(m["method"].value_counts().to_string())
