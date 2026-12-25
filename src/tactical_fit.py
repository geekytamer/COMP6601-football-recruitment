"""How well each player's style suits a club, and whether it matters."""
import re
import sqlite3
from functools import lru_cache

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from rapidfuzz import fuzz
from scipy.special import expit

from features import STYLE, unit_from_y
from models import CLASSES, FEATURE_SETS, TEST_SEASONS, block_bootstrap, fit_predict_ordered, metrics
from sources import ROOT, find_esd

OUT = ROOT / "results" / "tactical"
INTERIM = ROOT / "data" / "interim"
PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"

ROLES = ["GK", "CB", "FB", "CM", "WM", "ST", "W"]
ROLE_UNIT = {"GK": "GK", "CB": "DEF", "FB": "DEF", "CM": "MID", "WM": "MID", "ST": "FWD", "W": "FWD"}
ROLE_NAME = {"GK": "goalkeeper", "CB": "centre-back", "FB": "full-back", "CM": "central midfielder",
             "WM": "wide midfielder", "ST": "striker", "W": "winger"}
ADJACENT = {"WM": ("W",), "W": ("WM",)}
ELIGIBLE_SHARE = 0.2
WIDE_ROLES = {"LB", "RB", "LWB", "RWB", "LM", "RM", "LW", "RW", "LAM", "RAM", "LF", "RF"}

OUT_SKILLS = ["crossing", "finishing", "heading_accuracy", "short_passing", "volleys", "dribbling",
              "curve", "long_passing", "ball_control", "acceleration", "sprint_speed", "agility",
              "reactions", "balance", "shot_power", "jumping", "stamina", "strength", "long_shots",
              "aggression", "interceptions", "positioning", "vision", "marking", "standing_tackle",
              "sliding_tackle", "att_work", "def_work"]
GK_SKILLS = ["gk_diving", "gk_handling", "gk_kicking", "gk_positioning", "gk_reflexes",
             "short_passing", "long_passing", "sprint_speed"]
LABEL = {"heading_accuracy": "heading", "short_passing": "short passing", "long_passing": "long passing",
         "ball_control": "ball control", "sprint_speed": "sprint speed", "shot_power": "shot power",
         "long_shots": "long shots", "standing_tackle": "standing tackle",
         "sliding_tackle": "sliding tackle", "att_work": "attacking work rate",
         "def_work": "defensive work rate", "gk_diving": "diving", "gk_handling": "handling",
         "gk_kicking": "kicking", "gk_positioning": "GK positioning", "gk_reflexes": "reflexes"}
WORK = {"low": 0.0, "medium": 1.0, "high": 2.0}

TACTIC_CLASSES = {"build_up_free_form": ("buildUpPlayPositioningClass", "Free Form"),
                  "chance_creation_free_form": ("chanceCreationPositioningClass", "Free Form"),
                  "offside_trap": ("defenceDefenderLineClass", "Offside Trap")}
TACTICS = STYLE + list(TACTIC_CLASSES)
SQUAD_SHRINK = 19
RIDGE = 300.0


def skills_for(role: str) -> list[str]:
    return GK_SKILLS if role == "GK" else OUT_SKILLS


def label(s: str) -> str:
    return LABEL.get(s, s.replace("_", " "))


def season_of_window(when: pd.Timestamp) -> str:
    return f"{when.year - 1}/{when.year}"


def season_end(season: str) -> pd.Timestamp:
    return pd.Timestamp(f"{season[5:]}-07-01")


def eligible_from_shares(s: pd.Series) -> tuple:
    roles = set(s[s >= ELIGIBLE_SHARE].index) | {s.idxmax()}
    for r in list(roles):
        roles |= set(ADJACENT.get(r, ()))
    return tuple(r for r in ROLES if r in roles)


def role_from_xy(x, y) -> np.ndarray:
    unit = unit_from_y(pd.Series(np.asarray(y, float))).values
    d = np.abs(np.asarray(x, float) - 5)
    y = np.asarray(y, float)
    wide = (d >= 3) | ((unit == "FWD") & (d >= 2)) | ((unit == "MID") & (y >= 8) & (d >= 2))
    return np.select([unit == "GK", unit == "DEF", unit == "MID", unit == "FWD"],
                     [np.full(len(d), "GK"), np.where(wide, "FB", "CB"), np.where(wide, "WM", "CM"),
                      np.where(wide, "W", "ST")], "NA")


def load_attributes(con) -> pd.DataFrame:
    cols = sorted(set(OUT_SKILLS + GK_SKILLS) - {"att_work", "def_work"})
    pa = pd.read_sql_query(
        f"SELECT player_api_id, date, overall_rating, potential, attacking_work_rate, "
        f"defensive_work_rate, {', '.join(cols)} FROM Player_Attributes "
        f"WHERE overall_rating IS NOT NULL", con, parse_dates=["date"])
    pa["att_work"] = pa.pop("attacking_work_rate").map(WORK)
    pa["def_work"] = pa.pop("defensive_work_rate").map(WORK)
    return pa.sort_values("date").reset_index(drop=True)


def load_tactics(con) -> pd.DataFrame:
    ta = pd.read_sql_query("SELECT * FROM Team_Attributes", con, parse_dates=["date"])
    out = ta[["team_api_id", "date"]].copy()
    for s in STYLE:
        out[s] = (ta[s] - 50) / 10
    for k, (col, val) in TACTIC_CLASSES.items():
        out[k] = (ta[col] == val).astype(float)
    return out.sort_values("date").reset_index(drop=True)


EVENT_STYLE = ["possession", "crosses", "shots_for", "shots_against", "corners", "fouls", "yellows"]
EVENT_LABEL = {"possession": "possession", "crosses": "crosses", "shots_for": "shots",
               "shots_against": "shots conceded", "corners": "corners", "fouls": "fouls committed",
               "yellows": "yellow cards"}


def _xml_events(con) -> pd.DataFrame:
    m = pd.read_sql_query(
        "SELECT match_api_id, home_team_api_id, away_team_api_id, possession, \"cross\" AS crs "
        "FROM Match WHERE season >= '2010/2011' AND length(possession) > 20", con)
    rows = []
    for r in m.itertuples():
        hp = re.findall(r"<homepos>(\d+)</homepos>", r.possession)
        ap = re.findall(r"<awaypos>(\d+)</awaypos>", r.possession)
        if not hp or not ap:
            continue
        crosses = {r.home_team_api_id: 0, r.away_team_api_id: 0}
        for v in re.findall(r"<value>(.*?)</value>", r.crs or "", flags=re.S):
            t = re.search(r"<type>(\w+)</type>", v)
            tm = re.search(r"<team>(\d+)</team>", v)
            if t and tm and t.group(1) == "cross" and int(tm.group(1)) in crosses:
                crosses[int(tm.group(1))] += 1
        rows.append((r.match_api_id, "home", float(hp[-1]), crosses[r.home_team_api_id]))
        rows.append((r.match_api_id, "away", float(ap[-1]), crosses[r.away_team_api_id]))
    return pd.DataFrame(rows, columns=["match_api_id", "side", "possession", "crosses"])


@lru_cache(maxsize=1)
def club_season_style() -> pd.DataFrame:
    mm = pd.read_csv(PROCESSED / "matches_merged.csv")
    long = []
    for side, opp in (("home", "away"), ("away", "home")):
        long.append(pd.DataFrame({
            "match_api_id": mm["match_api_id"], "side": side, "season": mm["season"], "div": mm["div"],
            "team_api_id": mm[f"{side}_team_api_id"], "elo": mm[f"{side}_elo"],
            "shots_for": mm[f"{side}_shots"], "shots_against": mm[f"{opp}_shots"],
            "corners": mm[f"{side}_corners"], "fouls": mm[f"{side}_fouls"], "yellows": mm[f"{side}_yellow"]}))
    long = pd.concat(long)
    with sqlite3.connect(find_esd()) as con:
        ev = _xml_events(con)
    long = long.merge(ev, on=["match_api_id", "side"], how="left")
    g = long.groupby(["team_api_id", "season", "div"])
    cs = g[["elo"] + EVENT_STYLE].mean()
    n_ev = g["possession"].count()
    cs.loc[n_ev < 10, ["possession", "crosses"]] = np.nan
    cs = cs.reset_index()
    out = cs[["team_api_id", "season", "div"]].copy()
    for v in EVENT_STYLE:
        res = pd.Series(np.nan, index=cs.index)
        for _, grp in cs.dropna(subset=[v]).groupby(["div", "season"]):
            if len(grp) < 8:
                continue
            X = sm.add_constant(grp["elo"] - grp["elo"].mean())
            r = sm.OLS(grp[v], X).fit().resid
            res.loc[grp.index] = r / r.std()
        out[v] = res
    out = out.sort_values(["team_api_id", "season"])
    out[["possession", "crosses"]] = out.groupby("team_api_id")[["possession", "crosses"]].ffill()
    out["has_events"] = cs.loc[out.index, "possession"].notna()
    return out.fillna({v: 0.0 for v in EVENT_STYLE}).reset_index(drop=True)


STYLE_COLS = TACTICS + EVENT_STYLE


def club_style_table(tac: pd.DataFrame, seasons) -> pd.DataFrame:
    st = season_tactics(tac, seasons)
    ev = club_season_style()[["team_api_id", "season"] + EVENT_STYLE]
    return st.merge(ev, on=["team_api_id", "season"], how="left").fillna({v: 0.0 for v in EVENT_STYLE})


def style_text(x: pd.Series, k: int = 3) -> str:
    names = {**{c: label(c) for c in TACTICS}, **{c: EVENT_LABEL[c] for c in EVENT_STYLE},
             "buildUpPlaySpeed": "FIFA build-up speed", "buildUpPlayPassing": "FIFA build-up passing",
             "chanceCreationPassing": "FIFA creative passing", "chanceCreationCrossing": "FIFA crossing",
             "chanceCreationShooting": "FIFA shooting", "defencePressure": "FIFA pressing",
             "defenceAggression": "FIFA aggression", "defenceTeamWidth": "FIFA width"}
    ev = x[EVENT_STYLE]
    top = ev.reindex(ev.abs().sort_values(ascending=False).index[:k])
    return ", ".join(f"{names[c]} {v:+.1f}" for c, v in top.items())


def tactics_at(tac: pd.DataFrame, when: pd.Timestamp, max_days: int = 600) -> pd.DataFrame:
    t = tac[(tac["date"] < when) & (tac["date"] >= when - pd.Timedelta(days=max_days))]
    return t.drop_duplicates("team_api_id", keep="last").set_index("team_api_id")[TACTICS]


def attributes_at(pa: pd.DataFrame, when: pd.Timestamp, max_days: int = 730) -> pd.DataFrame:
    a = pa[(pa["date"] < when) & (pa["date"] >= when - pd.Timedelta(days=max_days))]
    return a.groupby("player_api_id").last()


@lru_cache(maxsize=1)
def load_all():
    lu = pd.read_csv(INTERIM / "lineups.csv", parse_dates=["date"]).dropna(subset=["player_api_id", "y"])
    lu["player_api_id"] = lu["player_api_id"].astype("int64")
    lu["role"] = role_from_xy(lu["x"], lu["y"])
    with sqlite3.connect(find_esd()) as con:
        pa = load_attributes(con)
        tac = load_tactics(con)
    slots = pd.merge_asof(lu.sort_values("date"), pa.rename(columns={"date": "rating_date"}),
                          left_on="date", right_on="rating_date", by="player_api_id",
                          allow_exact_matches=False, tolerance=pd.Timedelta(days=730))
    slots = slots.dropna(subset=["overall_rating"]).reset_index(drop=True)
    return lu, slots, pa, tac


def role_check(lu: pd.DataFrame) -> dict:
    fifa = pd.read_csv(RAW / "fifa" / "male_players_legacy.csv", low_memory=False,
                       usecols=["player_id", "fifa_version", "fifa_update_date", "club_position"])
    fifa = fifa[fifa["fifa_version"].isin([15, 16])].sort_values("fifa_update_date")
    fifa = fifa.groupby(["player_id", "fifa_version"]).first().reset_index()
    with sqlite3.connect(find_esd()) as con:
        ids = pd.read_sql_query("SELECT player_api_id, player_fifa_api_id FROM Player", con)
    x = lu[lu["season"].isin(["2014/2015", "2015/2016"])].merge(ids, on="player_api_id")
    x["fifa_version"] = np.where(x["season"] == "2014/2015", 15, 16)
    x = x.merge(fifa, left_on=["player_fifa_api_id", "fifa_version"], right_on=["player_id", "fifa_version"])
    x = x[~x["club_position"].isin(["SUB", "RES"]) & x["club_position"].notna() & (x["role"] != "GK")]
    ours = x["role"].isin(["FB", "WM", "W"])
    theirs = x["club_position"].isin(WIDE_ROLES)
    by_unit = x.assign(ok=ours == theirs).groupby(x["role"].map(ROLE_UNIT))["ok"].mean()
    return {"n_starts": len(x), "agree": (ours == theirs).mean(), **{f"agree_{k}": v for k, v in by_unit.items()}}


class StyleModel:
    def __init__(self, slots: pd.DataFrame):
        self.par = {}
        for role in ROLES:
            g = slots[slots["role"] == role]
            r = g["overall_rating"].values.astype(float)
            A = np.column_stack([np.ones(len(r)), r - 70])
            b, sd = [], []
            for s in skills_for(role):
                y = g[s].values.astype(float)
                ok = ~np.isnan(y)
                coef = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]
                b.append(coef)
                sd.append(np.std(y[ok] - A[ok] @ coef))
            self.par[role] = (np.array(b), np.array(sd))

    def z(self, df: pd.DataFrame, role: str) -> np.ndarray:
        b, sd = self.par[role]
        r = df["overall_rating"].values.astype(float)
        pred = b[:, 0][None, :] + (r - 70)[:, None] * b[:, 1][None, :]
        return np.nan_to_num((df[skills_for(role)].values.astype(float) - pred) / sd)


def club_profiles(slots: pd.DataFrame, style: StyleModel) -> dict:
    out = {}
    for role in ROLES:
        g = slots[slots["role"] == role]
        Z = pd.DataFrame(style.z(g, role), columns=skills_for(role), index=g.index)
        Z["team_api_id"], Z["season"] = g["team_api_id"].values, g["season"].values
        grp = Z.groupby(["team_api_id", "season"])
        p = grp.mean()
        p.insert(0, "n", grp.size())
        out[role] = p.reset_index()
    return out


def season_tactics(tac: pd.DataFrame, seasons) -> pd.DataFrame:
    return pd.concat([tactics_at(tac, season_end(s)).assign(season=s).reset_index() for s in seasons])


class DemandModel:
    def __init__(self, profiles: dict, st: pd.DataFrame, seasons=None, cols=STYLE_COLS):
        self.cols = list(cols)
        self.beta, self.xbar, self.n = {}, {}, {}
        st = st[["team_api_id", "season"] + self.cols]
        for role, p in profiles.items():
            d = p if seasons is None else p[p["season"].isin(seasons)]
            d = d.merge(st, on=["team_api_id", "season"])
            X, Y = d[self.cols].values, d[skills_for(role)].values
            w = d["n"].values / d["n"].mean()
            xbar = (w[:, None] * X).sum(0) / w.sum()
            Xc = X - xbar
            self.beta[role] = np.linalg.solve(Xc.T @ (w[:, None] * Xc) + RIDGE * np.eye(len(self.cols)),
                                              Xc.T @ (w[:, None] * Y))
            self.xbar[role], self.n[role] = xbar, len(d)

    def demand(self, x: np.ndarray, role: str) -> np.ndarray:
        return (np.atleast_2d(x) - self.xbar[role]) @ self.beta[role]


def demand_r2(profiles: dict, st: pd.DataFrame, seasons: list[str], cols=STYLE_COLS) -> pd.DataFrame:
    rows = []
    st = st[["team_api_id", "season"] + list(cols)]
    for role, p in profiles.items():
        d = p.merge(st, on=["team_api_id", "season"])
        d = d[d["season"].isin(seasons)]
        sse = sst = 0.0
        for s in seasons:
            tr, te = d[d["season"] != s], d[d["season"] == s]
            if te.empty or tr.empty:
                continue
            dm = DemandModel({role: p}, st, [x for x in seasons if x != s], cols)
            Y = te[skills_for(role)].values
            mu = np.average(tr[skills_for(role)].values, axis=0, weights=tr["n"])
            pred = mu + dm.demand(te[list(cols)].values, role)
            w = te["n"].values[:, None]
            sse += (w * (Y - pred) ** 2).sum()
            sst += (w * (Y - mu) ** 2).sum()
        rows.append({"role": role, "club_seasons": len(d), "r2_out_of_season": 1 - sse / sst})
    return pd.DataFrame(rows)


def explain(z: np.ndarray, d: np.ndarray, role: str, k: int = 3) -> str:
    c = z * d
    sk = skills_for(role)
    order = [i for i in np.argsort(-np.abs(c))[:k] if abs(c[i]) > 1e-6]
    word = lambda i: f"{'high' if z[i] > 0 else 'low'} {label(sk[i])}"
    pro = [word(i) for i in order if c[i] > 0]
    con = [word(i) for i in order if c[i] < 0]
    return "; ".join(filter(None, [("fits: " + ", ".join(pro)) if pro else "",
                                   ("against: " + ", ".join(con)) if con else ""]))


def demand_text(d: np.ndarray, role: str, k: int = 3) -> tuple[str, str]:
    sk = skills_for(role)
    hi = [label(sk[i]) for i in np.argsort(-d)[:k] if d[i] > 0]
    lo = [label(sk[i]) for i in np.argsort(d)[:k] if d[i] < 0]
    return ", ".join(hi), ", ".join(lo)


class TacticalContext:
    def __init__(self, when: str | pd.Timestamp):
        self.when = pd.Timestamp(when)
        self.season = season_of_window(self.when)
        lu, slots, pa, tac = load_all()
        train = slots[(slots["season"] <= self.season) & (slots["date"] < self.when)]
        self.style = StyleModel(train)
        self.seasons = sorted(train["season"].unique())
        self.profiles = club_profiles(train, self.style)
        self.cs = club_style_table(tac, self.seasons)
        self.demand_model = DemandModel(self.profiles, self.cs)
        self.club_style = self.cs[self.cs["season"] == self.season].set_index("team_api_id")[STYLE_COLS]
        self.attrs = attributes_at(pa, self.when)
        last = lu[lu["season"] == self.season]
        n_matches = last.groupby("team_api_id")["match_api_id"].nunique()
        self.role_slots = (last.groupby(["team_api_id", "role"]).size().unstack(fill_value=0)
                           .reindex(columns=ROLES, fill_value=0).div(n_matches, axis=0))
        shares = last.groupby(["player_api_id", "role"]).size().unstack(fill_value=0)
        self.role_share = shares.div(shares.sum(axis=1), axis=0).reindex(columns=ROLES, fill_value=0)
        self.last_lineups = last

    def eligible(self, player_id: int) -> tuple:
        if player_id not in self.role_share.index:
            return ()
        return eligible_from_shares(self.role_share.loc[player_id])

    def main_role(self, player_id: int) -> str:
        return self.role_share.loc[player_id].idxmax()

    def role_at_club(self, roles: tuple, team_id: int, fallback: str) -> str:
        if team_id not in self.role_slots.index:
            return fallback
        u = self.role_slots.loc[team_id, list(roles)]
        return u.idxmax() if len(u) and u.max() > 0 else fallback

    def demand(self, team_id: int, role: str) -> np.ndarray:
        if team_id not in self.club_style.index:
            return np.zeros(len(skills_for(role)))
        return self.demand_model.demand(self.club_style.loc[team_id].values, role)[0]

    def squad_profile(self, team_id: int, role: str) -> np.ndarray:
        p = self.profiles[role]
        row = p[(p["team_api_id"] == team_id) & (p["season"] == self.season)]
        if row.empty:
            return np.zeros(len(skills_for(role)))
        n = row["n"].values[0]
        return row[skills_for(role)].values[0] * n / (n + SQUAD_SHRINK)

    def fit_scale(self) -> tuple[float, float]:
        if not hasattr(self, "_scale"):
            teams = [t for t in self.role_slots.index if t in self.club_style.index]
            players = [p for p in self.role_share.index if p in self.attrs.index]
            main = self.role_share.loc[players].idxmax(axis=1)
            ft, fs = [], []
            for role, ids in main.groupby(main):
                Z = self.player_style(ids.index, role)
                D = np.stack([self.demand(t, role) for t in teams])
                Q = np.stack([self.squad_profile(t, role) for t in teams])
                ft.append((Z @ D.T).ravel())
                fs.append((Z @ Q.T).ravel())
            self._scale = (np.concatenate(ft).std(), np.concatenate(fs).std())
        return self._scale

    def player_style(self, player_ids, role: str) -> np.ndarray:
        a = self.attrs.reindex(list(player_ids))
        return self.style.z(a, role)

    def fit(self, player_ids, team_id: int, role: str) -> pd.DataFrame:
        Z = self.player_style(player_ids, role)
        d, q = self.demand(team_id, role), self.squad_profile(team_id, role)
        return pd.DataFrame({"fit_tactical": Z @ d, "fit_squad": Z @ q,
                             "fit_reasons": [explain(z, d, role) for z in Z]}, index=list(player_ids))


def _club_name(x) -> str:
    x = re.sub(r"[^a-z0-9 ]", " ", str(x).lower())
    return re.sub(r"\s+", " ", re.sub(r"\b(fc|cf|ac|as|ssc|afc|sc|club|calcio|ss|us|ud|rcd|sv|vfl|vfb|tsg)\b", " ", x)).strip()


def tm_club_map(slots: pd.DataFrame) -> pd.Series:
    links = pd.read_csv(INTERIM / "player_links.csv", usecols=["player_api_id", "tm_player_id"]).dropna()
    links["tm_player_id"] = links["tm_player_id"].astype("int64")
    v = pd.read_csv(RAW / "transfermarkt" / "player_valuations.csv.gz", parse_dates=["date"],
                    usecols=["player_id", "date", "current_club_id"])
    v = v[(v["date"].dt.month >= 9) | (v["date"].dt.month <= 5)].copy()
    y = v["date"].dt.year - (v["date"].dt.month <= 5)
    v["season"] = y.astype(str) + "/" + (y + 1).astype(str)
    s = slots[["player_api_id", "team_api_id", "season"]].drop_duplicates().merge(links, on="player_api_id")
    j = s.merge(v.rename(columns={"player_id": "tm_player_id"}), on=["tm_player_id", "season"])
    c = j.groupby(["team_api_id", "current_club_id"]).size().rename("n").reset_index()
    tr = pd.read_csv(RAW / "transfermarkt" / "transfers.csv.gz",
                     usecols=["to_club_id", "to_club_name", "from_club_id", "from_club_name"])
    names = pd.concat([tr[["to_club_id", "to_club_name"]].set_axis(["id", "name"], axis=1),
                       tr[["from_club_id", "from_club_name"]].set_axis(["id", "name"], axis=1),
                       pd.read_csv(RAW / "transfermarkt" / "clubs.csv.gz", usecols=["club_id", "name"])
                       .set_axis(["id", "name"], axis=1)]).dropna().drop_duplicates("id").set_index("id")["name"]
    with sqlite3.connect(find_esd()) as con:
        teams = pd.read_sql_query("SELECT team_api_id, team_long_name FROM Team", con
                                  ).drop_duplicates("team_api_id").set_index("team_api_id")["team_long_name"]
    c["sim"] = [fuzz.token_set_ratio(_club_name(a), _club_name(b))
                for a, b in zip(c["team_api_id"].map(teams), c["current_club_id"].map(names))]
    c = c[(c["sim"] >= 45) | (c["n"] >= 20)]
    c = c.assign(score=c["n"] + c["sim"] / 100).sort_values("score")
    c = c.drop_duplicates("team_api_id", keep="last").drop_duplicates("current_club_id", keep="last")
    return c.set_index("current_club_id")["team_api_id"]


def transfer_moves(years=range(2011, 2016)) -> pd.DataFrame:
    lu, slots, pa, tac = load_all()
    club = tm_club_map(slots)
    links = pd.read_csv(INTERIM / "player_links.csv", usecols=["player_api_id", "tm_player_id"]).dropna()
    tm2esd = pd.Series(links["player_api_id"].values, index=links["tm_player_id"].astype("int64").values)
    tm2esd = tm2esd[~tm2esd.index.duplicated()]
    tr = pd.read_csv(RAW / "transfermarkt" / "transfers.csv.gz", parse_dates=["transfer_date"])
    tr["to_team"] = tr["to_club_id"].map(club)
    tr["from_team"] = tr["from_club_id"].map(club)
    tr["player_api_id"] = tr["player_id"].map(tm2esd)
    with sqlite3.connect(find_esd()) as con:
        birthday = pd.read_sql_query("SELECT player_api_id, birthday FROM Player", con,
                                     parse_dates=["birthday"]).set_index("player_api_id")["birthday"]
    rows = []
    for Y in years:
        ctx = TacticalContext(f"{Y}-07-01")
        prev, new = f"{Y - 1}/{Y}", f"{Y}/{Y + 1}"
        win = tr[(tr["transfer_date"] >= f"{Y}-05-15") & (tr["transfer_date"] <= f"{Y}-09-05")]
        left = win.dropna(subset=["from_team", "player_api_id"])
        departed = set(zip(left["from_team"].astype(int), left["player_api_id"].astype(int)))
        win = win.sort_values("transfer_date").drop_duplicates("player_id", keep="last")
        win = win.dropna(subset=["to_team", "player_api_id"])
        teams_new = set(lu.loc[lu["season"] == new, "team_api_id"])
        teams_prev = set(ctx.role_slots.index)
        new_lu = lu[lu["season"] == new]
        starts_new = new_lu.groupby(["player_api_id", "team_api_id"]).size()
        matches_new = new_lu.groupby("team_api_id")["match_api_id"].nunique()
        last = ctx.last_lineups
        prev_starts = last.groupby("player_api_id").size()
        played_for = set(zip(last["player_api_id"], last["team_api_id"]))
        rating = ctx.attrs["overall_rating"]

        main_prev = last.groupby(["player_api_id", "team_api_id"]).size().reset_index(name="n") \
            .sort_values("n").drop_duplicates("player_api_id", keep="last").set_index("player_api_id")["team_api_id"]
        first = new_lu.groupby(["player_api_id", "team_api_id"])["date"].min().reset_index()
        first = first[first["date"] < f"{Y}-10-01"]
        first["from_team"] = first["player_api_id"].map(main_prev)
        lmoves = first[first["from_team"].notna() & (first["from_team"] != first["team_api_id"])]
        departed |= set(zip(lmoves["from_team"].astype(int), lmoves["player_api_id"].astype(int)))
        moves = [(int(t["player_api_id"]), int(t["to_team"]), t["transfer_fee"], "Transfermarkt")
                 for _, t in win.iterrows()]
        seen = {(p, team) for p, team, _, _ in moves}
        moves += [(int(r.player_api_id), int(r.team_api_id), np.nan, "line-ups")
                  for r in lmoves.itertuples() if (int(r.player_api_id), int(r.team_api_id)) not in seen]
        for p, team, fee, source in moves:
            if team not in teams_new or team not in teams_prev or (p, team) in played_for:
                continue
            if prev_starts.get(p, 0) < 5 or p not in rating.index:
                continue
            roles = ctx.eligible(p)
            role = ctx.role_at_club(roles, team, ctx.main_role(p))
            slots_r = ctx.role_slots.loc[team, list(roles)].sum()
            inc = last[(last["team_api_id"] == team) & last["role"].isin(roles)]["player_api_id"].unique()
            inc = [i for i in inc if (team, i) not in departed and i in rating.index]
            k = int(round(slots_r))
            bar = np.sort(np.concatenate([rating.loc[inc].values, np.full(max(k, 1), 60.0)]))[::-1][max(k, 1) - 1]
            f = ctx.fit([p], team, role).iloc[0]
            rows.append({
                "window": Y, "source": source, "player_api_id": p, "to_team": team, "role": role,
                "roles": "/".join(roles), "fee_eur": fee,
                "rating": rating.loc[p], "age": (ctx.when - birthday.get(p)).days / 365.25,
                "gap": rating.loc[p] - bar, "role_slots": slots_r,
                "fit_tactical": f["fit_tactical"], "fit_squad": f["fit_squad"],
                "starts_new": starts_new.get((p, team), 0), "matches_new": matches_new[team],
            })
    d = pd.DataFrame(rows)
    d["starts_share"] = d["starts_new"] / d["matches_new"]
    return d


BASE = ["gap", "gap2", "role_slots", "age_c", "age2"]


def usage_design(d: pd.DataFrame, extra: list[str]) -> pd.DataFrame:
    X = pd.DataFrame({"gap": d["gap"].clip(-15, 15), "gap2": d["gap"].clip(-15, 15) ** 2 / 10,
                      "role_slots": d["role_slots"].clip(0, 3),
                      "age_c": d["age"] - 26, "age2": (d["age"] - 26) ** 2 / 10}, index=d.index)
    if "source" in d and d["source"].nunique() > 1:
        X["lineup_source"] = (d["source"] == "line-ups").astype(float)
    for c in extra:
        X[c] = d[c]
    return sm.add_constant(X)


class UsageModel:
    def __init__(self, d: pd.DataFrame, fit_col: str = "fit_tactical"):
        self.fit_col = fit_col
        self.fit_sd = d[fit_col].std()
        dd = d.assign(fit_z=d[fit_col] / self.fit_sd)
        X = usage_design(dd, ["fit_z"])
        self.res = sm.GLM(dd["starts_share"], X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": dd["to_team"].values})

    def factor(self, fit_raw, eta0: float) -> np.ndarray:
        c = self.res.params["fit_z"]
        return expit(eta0 + c * np.asarray(fit_raw) / self.fit_sd) / expit(eta0)


def test_transfers(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = d.copy()
    for c in ("fit_tactical", "fit_squad"):
        d[c + "_z"] = d[c] / d[c].std()
    specs = {"base": [], "+ tactical fit": ["fit_tactical_z"], "+ squad fit": ["fit_squad_z"],
             "+ both": ["fit_tactical_z", "fit_squad_z"]}
    coefs, cv = [], []
    for name, extra in specs.items():
        X = usage_design(d, extra)
        res = sm.GLM(d["starts_share"], X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": d["to_team"].values})
        ci = res.conf_int()
        for v in X.columns[1:]:
            coefs.append({"model": name, "term": v, "coef": res.params[v], "ci_low": ci.loc[v, 0],
                          "ci_high": ci.loc[v, 1], "p": res.pvalues[v]})
        se = []
        for Y in sorted(d["window"].unique()):
            tr, te = d["window"] != Y, d["window"] == Y
            r = sm.GLM(d.loc[tr, "starts_share"], X[tr], family=sm.families.Binomial()).fit()
            se.append((r.predict(X[te]) - d.loc[te, "starts_share"]) ** 2)
        se = pd.concat(se)
        cv.append({"model": name, "n": len(d), "brier_lowo": se.mean(), "_se": se})
    base = cv[0]["_se"]
    rng = np.random.default_rng(7)
    teams = d["to_team"].values
    for row in cv:
        diff = (row["_se"] - base).reindex(d.index).values
        ids, inv = np.unique(teams, return_inverse=True)
        sums = np.bincount(inv, weights=diff)
        cnt = np.bincount(inv)
        draws = rng.integers(0, len(ids), size=(1000, len(ids)))
        means = sums[draws].sum(1) / cnt[draws].sum(1)
        row.update(diff_vs_base=diff.mean(), diff_ci_low=np.percentile(means, 2.5),
                   diff_ci_high=np.percentile(means, 97.5))
        del row["_se"]
    return pd.DataFrame(coefs), pd.DataFrame(cv)


def coherence_features(slots: pd.DataFrame, tac: pd.DataFrame, style: StyleModel,
                       dm: DemandModel) -> pd.DataFrame:
    s = pd.merge_asof(slots.sort_values("date"),
                      tac.rename(columns={"date": "tac_date"}).sort_values("tac_date"),
                      left_on="date", right_on="tac_date", by="team_api_id",
                      allow_exact_matches=False, tolerance=pd.Timedelta(days=600))
    s = s.dropna(subset=[TACTICS[0]])
    ev = club_season_style()[["team_api_id", "season"] + EVENT_STYLE].rename(columns={"season": "ev_season"})
    s["ev_season"] = [f"{int(x[:4]) - 1}/{x[:4]}" for x in s["season"]]
    s = s.merge(ev, on=["team_api_id", "ev_season"], how="left").fillna({v: 0.0 for v in EVENT_STYLE})
    parts = []
    for role in ROLES:
        g = s[s["role"] == role]
        if g.empty:
            continue
        f = (style.z(g, role) * dm.demand(g[STYLE_COLS].values, role)).sum(1)
        parts.append(pd.DataFrame({"match_api_id": g["match_api_id"].values, "side": g["side"].values,
                                   "fit": f}))
    c = pd.concat(parts).groupby(["match_api_id", "side"])["fit"].mean().unstack()
    return pd.DataFrame({"coh_diff": c.get("home") - c.get("away")})


def test_matches() -> tuple[pd.DataFrame, dict]:
    lu, slots, pa, tac = load_all()
    feats = pd.read_csv(PROCESSED / "features.csv", parse_dates=["date"])
    feats = feats[feats["result"].isin(CLASSES)].reset_index(drop=True)
    seasons = sorted(feats["season"].unique())
    rows, preds = [], []
    for s in TEST_SEASONS:
        train_seasons = [t for t in seasons if t < s]
        tr_slots = slots[slots["season"].isin(train_seasons)]
        style = StyleModel(tr_slots)
        prof = club_profiles(tr_slots, style)
        st = club_style_table(tac, train_seasons)
        coh = []
        for t in train_seasons + [s]:
            dm = DemandModel(prof, st, [x for x in train_seasons if x != t])
            coh.append(coherence_features(slots[slots["season"] == t], tac, style, dm))
        coh = pd.concat(coh)
        f = feats[feats["season"].isin(train_seasons + [s])].join(coh, on="match_api_id")
        tr, te = f[f["season"] < s], f[f["season"] == s]
        p0, _ = fit_predict_ordered(tr, te, FEATURE_SETS["M1a"])
        p1, res = fit_predict_ordered(tr, te, FEATURE_SETS["M1a"] + ["coh_diff"])
        k = len(FEATURE_SETS["M1a"])
        rows.append({"test_season": s, "coef_coh_per_sd": np.asarray(res.params)[k],
                     "p": np.asarray(res.pvalues)[k], "coverage": te["coh_diff"].notna().mean()})
        preds.append(pd.DataFrame({"season": s, "block": (te["div"] + te["season"] + te["stage"].astype(str)).values,
                                   "ll0": metrics(p0, te["result"])["_ll"],
                                   "ll1": metrics(p1, te["result"])["_ll"]}))
    p = pd.concat(preds)
    mean, lo, hi = block_bootstrap(p["ll1"].values - p["ll0"].values, p["block"].values)
    return pd.DataFrame(rows), {"n_test": len(p), "log_loss_M1a": p["ll0"].mean(),
                                "log_loss_M1a_coh": p["ll1"].mean(), "diff": mean, "ci_low": lo, "ci_high": hi}


def club_demand_table(ctx: TacticalContext, teams: pd.Series) -> pd.DataFrame:
    rows = []
    for t in ctx.role_slots.index:
        if t not in ctx.club_style.index:
            continue
        plays = style_text(ctx.club_style.loc[t])
        for role in ROLES:
            if ctx.role_slots.loc[t, role] < 0.5:
                continue
            hi, lo = demand_text(ctx.demand(t, role), role)
            rows.append({"club": teams.get(t), "plays_like": plays, "role": role,
                         "starters_per_match": round(ctx.role_slots.loc[t, role], 2),
                         "wants_more": hi, "wants_less": lo})
    return pd.DataFrame(rows)


def plot_usage(d: pd.DataFrame, um: UsageModel, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    z = d[um.fit_col] / um.fit_sd
    bins = pd.cut(z, [-np.inf, -1, -0.33, 0.33, 1, np.inf],
                  labels=["poor (< -1 SD)", "below", "average", "above", "strong (> +1 SD)"])
    for (lo, hi), colour, lab in (((-99, -2), "#bbbbbb", "clearly worse than incumbents"),
                                  ((-2, 2), "#2a9d8f", "about as good"),
                                  ((2, 99), "#e76f51", "clearly better")):
        sel = d["gap"].between(lo, hi, inclusive="left")
        m = d[sel].groupby(bins[sel], observed=False)["starts_share"].agg(["mean", "size"])
        ax.plot(range(len(m)), m["mean"], "o-", color=colour, label=f"{lab} (n={sel.sum()})")
    ax.set_xticks(range(5))
    ax.set_xticklabels(bins.cat.categories, fontsize=8)
    ax.set_xlabel("Tactical fit with the new club")
    ax.set_ylabel("Share of league matches started, first season")
    ax.set_title("Do signings who fit the club's tactics play more?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lu, slots, pa, tac = load_all()
    rc = role_check(lu)
    print(f"roles from coordinates vs FIFA 15/16 team sheets (wide vs central, outfield): "
          f"{rc['agree']:.1%} of {rc['n_starts']:,} starts agree "
          f"(DEF {rc['agree_DEF']:.1%}, MID {rc['agree_MID']:.1%}, FWD {rc['agree_FWD']:.1%})")
    print("starts by role:", lu["role"].value_counts().to_dict())

    ctx = TacticalContext("2015-07-01")
    r2 = pd.concat([demand_r2(ctx.profiles, ctx.cs, ctx.seasons, cols).assign(source=name)
                    for name, cols in (("FIFA tactics", TACTICS), ("match events", EVENT_STYLE),
                                       ("both", STYLE_COLS))])
    r2 = r2.pivot(index="role", columns="source", values="r2_out_of_season").reindex(ROLES)
    r2.round(3).to_csv(OUT / "demand_r2.csv")
    print("\n=== Does the way a club plays predict the style of players it starts in each role? ===")
    print(f"(leave-one-season-out R2 pooled over skills, ridge {RIDGE:.0f}, "
          f"seasons {ctx.seasons[0]}-{ctx.seasons[-1]})")
    print(r2.round(3).to_string())
    with sqlite3.connect(find_esd()) as con:
        teams = pd.read_sql_query("SELECT team_api_id, team_long_name FROM Team", con
                                  ).set_index("team_api_id")["team_long_name"]
    cd = club_demand_table(ctx, teams)
    cd.to_csv(OUT / "club_demands_2015.csv", index=False)
    print("\nexample demands (2015 window):")
    print(cd[cd["club"].isin(["Liverpool", "Leicester City", "FC Barcelona", "Juventus"])].to_string(index=False))

    print("\n=== Test A: real transfers, summers 2011-2015 ===")
    d = transfer_moves()
    d.to_csv(OUT / "transfer_moves.csv", index=False)
    allc, allcv = [], []
    for name, sub in (("Transfermarkt: every summer signing", d[d["source"] == "Transfermarkt"]),
                      ("line-ups: summer signings who started", d[d["source"] == "line-ups"]),
                      ("both", d)):
        sub = sub.reset_index(drop=True)
        coefs, cv = test_transfers(sub)
        allc.append(coefs.assign(sample=name))
        allcv.append(cv.assign(sample=name))
        b = coefs[coefs["model"] == "+ both"].set_index("term")
        print(f"{name}: {len(sub):,} moves, mean share started {sub['starts_share'].mean():.2f}, "
              f"none {(sub['starts_new'] == 0).mean():.1%}")
        for t in ("gap", "role_slots", "fit_tactical_z", "fit_squad_z"):
            print(f"   {t:15s} {b.loc[t, 'coef']:+.3f} ({b.loc[t, 'ci_low']:+.3f} to "
                  f"{b.loc[t, 'ci_high']:+.3f}), p {b.loc[t, 'p']:.3f}")
        print("   leave-one-window-out Brier vs base: " +
              "; ".join(f"{r.model} {r.diff_vs_base:+.5f} ({r.diff_ci_low:+.5f} to {r.diff_ci_high:+.5f})"
                        for r in cv.itertuples() if r.model != "base"))
    pd.concat(allc).round(4).to_csv(OUT / "transfer_test_coefficients.csv", index=False)
    pd.concat(allcv).round(5).to_csv(OUT / "transfer_test_cv.csv", index=False)
    um = UsageModel(d)
    plot_usage(d, um, OUT / "transfer_fit_vs_starts.png")

    print("\n=== Test B: XI tactical coherence in match forecasts (walk-forward) ===")
    per_season, summary = test_matches()
    per_season.round(4).to_csv(OUT / "coherence_by_season.csv", index=False)
    pd.DataFrame([summary]).round(5).to_csv(OUT / "coherence_test.csv", index=False)
    print(per_season.round(4).to_string(index=False))
    print({k: round(v, 5) if isinstance(v, float) else v for k, v in summary.items()})


if __name__ == "__main__":
    main()
