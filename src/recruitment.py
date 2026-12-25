"""Whom should a club sign? Replay last season with every candidate."""
import sqlite3
import sys
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.special import expit
from statsmodels.miscmodels.ordinal_model import OrderedModel

from features import UNITS, summarise_squads, unit_from_y
from models import CLASSES, FEATURE_SETS, LEAGUES
from sources import ROOT, find_esd
from tactical_fit import (ROLE_NAME, ROLES, TacticalContext, demand_text, eligible_from_shares,
                          role_from_xy, style_text)

PROCESSED = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "recruitment"

CONTEXT = ["elo_diff", "form_pts_diff", "form_gd_diff", "form_sotd_diff"]
SQUAD = ["ovr", "GK_rel", "DEF_rel", "MID_rel", "FWD_rel", "weakest_rel"]
MIN_STARTS = 10
RATING_MAX_AGE_DAYS = 730
HORIZON = 3
REALISTIC_MARGIN = 1.0
EXAMPLE_CLUBS = ["Liverpool", "Chelsea", "Leicester City", "Valencia CF"]
BUDGETS_EUR_M = [25, 50, 100, 200]   # total cost: fees + wages over the contract
MIN_FIT_Z = -1.0
FIT_LABELS = [(1.0, "strong"), (0.33, "good"), (-0.33, "neutral"), (MIN_FIT_Z, "weak"), (-np.inf, "misfit")]


class DecisionModel:
    def __init__(self, train: pd.DataFrame, cols: list[str]):
        self.cols = cols
        X = train[cols].astype(float)
        self.mu, self.sd = X.mean().values, X.std().replace(0, 1).values
        Z = np.nan_to_num((X.values - self.mu) / self.sd)
        y = pd.Series(pd.Categorical(train["result"], categories=CLASSES, ordered=True))
        self.res = OrderedModel(y, np.hstack([Z, self.dummies(train["div"].values)]),
                                distr="logit").fit(method="bfgs", disp=False, maxiter=5000)
        p = np.asarray(self.res.params)
        k = len(cols) + len(LEAGUES)
        self.beta, self.cov = p[:k], np.asarray(self.res.cov_params())[:k, :k]
        self.cuts = self.res.model.transform_threshold_params(p)[1:-1]

    @staticmethod
    def dummies(div: np.ndarray) -> np.ndarray:
        return np.stack([div == d for d in LEAGUES], axis=-1).astype(float)

    def eta(self, F: np.ndarray, div: np.ndarray) -> np.ndarray:
        Z = np.nan_to_num((F - self.mu) / self.sd)
        D = self.dummies(np.broadcast_to(div, F.shape[:-1]))
        return Z @ self.beta[:len(self.cols)] + D @ self.beta[len(self.cols):]

    def probs(self, eta: np.ndarray) -> np.ndarray:
        c1, c2 = expit(self.cuts[0] - eta), expit(self.cuts[1] - eta)
        return np.stack([c1, c2 - c1, 1 - c2], axis=-1)

    def exp_points(self, F, div, home) -> np.ndarray:
        p = self.probs(self.eta(F, div))
        return np.where(home, 3 * p[..., 2], 3 * p[..., 0]) + p[..., 1]


def ratings_at(con, when: pd.Timestamp, max_age_days: int = RATING_MAX_AGE_DAYS) -> pd.DataFrame:
    pa = pd.read_sql_query(
        "SELECT player_api_id, date, overall_rating, potential FROM Player_Attributes "
        "WHERE overall_rating IS NOT NULL AND date < ?", con, params=[str(when.date())],
        parse_dates=["date"])
    pa = pa.sort_values("date").groupby("player_api_id").last().reset_index()
    return pa[pa["date"] >= when - pd.Timedelta(days=max_age_days)]


class AgeingModel:
    FIRST_YEAR, MIN_AGE, MAX_AGE, SURV_MAX_AGE = 2008, 18, 35, 37

    def __init__(self, con, birthday: pd.Series, until: pd.Timestamp):
        pa = pd.read_sql_query("SELECT player_api_id, date, overall_rating, potential FROM "
                               "Player_Attributes WHERE overall_rating IS NOT NULL", con,
                               parse_dates=["date"]).sort_values("date")
        rows, alive = [], []
        for y in range(self.FIRST_YEAR, until.year):
            w0, w1 = pd.Timestamp(f"{y}-07-01"), pd.Timestamp(f"{y + 1}-07-01")
            a = pa[(pa["date"] < w0) & (pa["date"] >= w0 - pd.Timedelta(days=365))].groupby("player_api_id").last()
            a["age"] = (w0 - a.index.map(birthday)).days / 365.25
            b = pa[(pa["date"] < w1) & (pa["date"] >= w0)].groupby("player_api_id").last()
            j = a.join(b, rsuffix="_next", how="inner")
            j["year"] = y
            rows.append(j.dropna(subset=["age"]))
            if w1 + pd.Timedelta(days=60) <= until:
                later = set(pa[(pa["date"] >= w0) & (pa["date"] < w1 + pd.Timedelta(days=60))]["player_api_id"])
                g = a[(a["overall_rating"] >= 75) & a["age"].notna()]
                alive.append(pd.DataFrame({"age": g["age"].values, "alive": g.index.isin(later)}))
        d = pd.concat(rows)
        y = d["overall_rating_next"] - d["overall_rating"]
        X = self.design(d["overall_rating"], d["potential"], d["age"])
        years = pd.get_dummies(d["year"], prefix="y", drop_first=True, dtype=float)
        fit = sm.OLS(y.values, np.hstack([X, years.values])).fit()
        k = X.shape[1]
        self.coef = fit.params[:k].copy()
        self.coef[0] += fit.params[k:].sum() / (years.shape[1] + 1)
        self.n_pairs, self.r2 = len(d), fit.rsquared
        ages = range(self.MIN_AGE, self.MAX_AGE + 1)
        self.curve = pd.DataFrame({r: [self.step(np.array([float(r)]), np.array([float(r)]), np.array([a]))[0]
                                       for a in ages] for r in (70, 85)}, index=ages)
        s = pd.concat(alive)
        s["a"] = np.clip(np.floor(s["age"]), self.MIN_AGE, self.SURV_MAX_AGE).astype(int)
        grp = s.groupby("a")["alive"].agg(["sum", "count"])
        self.yearly_survival = ((grp["sum"] + 1) / (grp["count"] + 2)).reindex(
            range(self.MIN_AGE, self.SURV_MAX_AGE + 1)).ffill().bfill()

    def availability(self, age, season: int) -> np.ndarray:
        age = np.asarray(age, float)
        p = np.ones(len(age))
        for k in range(season - 1):
            a = np.clip(np.floor(age + k), self.MIN_AGE, self.SURV_MAX_AGE).astype(int)
            p *= self.yearly_survival.loc[a].values
        return p

    @classmethod
    def design(cls, rating, potential, age) -> np.ndarray:
        rating, potential, age = (np.asarray(v, float) for v in (rating, potential, age))
        a = np.clip(np.floor(age), cls.MIN_AGE, cls.MAX_AGE).astype(int)
        ages = np.stack([a == k for k in range(cls.MIN_AGE + 1, cls.MAX_AGE + 1)], -1).astype(float)
        gap = np.nan_to_num(potential - rating)
        return np.column_stack([np.ones(len(rating)), ages, rating - 70, np.maximum(rating - 80, 0), gap])

    def step(self, rating, potential, age) -> np.ndarray:
        return self.design(rating, potential, age) @ self.coef

    def project(self, rating, potential, age, years: float) -> np.ndarray:
        r = np.asarray(rating, float).copy()
        age = np.asarray(age, float)
        whole = int(years)
        for k in range(whole):
            r = r + self.step(r, potential, age + k)
        if years > whole:
            r = r + (years - whole) * self.step(r, potential, age + whole)
        return np.clip(r, 40, 99)


def market_values_at(when: pd.Timestamp) -> pd.DataFrame:
    v = pd.read_csv(RAW / "transfermarkt" / "player_valuations.csv.gz", parse_dates=["date"],
                    usecols=["player_id", "date", "market_value_in_eur"])
    v = v[(v["date"] < when) & (v["date"] >= when - pd.Timedelta(days=365))]
    v = v.sort_values("date").groupby("player_id").last().reset_index()
    return v.rename(columns={"player_id": "tm_player_id", "date": "value_date",
                             "market_value_in_eur": "value_eur"})


def season_before(when: pd.Timestamp) -> str:
    return f"{when.year - 1}/{when.year}"


class Window:
    def __init__(self, when: str):
        self.when = pd.Timestamp(when)
        self.season = season_before(self.when)
        feats = pd.read_csv(PROCESSED / "features.csv", parse_dates=["date"])
        feats = feats[feats["result"].isin(CLASSES)]
        self.train = feats[feats["season"] <= self.season].reset_index(drop=True)
        lu = pd.read_csv(INTERIM / "lineups.csv", parse_dates=["date"]).dropna(subset=["player_api_id"])
        lu["player_api_id"] = lu["player_api_id"].astype("int64")
        with sqlite3.connect(find_esd()) as con:
            self.rat = ratings_at(con, self.when)
            players = pd.read_sql_query("SELECT player_api_id, player_name, birthday FROM Player",
                                        con, parse_dates=["birthday"])
            self.teams = pd.read_sql_query("SELECT team_api_id, team_long_name FROM Team", con
                                           ).set_index("team_api_id")["team_long_name"]
            self.players = players.set_index("player_api_id")
            self.ageing = AgeingModel(con, self.players["birthday"], self.when)
        self.rat["age"] = (self.when - self.rat["player_api_id"].map(self.players["birthday"])).dt.days / 365.25
        self.rat = self.rat.dropna(subset=["age"]).set_index("player_api_id")
        self.all_lineups = lu
        self.fixtures = feats[feats["season"] == self.season][
            ["match_api_id", "div", "date", "home_team_api_id", "away_team_api_id", "result"] + CONTEXT]
        self._frames = {}
        self.lu, self.matches = self.frames(0.0)
        q = pd.concat([self.matches[["home_team_api_id", "home_ovr"]].set_axis(["team", "q"], axis=1),
                       self.matches[["away_team_api_id", "away_ovr"]].set_axis(["team", "q"], axis=1)])
        self.club_quality = q.groupby("team")["q"].mean()

    def projected(self, years: float) -> pd.Series:
        r = self.rat
        if years == 0:
            return r["overall_rating"].astype(float)
        return pd.Series(self.ageing.project(r["overall_rating"], r["potential"], r["age"], years),
                         index=r.index)

    def frames(self, years: float):
        if years not in self._frames:
            lu = self.all_lineups[self.all_lineups["season"] == self.season].copy()
            lu["overall_rating"] = lu["player_api_id"].map(self.projected(years))
            lu["unit"] = unit_from_y(lu["y"])
            lu["role"] = role_from_xy(lu["x"], lu["y"])
            sq = summarise_squads(lu[lu["overall_rating"].notna()])
            m = self.fixtures
            for side in ("home", "away"):
                s = sq[sq["side"] == side].set_index("match_api_id")[SQUAD]
                m = m.join(s.add_prefix(f"{side}_"), on="match_api_id")
            self._frames[years] = (lu, m.reset_index(drop=True))
        return self._frames[years]

    def team_id(self, name: str) -> int:
        hits = self.teams[self.teams == name]
        if hits.empty:
            raise KeyError(f"no team named {name!r}")
        ids = set(self.matches["home_team_api_id"]) | set(self.matches["away_team_api_id"])
        hits = [t for t in hits.index if t in ids]
        if not hits:
            raise KeyError(f"{name} did not play in {self.season}")
        return hits[0]

    def candidates(self) -> pd.DataFrame:
        lu = self.lu[self.lu["overall_rating"].notna()]
        starts = lu.groupby(["player_api_id", "team_api_id"]).size().rename("starts").reset_index()
        starts = starts.sort_values("starts").groupby("player_api_id").last()
        unit = lu.groupby("player_api_id")["unit"].agg(lambda s: s.value_counts().index[0])
        total = lu.groupby("player_api_id").size().rename("starts_total")
        shares = lu.groupby(["player_api_id", "role"]).size().unstack(fill_value=0).reindex(columns=ROLES, fill_value=0)
        shares = shares.div(shares.sum(axis=1), axis=0)
        roles = shares.apply(eligible_from_shares, axis=1).map("/".join).rename("roles")
        c = starts.join(unit).join(total).join(roles).join(shares.idxmax(axis=1).rename("role"))
        c = c[c["starts_total"] >= MIN_STARTS].reset_index()
        c = c.merge(self.rat[["overall_rating", "potential"]].reset_index(), on="player_api_id")
        links = pd.read_csv(INTERIM / "player_links.csv", usecols=["player_api_id", "tm_player_id"])
        c = c.merge(links.dropna(), on="player_api_id")
        c["tm_player_id"] = c["tm_player_id"].astype("int64")
        c = c.merge(market_values_at(self.when), on="tm_player_id")
        c = c[c["value_eur"] > 0]
        c["name"] = c["player_api_id"].map(self.players["player_name"])
        c["age"] = ((self.when - c["player_api_id"].map(self.players["birthday"])).dt.days / 365.25).round(1)
        c["club_now"] = c["team_api_id"].map(self.teams)
        c["club_now_quality"] = c["team_api_id"].map(self.club_quality)
        c["value_eur_m"] = c["value_eur"] / 1e6
        for t in range(1, HORIZON + 1):
            c[f"rating_s{t}"] = c["player_api_id"].map(self.projected(t - 0.5))
            c[f"avail_s{t}"] = self.ageing.availability(c["age"], t)

        fifa = pd.read_csv(RAW / "fifa" / "male_players_legacy.csv", low_memory=False,
                           usecols=["player_id", "fifa_update_date", "wage_eur"])
        fifa = fifa[pd.to_datetime(fifa["fifa_update_date"]) < self.when].sort_values("fifa_update_date")
        wage = fifa.dropna(subset=["wage_eur"]).groupby("player_id")["wage_eur"].last()
        with sqlite3.connect(find_esd()) as con:
            ids = pd.read_sql_query("SELECT player_api_id, player_fifa_api_id FROM Player", con)
        c["wage_eur_week"] = c["player_api_id"].map(ids.set_index("player_api_id")["player_fifa_api_id"]).map(wage)
        ok = c["wage_eur_week"].notna()
        X = sm.add_constant(np.column_stack([np.log(c["value_eur"]), c["age"]]))
        fit = sm.OLS(np.log(c.loc[ok, "wage_eur_week"]), X[ok.values]).fit()
        c["wage_imputed"] = ~ok
        c.loc[~ok, "wage_eur_week"] = np.exp(fit.predict(X[~ok.values]))
        c["wages_eur_m"] = c["wage_eur_week"] * 52 * HORIZON / 1e6
        c["cost_eur_m"] = c["value_eur_m"] + c["wages_eur_m"]
        return c


class ClubReplay:
    def __init__(self, w: Window, team_id: int, model: DecisionModel, years: float = 0.0):
        self.w, self.team_id, self.model, self.years = w, team_id, model, years
        lu_all, m = w.frames(years)
        m = m[(m["home_team_api_id"] == team_id) | (m["away_team_api_id"] == team_id)].reset_index(drop=True)
        self.n_matches = len(m)
        self.home = (m["home_team_api_id"] == team_id).values
        self.div = m["div"].values
        opp = np.where(self.home[:, None], m[[f"away_{c}" for c in SQUAD]].values,
                       m[[f"home_{c}" for c in SQUAD]].values)
        self.opp = opp
        self.ctx = m[CONTEXT].values.astype(float)
        lu = lu_all[(lu_all["team_api_id"] == team_id) & lu_all["overall_rating"].notna()]
        g = lu.groupby("match_api_id")
        self.xi = [(g.get_group(mid)["overall_rating"].values.astype(float), g.get_group(mid)["unit"].values,
                    g.get_group(mid)["role"].values) if mid in g.groups else (np.array([]), np.array([]), np.array([]))
                   for mid in m["match_api_id"]]
        self.squad_ids = set(lu["player_api_id"])
        self.actual_points = np.where(self.home, np.select([m["result"] == "H", m["result"] == "D"], [3, 1], 0),
                                      np.select([m["result"] == "A", m["result"] == "D"], [3, 1], 0)).sum()

    @staticmethod
    def own_feats(r: np.ndarray, u: np.ndarray) -> np.ndarray:
        ovr = r.mean()
        means = [r[u == k].mean() if (u == k).any() else ovr for k in UNITS]
        return np.array([ovr] + [mk - ovr for mk in means] + [r.min() - ovr])

    def feature_matrix(self, own: np.ndarray) -> np.ndarray:
        sign = np.where(self.home, 1.0, -1.0)[:, None]
        diff = (own - self.opp) * sign
        full = {"ovr_diff": diff[..., 0], "weakest_rel_diff": diff[..., 5],
                **{f"{k}_rel_diff": diff[..., 1 + i] for i, k in enumerate(UNITS)},
                **{c: np.broadcast_to(self.ctx[:, i], diff.shape[:-1]) for i, c in enumerate(CONTEXT)}}
        return np.stack([full[c] for c in self.model.cols], axis=-1)

    def points(self, own: np.ndarray) -> np.ndarray:
        return self.model.exp_points(self.feature_matrix(own), self.div, self.home)

    def baseline_own(self) -> np.ndarray:
        return np.stack([self.own_feats(r, u) if len(r) else np.full(6, np.nan) for r, u, _ in self.xi])

    def baseline(self) -> float:
        own = self.baseline_own()
        ok = ~np.isnan(own[:, 0])
        return self.points(np.nan_to_num(own))[ok].sum()

    def single_gains(self, roles, ratings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        R = np.asarray(ratings, float)
        roles = list(roles)
        gain, starts = np.zeros(len(R)), np.zeros(len(R))
        for j, (r, u, ro) in enumerate(self.xi):
            el = np.isin(ro, roles)
            if not el.any():
                continue
            k = np.flatnonzero(el)[np.argmin(r[el])]
            w, unit = r[k], u[k]
            in_u = u == unit
            others = np.delete(r, k)
            new = np.maximum(R, w)
            n, n_u = len(r), in_u.sum()
            ovr = (r.sum() - w + new) / n
            own = np.empty((len(R), 6))
            own[:, 0] = ovr
            for i, kk in enumerate(UNITS):
                if kk == unit:
                    own[:, 1 + i] = (r[in_u].sum() - w + new) / n_u - ovr
                else:
                    sel = u == kk
                    own[:, 1 + i] = (r[sel].mean() if sel.any() else ovr) - ovr
            own[:, 5] = np.minimum(others.min() if len(others) else new, new) - ovr
            base = self.points_match(j, self.own_feats(r, u)[None, :])
            gain += self.points_match(j, own) - base
            starts += R > w
        return gain, starts

    def points_match(self, j: int, own: np.ndarray) -> np.ndarray:
        sign = 1.0 if self.home[j] else -1.0
        diff = (own - self.opp[j]) * sign
        full = {"ovr_diff": diff[:, 0], "weakest_rel_diff": diff[:, 5],
                **{f"{k}_rel_diff": diff[:, 1 + i] for i, k in enumerate(UNITS)},
                **{c: np.full(len(own), self.ctx[j, i]) for i, c in enumerate(CONTEXT)}}
        F = np.stack([full[c] for c in self.model.cols], axis=-1)
        return self.model.exp_points(F, self.div[j], self.home[j])

    def replay(self, signings: list[tuple[tuple, float]]) -> float:
        order = sorted(signings, key=lambda s: -s[1])
        total = 0.0
        for j, (r, u, ro) in enumerate(self.xi):
            if not len(r):
                continue
            r2 = r.copy()
            taken = np.zeros(len(r), bool)
            for roles, x in order:
                el = np.isin(ro, list(roles)) & ~taken
                if not el.any():
                    continue
                k = np.flatnonzero(el)[np.argmin(r2[el])]
                if x > r2[k]:
                    r2[k], taken[k] = x, True
            total += self.points_match(j, self.own_feats(r2, u)[None, :])[0] - \
                self.points_match(j, self.own_feats(r, u)[None, :])[0]
        return total


def club_replays(w: Window, team_id: int, model: DecisionModel, horizon: int = HORIZON) -> list:
    return [ClubReplay(w, team_id, model, t - 0.5) for t in range(1, horizon + 1)]


def horizon_gains(crs: list, c: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=c.index)
    for roles, g in c.groupby("roles"):
        for t, cr in enumerate(crs, 1):
            gain, starts = cr.single_gains(roles.split("/"), g[f"rating_s{t}"].values)
            out.loc[g.index, f"gain_s{t}"] = gain
            out.loc[g.index, f"starts_s{t}"] = starts
    out["gain"] = sum(out[f"gain_s{t}"] * c[f"avail_s{t}"] for t in range(1, len(crs) + 1))
    return out


def fit_label(z: float) -> str:
    return next(name for cut, name in FIT_LABELS if z >= cut)


def evaluate_club(w: Window, model: DecisionModel, cands: pd.DataFrame, team_id: int,
                  sensitivity: DecisionModel | None = None, horizon: int = HORIZON,
                  tc: TacticalContext | None = None) -> pd.DataFrame:
    crs = club_replays(w, team_id, model, horizon)
    c = cands[~cands["player_api_id"].isin(crs[0].squad_ids)].copy()
    h = horizon_gains(crs, c)
    c = c.join(h.drop(columns="gain").astype(float))
    c["gain_pts"] = h["gain"]
    now = ClubReplay(w, team_id, model, 0.0)
    for roles, g in c.groupby("roles"):
        c.loc[g.index, "gain_now"] = now.single_gains(roles.split("/"), g["overall_rating"].values)[0]
    if sensitivity is not None:
        c["gain_pts_M1"] = horizon_gains(club_replays(w, team_id, sensitivity, horizon), c)["gain"]
    c["pts_per_10m"] = c["gain_pts"] / c["cost_eur_m"] * 10
    c["realistic"] = c["club_now_quality"] <= w.club_quality[team_id] + REALISTIC_MARGIN
    if tc is not None:
        scale, scale_sq = tc.fit_scale()
        for roles, g in c.groupby("roles"):
            role = tc.role_at_club(tuple(roles.split("/")), team_id, g["role"].iloc[0])
            f = tc.fit(g["player_api_id"].values, team_id, role)
            c.loc[g.index, "role_at_club"] = role
            c.loc[g.index, "fit_z"] = f["fit_tactical"].values / scale
            c.loc[g.index, "fit_squad_z"] = f["fit_squad"].values / scale_sq
            c.loc[g.index, "fit_reasons"] = f["fit_reasons"].values
        c["fit_label"] = c["fit_z"].map(fit_label)
        c["fit_ok"] = c["fit_z"] >= MIN_FIT_Z
    else:
        c["fit_ok"] = True
    return c.sort_values("gain_pts", ascending=False)


def pareto(c: pd.DataFrame, cost: str = "cost_eur_m") -> pd.DataFrame:
    c = c[c["gain_pts"] > 0.05].sort_values([cost, "gain_pts"], ascending=[True, False])
    best, keep = -np.inf, []
    for i, row in c.iterrows():
        if row["gain_pts"] > best:
            keep.append(i)
            best = row["gain_pts"]
    return c.loc[keep]


def best_plan(crs: list, c: pd.DataFrame, budget_m: float, k_max: int = 3,
              per_unit: int = 8) -> dict:
    short = pd.concat([pareto(g).nlargest(per_unit, "gain_pts") for _, g in c.groupby("unit")])
    short = short[short["cost_eur_m"] <= budget_m]
    rows = list(short.itertuples())
    memo = {}

    def season_gain(t, members):
        key = (t, tuple(sorted(m.player_api_id for m in members)))
        if key not in memo:
            memo[key] = crs[t - 1].replay([(tuple(m.roles.split("/")), getattr(m, f"rating_s{t}"))
                                           for m in members])
        return memo[key]

    def expected_gain(combo):
        total = 0.0
        for t in range(1, len(crs) + 1):
            for mask in range(1, 2 ** len(combo)):
                inside = [m for i, m in enumerate(combo) if mask >> i & 1]
                p = np.prod([getattr(m, f"avail_s{t}") if mask >> i & 1 else 1 - getattr(m, f"avail_s{t}")
                             for i, m in enumerate(combo)])
                if p > 1e-9:
                    total += p * season_gain(t, inside)
        return total

    best = {"gain": 0.0, "players": [], "cost": 0.0}
    for k in range(1, k_max + 1):
        for combo in combinations(rows, k):
            cost = sum(r.cost_eur_m for r in combo)
            if cost > budget_m:
                continue
            if 1.05 * sum(r.gain_pts for r in combo) <= best["gain"]:
                continue
            g = expected_gain(combo)
            if g > best["gain"]:
                best = {"gain": g, "players": combo, "cost": cost}
    return best


def points_slope(model: DecisionModel, m: pd.DataFrame) -> float:
    F = np.stack([(m[c] if c in m else m[f"home_{c[:-5]}"] - m[f"away_{c[:-5]}"]).astype(float).values
                  for c in model.cols], axis=-1)
    eta, e = model.eta(F, m["div"].values), 1e-4
    p0, p1 = model.probs(eta), model.probs(eta + e)
    d_home = ((3 * p1[:, 2] + p1[:, 1]) - (3 * p0[:, 2] + p0[:, 1])) / e
    d_away = -((3 * p1[:, 0] + p1[:, 1]) - (3 * p0[:, 0] + p0[:, 1])) / e
    return (d_home.mean() + d_away.mean()) / 2


def implied_ppg_per_xi_point(model: DecisionModel, m: pd.DataFrame) -> float:
    i = model.cols.index("ovr_diff")
    return model.beta[i] / model.sd[i] * points_slope(model, m)


def regular_xi(w: Window, team_id: int) -> pd.DataFrame:
    xi = w.lu[(w.lu["team_api_id"] == team_id) & w.lu["overall_rating"].notna()]
    size = xi.groupby(["match_api_id", "unit"]).size().groupby("unit").mean().round().astype(int)
    use = xi.groupby(["unit", "player_api_id"]).agg(starts=("match_api_id", "size"),
                                                   rating=("overall_rating", "first")).reset_index()
    use = use.sort_values("starts", ascending=False)
    reg = pd.concat([g.head(size.get(u, 0)) for u, g in use.groupby("unit")])
    reg["name"] = reg["player_api_id"].map(w.players["player_name"])
    reg["unit"] = pd.Categorical(reg["unit"], UNITS, ordered=True)
    return reg.sort_values(["unit", "rating"], ascending=[True, False])


def mean_unit_sizes(w: Window) -> dict:
    lu = w.lu[w.lu["overall_rating"].notna()]
    return lu.groupby(["match_api_id", "side", "unit"]).size().groupby("unit").mean().to_dict()


def position_values(w: Window, m1: DecisionModel, m1a: DecisionModel) -> pd.DataFrame:
    sizes = mean_unit_sizes(w)
    n = sum(sizes.values())
    games = w.matches.groupby("home_team_api_id").size().mean() * 2
    rows = []
    for name, model in (("M1a (decision model)", m1a), ("M1 (position units)", m1)):
        s = points_slope(model, w.matches)
        for unit in UNITS:
            grad = np.zeros(len(model.beta))
            for i, c in enumerate(model.cols):
                if c == "ovr_diff":
                    grad[i] = 1 / n
                elif c.endswith("_rel_diff") and c[:-9] in UNITS:
                    grad[i] = (1 / sizes[unit] if c[:-9] == unit else 0) - 1 / n
                elif c == "weakest_rel_diff":
                    grad[i] = -1 / n
                grad[i] /= model.sd[i]
            d = grad @ model.beta
            se = np.sqrt(grad @ model.cov @ grad)
            rows.append({"model": name, "unit": unit, "starters_in_unit": round(sizes[unit], 2),
                         "pts_per_rating_point_season": d * s * games,
                         "ci_low": (d - 1.96 * se) * s * games, "ci_high": (d + 1.96 * se) * s * games})
    return pd.DataFrame(rows)


def validate_squad_change() -> tuple[pd.DataFrame, dict]:
    feats = pd.read_csv(PROCESSED / "features.csv", parse_dates=["date"])
    feats = feats[feats["result"].isin(CLASSES)]
    lu = pd.read_csv(INTERIM / "lineups.csv", parse_dates=["date"]).dropna(subset=["player_api_id"])
    lu["player_api_id"] = lu["player_api_id"].astype("int64")
    pts = pd.concat([
        pd.DataFrame({"season": feats["season"], "team": feats["home_team_api_id"], "div": feats["div"],
                      "pts": feats["result"].map({"H": 3, "D": 1, "A": 0})}),
        pd.DataFrame({"season": feats["season"], "team": feats["away_team_api_id"], "div": feats["div"],
                      "pts": feats["result"].map({"A": 3, "D": 1, "H": 0})})])
    ppg = pts.groupby(["season", "team", "div"])["pts"].mean().rename("ppg").reset_index()
    seasons = sorted(feats["season"].unique())
    rows = []
    with sqlite3.connect(find_esd()) as con:
        for prev, cur in zip(seasons[:-1], seasons[1:]):
            when = pd.Timestamp(f"{cur[:4]}-07-01")
            r = ratings_at(con, when).set_index("player_api_id")["overall_rating"]
            for s, tag in ((prev, "prev"), (cur, "cur")):
                x = lu[lu["season"] == s].assign(rating=lambda d: d["player_api_id"].map(r))
                q = x.groupby(["match_api_id", "team_api_id"])["rating"].mean().groupby("team_api_id").mean()
                rows.append(pd.DataFrame({"pair": cur, "tag": tag, "team": q.index, "q": q.values}))
    q = pd.concat(rows).pivot_table(index=["pair", "team"], columns="tag", values="q").dropna().reset_index()
    p = ppg.rename(columns={"season": "pair"})
    prev_season = dict(zip(seasons[1:], seasons[:-1]))
    q = q.merge(p, on=["pair", "team"]).rename(columns={"ppg": "ppg_cur"})
    q["prev_season"] = q["pair"].map(prev_season)
    q = q.merge(p.rename(columns={"pair": "prev_season", "ppg": "ppg_prev"})[["prev_season", "team", "ppg_prev"]],
                on=["prev_season", "team"])
    q["d_quality"] = q["cur"] - q["prev"]
    q["d_ppg"] = q["ppg_cur"] - q["ppg_prev"]
    q["ppg_prev_c"] = q["ppg_prev"] - q.groupby(["pair", "div"])["ppg_prev"].transform("mean")
    X = sm.add_constant(q[["d_quality", "ppg_prev_c"]])
    fit = sm.OLS(q["d_ppg"], X).fit(cov_type="cluster", cov_kwds={"groups": q["team"]})
    out = {"n_team_seasons": len(q), "slope_ppg_per_point": fit.params["d_quality"],
           "ci_low": fit.conf_int().loc["d_quality", 0], "ci_high": fit.conf_int().loc["d_quality", 1],
           "r2": fit.rsquared, "mean_reversion": fit.params["ppg_prev_c"], "const": fit.params["const"]}
    q["d_ppg_adjusted"] = q["d_ppg"] - fit.params["const"] - fit.params["ppg_prev_c"] * q["ppg_prev_c"]
    return q, out


SHOW = ["name", "club_now", "role_at_club", "age", "overall_rating", "rating_s3", "value_eur_m", "wages_eur_m",
        "gain_s1", "gain_pts", "gain_pts_M1", "pts_per_10m", "fit_z", "fit_label"]


def actual_signings(w: Window, team_id: int, c: pd.DataFrame) -> pd.DataFrame:
    nxt = f"{w.when.year}/{w.when.year + 1}"
    lu = w.all_lineups
    new = lu[(lu["season"] == nxt) & (lu["team_api_id"] == team_id)].groupby("player_api_id").size()
    c = c.assign(rank_gain=c["gain_pts"].rank(ascending=False, method="min"),
                 rank_value_realistic=c["pts_per_10m"].where(c["realistic"] & (c["gain_pts"] >= 1))
                 .rank(ascending=False, method="min"))
    out = c[c["player_api_id"].isin(new[new >= 5].index)].copy()
    out["starts_next"] = out["player_api_id"].map(new)
    return out


def season_points(team_id: int, season: str) -> int:
    f = pd.read_csv(PROCESSED / "features.csv", usecols=["season", "home_team_api_id",
                                                       "away_team_api_id", "result"])
    f = f[f["season"] == season]
    home = f[f["home_team_api_id"] == team_id]["result"].map({"H": 3, "D": 1, "A": 0}).sum()
    away = f[f["away_team_api_id"] == team_id]["result"].map({"A": 3, "D": 1, "H": 0}).sum()
    return int(home + away)


def main(when: str = "2015-07-01") -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    w = Window(when)
    yr = w.when.year
    print(f"window {w.when.date()}: replaying {w.season}; model trained on {len(w.train):,} matches "
          f"({w.train['season'].min()}-{w.season}); contract horizon {HORIZON} seasons")
    m1a = DecisionModel(w.train, FEATURE_SETS["M1a"])
    m1 = DecisionModel(w.train, FEATURE_SETS["M1"])
    cands = w.candidates()
    cands.to_csv(OUT / f"candidates_{yr}.csv", index=False)
    print(f"candidate pool: {len(cands):,} players (>= {MIN_STARTS} starts in {w.season}, "
          f"FIFA rating and Transfermarkt value before the window); "
          f"by unit {cands['unit'].value_counts().to_dict()}")
    tc = TacticalContext(w.when)
    sc = tc.fit_scale()
    print(f"tactical context: style and demand models fitted on {tc.seasons[0]}-{tc.seasons[-1]}; "
          f"fit SD {sc[0]:.2f} (tactical), {sc[1]:.2f} (squad); shortlists drop fit_z < {MIN_FIT_Z}")

    a = w.ageing
    curve = a.curve.add_prefix("rating_change_per_year_if_rated_")
    curve["still_playing_next_year"] = a.yearly_survival.reindex(curve.index)
    curve.to_csv(OUT / "ageing_curve.csv", index_label="age")
    print(f"\n=== Ageing model: {a.n_pairs:,} player-years, R2 {a.r2:.2f} ===")
    for r in (70, 85):
        print(f"yearly rating change, {r}-rated player (potential = rating), by age:",
              {k: round(v, 1) for k, v in a.curve[r].items() if k % 3 == 0 or k == 35})
    print(f"per point above 70: {a.coef[-3]:+.2f}/year, extra per point above 80: {a.coef[-2]:+.2f}/year; "
          f"per point of potential above rating: {a.coef[-1]:+.2f}/year")
    print("chance a 75+ player is still playing a year later:",
          {k: round(v, 2) for k, v in a.yearly_survival.items() if k >= 28})
    plot_ageing(a.curve, OUT / "ageing_curve.png")

    pv = position_values(w, m1, m1a)
    pv.round(3).to_csv(OUT / "position_values.csv", index=False)
    print("\n=== Season points per +1 FIFA rating point of one starter ===")
    print(pv.round(2).to_string(index=False))

    price = []
    for unit, g in cands.groupby("unit"):
        X = sm.add_constant(g[["overall_rating", "age"]].assign(age2=g["age"] ** 2))
        f = sm.OLS(np.log(g["value_eur"]), X).fit()
        at80 = np.exp(f.predict(pd.DataFrame({"const": [1], "overall_rating": [80], "age": [26],
                                              "age2": [676]})))[0]
        price.append({"unit": unit, "n": len(g), "value_eur_m_rating80_age26": at80 / 1e6,
                      "pct_more_per_rating_point": (np.exp(f.params["overall_rating"]) - 1) * 100})
    price = pd.DataFrame(price)
    price.round(2).to_csv(OUT / "market_price_by_unit.csv", index=False)
    print("\n=== Market price by unit (Transfermarkt, fitted at rating 80, age 26) ===")
    print(price.round(2).to_string(index=False))

    tops = []
    clubs = sorted(set(w.matches["home_team_api_id"]))
    for t in clubs:
        c = evaluate_club(w, m1a, cands, t, tc=tc)
        r = c[c["realistic"] & c["fit_ok"]]
        tops.append(pd.concat([r.head(5).assign(rank_by="most points"),
                               r[r["gain_pts"] >= 1].sort_values("pts_per_10m", ascending=False)
                               .head(5).assign(rank_by="best value")]).assign(club=w.teams[t]))
    tops = pd.concat(tops)
    tops[["club", "rank_by"] + [s for s in SHOW if s != "gain_pts_M1"] + ["fit_reasons"]].round(2).to_csv(
        OUT / f"all_clubs_top_{yr}.csv", index=False)
    print(f"\nall {len(clubs)} clubs: results/recruitment/all_clubs_top_{yr}.csv")

    plans_all, signed_all = [], []
    for name in EXAMPLE_CLUBS:
        try:
            t = w.team_id(name)
        except KeyError as e:
            print(e)
            continue
        c = evaluate_club(w, m1a, cands, t, sensitivity=m1, tc=tc)
        slug = name.lower().replace(" ", "_")
        c.round(3).to_csv(OUT / f"{slug}_{yr}.csv", index=False)
        cr0 = ClubReplay(w, t, m1a)
        reg = regular_xi(w, t)
        print(f"\n=== {name}: {w.season} actual {cr0.actual_points} pts, model {cr0.baseline():.1f} "
              f"(squad rated at {w.when.date()}); XI quality {w.club_quality[t]:.1f} ===")
        print("regular XI (rating at window):",
              "; ".join(f"{u}: " + ", ".join(f"{r['name']} {r['rating']:.0f}" for _, r in g.iterrows())
                        for u, g in reg.groupby("unit", observed=True)))
        if t in tc.club_style.index:
            print(f"how {name} plays ({w.season}, vs what its strength implies): "
                  f"{style_text(tc.club_style.loc[t], k=4)}")
            for role in ROLES:
                if t in tc.role_slots.index and tc.role_slots.loc[t, role] >= 0.5:
                    hi, lo = demand_text(tc.demand(t, role), role)
                    print(f"   {ROLE_NAME[role]} ({tc.role_slots.loc[t, role]:.1f} per match): "
                          f"wants more {hi}; less {lo}")
        real = c[c["realistic"]]
        r = real[real["fit_ok"]]
        dropped = real.head(20)[~real.head(20)["fit_ok"]]
        print(f"realistic targets: {len(real)} of {len(c)}; {len(real) - len(r)} left out as tactical misfits "
              f"(fit_z < {MIN_FIT_Z})" + (f", incl. from the top 20 by points: " + ", ".join(
                  f"{x['name']} ({x['fit_z']:+.1f}: {x['fit_reasons']})" for _, x in dropped.iterrows())
                  if len(dropped) else ""))
        print(f"most points over {HORIZON} seasons (realistic, tactically acceptable):")
        print(r[SHOW].head(8).round(2).to_string(index=False))
        print("why they fit (+ helps, - hurts):")
        for _, x in r.head(8).iterrows():
            print(f"   {x['name']}: {x['fit_label']} ({x['fit_z']:+.1f}) - {x['fit_reasons']}")
        print("best value (realistic, tactically acceptable, >= 1 point):")
        print(r[r["gain_pts"] >= 1].sort_values("pts_per_10m", ascending=False)[SHOW].head(6)
              .round(2).to_string(index=False))
        rank_corr = c[["gain_pts", "gain_pts_M1"]].corr(method="spearman").iloc[0, 1]
        top20 = len(set(r.head(20)["player_api_id"]) & set(r.nlargest(20, "gain_pts_M1")["player_api_id"]))
        print(f"M1a vs M1 (position units): rank correlation {rank_corr:.3f}, "
              f"realistic top-20 overlap {top20}/20")

        crs = club_replays(w, t, m1a)
        plans = []
        for b in BUDGETS_EUR_M:
            p = best_plan(crs, r, b)
            plans.append({"club": name, "budget_eur_m": b, "gain_pts": round(p["gain"], 2),
                          "cost_eur_m": round(p["cost"], 1),
                          "signings": "; ".join(f"{x.name} ({x.role_at_club}, {x.age:.0f}y, {x.overall_rating:.0f}, "
                                                f"fit {x.fit_label}, fee {x.value_eur_m:.1f}m + wages {x.wages_eur_m:.1f}m)"
                                                for x in p["players"])})
        plans = pd.DataFrame(plans)
        plans_all.append(plans)
        print(f"best set of up to 3 realistic, tactically acceptable signings by budget "
              f"(EUR m, fees + {HORIZON} seasons of wages):")
        print(plans.drop(columns="club").to_string(index=False))

        signed = actual_signings(w, t, c)
        nxt = f"{yr}/{yr + 1}"
        pts_next = season_points(t, nxt)
        signed_all.append(signed.assign(club=name, club_points_before=cr0.actual_points,
                                        club_points_after=pts_next))
        print(f"what {name} actually did: {len(signed)} signings from the pool started >= 5 in {nxt}; "
              f"points {cr0.actual_points} -> {pts_next}")
        if len(signed):
            print(signed[["name", "club_now", "role_at_club", "age", "overall_rating", "cost_eur_m", "gain_s1",
                          "gain_pts", "rank_gain", "rank_value_realistic", "fit_z", "fit_label", "starts_next"]]
                  .round(2).to_string(index=False))
        plot_club(c, name, w, OUT / f"{slug}_{yr}.png")
    pd.concat(plans_all).to_csv(OUT / f"example_plans_{yr}.csv", index=False)
    pd.concat(signed_all).round(3).to_csv(OUT / f"example_actual_signings_{yr}.csv", index=False)

    q, v = validate_squad_change()
    q.to_csv(OUT / "validation_squad_change.csv", index=False)
    implied_ppg = implied_ppg_per_xi_point(m1a, w.matches)
    print("\n=== Validation: squad change between seasons vs change in points per game ===")
    print(f"{v['n_team_seasons']} team-seasons; slope {v['slope_ppg_per_point']:.3f} ppg per +1 XI rating "
          f"(95% CI {v['ci_low']:.3f} to {v['ci_high']:.3f}), R2 {v['r2']:.2f}")
    print(f"decision model implies {implied_ppg:.3f} ppg per +1 XI rating "
          f"(holding Elo and form fixed)")
    pd.DataFrame([{**v, "model_implied_slope": implied_ppg}]).round(4).to_csv(
        OUT / "validation_summary.csv", index=False)
    plot_validation(q, v, implied_ppg, OUT / "validation_squad_change.png")


COLOURS = {"GK": "#7a5195", "DEF": "#2f6db3", "MID": "#2a9d8f", "FWD": "#e76f51"}


def plot_club(c: pd.DataFrame, name: str, w: Window, path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    show = c[c["gain_pts"] > 0.05]
    out = show[~show["realistic"]]
    ax.scatter(out["cost_eur_m"], out["gain_pts"], s=10, color="#bbbbbb", alpha=0.5,
               label="plays for a stronger club")
    ok = show[show["realistic"] & show["fit_ok"]]
    mis = show[show["realistic"] & ~show["fit_ok"]]
    if len(mis):
        ax.scatter(mis["cost_eur_m"], mis["gain_pts"], s=22, marker="x", color="#888888", alpha=0.8,
                   label=f"tactical misfit (fit < {MIN_FIT_Z:+.0f} SD)")
    for unit, g in ok.groupby("unit"):
        ax.scatter(g["cost_eur_m"], g["gain_pts"], s=16, alpha=0.7, color=COLOURS[unit], label=unit)
    front = pareto(c[c["realistic"] & c["fit_ok"]])
    ax.plot(front["cost_eur_m"], front["gain_pts"], color="black", lw=1, drawstyle="steps-post",
            label="most points for the money")
    for _, r in front[front["gain_pts"] >= 0.6 * front["gain_pts"].max()].iterrows():
        ax.annotate(f"{r['name']} ({r['age']:.0f})", (r["cost_eur_m"], r["gain_pts"]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel(f"Cost: Transfermarkt value at {w.when.date()} + {HORIZON} seasons of FIFA wages (EUR m, log scale)")
    ax.set_ylabel(f"Extra expected league points over {HORIZON} seasons")
    ax.set_title(f"{name}, summer {w.when.year}: who adds the most points for the money?")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_ageing(curve: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    for r, colour in ((70, "#2a9d8f"), (85, "#e76f51")):
        ax.plot(curve.index, curve[r], "o-", color=colour, ms=4, label=f"rated {r} (potential = rating)")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("Age")
    ax.set_ylabel("FIFA rating change per year")
    ax.set_title("Players improve when young, then decline\n(after removing each year's rating inflation)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_validation(q, v, implied, path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(q["d_quality"], q["d_ppg_adjusted"], s=10, alpha=0.5)
    x = np.linspace(q["d_quality"].min(), q["d_quality"].max(), 10)
    ax.plot(x, v["slope_ppg_per_point"] * x, color="black", label=f"data: {v['slope_ppg_per_point']:.3f} ppg per point")
    ax.plot(x, implied * x, color="#e76f51", ls="--", label=f"model: {implied:.3f} ppg per point")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xlabel("Change in starting-XI FIFA rating from last season (same rating date)")
    ax.set_ylabel("Change in points per game\n(after regression to the mean)")
    ax.set_title("Do better squads earn more points next season?")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main(*sys.argv[1:2])
