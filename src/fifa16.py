"""Simulate the 2015/16 season with the FIFA 16 squads."""
import sqlite3
import sys
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from features import FIFA_ROLE_TO_UNIT, UNITS
from models import CLASSES, FEATURE_SETS
from recruitment import ClubReplay, DecisionModel
from sources import ROOT, find_esd

PROCESSED = ROOT / "data" / "processed"
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "fifa16"
SEASON, TRAIN_UNTIL = "2015/2016", "2014/2015"
N_SIMS = 10_000
REALISTIC_MARGIN = 1.0
LEAGUE_NAME = {"E0": "Premier League", "D1": "Bundesliga", "F1": "Ligue 1", "I1": "Serie A", "SP1": "La Liga"}
RELEGATED = {"E0": 3, "D1": 2, "F1": 3, "I1": 3, "SP1": 3}
TOP = 4
RNG = np.random.default_rng(16)


def load_fifa16() -> pd.DataFrame:
    cols = ["player_id", "short_name", "long_name", "player_positions", "overall", "potential",
            "value_eur", "wage_eur", "age", "club_team_id", "club_name", "league_name", "club_position"]
    f = pd.read_csv(RAW / "fifa" / "male_players_legacy.csv", low_memory=False,
                    usecols=cols + ["fifa_version"])
    f = f[(f["fifa_version"] == 16) & f["club_team_id"].notna()].drop(columns="fifa_version")
    f["club_team_id"] = f["club_team_id"].astype("int64")
    f["starter"] = ~f["club_position"].isin(["SUB", "RES"])
    first_pos = f["player_positions"].str.split(",").str[0].str.strip()
    f["unit"] = np.where(f["starter"], f["club_position"].map(FIFA_ROLE_TO_UNIT),
                         first_pos.map(FIFA_ROLE_TO_UNIT))
    f = f.dropna(subset=["unit"]).reset_index(drop=True)
    f["filled_in"] = False
    for team, g in f.groupby("club_team_id"):
        short = 11 - g["starter"].sum()
        if short > 0:
            bench = g[~g["starter"] & (g["club_position"] == "SUB")].nlargest(short, "overall").index
            f.loc[bench, ["starter", "filled_in"]] = True
    return f


def season_fixtures() -> tuple[pd.DataFrame, pd.DataFrame]:
    m = pd.read_csv(PROCESSED / "matches_merged.csv", usecols=["match_api_id", "home_elo", "away_elo"])
    f = pd.read_csv(PROCESSED / "features.csv", parse_dates=["date"])
    f = f[(f["season"] == SEASON) & f["result"].isin(CLASSES)].merge(m, on="match_api_id")
    with sqlite3.connect(find_esd()) as con:
        teams = pd.read_sql_query("SELECT team_api_id, team_fifa_api_id, team_long_name FROM Team", con)
    fifa_id = teams.set_index("team_api_id")["team_fifa_api_id"]
    f["home"], f["away"] = f["home_team_api_id"].map(fifa_id), f["away_team_api_id"].map(fifa_id)
    long = pd.concat([
        f[["date", "home", "div", "home_elo", "home_form_pts", "home_form_gd", "home_form_sotd"]]
        .set_axis(["date", "team", "div", "elo", "form_pts", "form_gd", "form_sotd"], axis=1),
        f[["date", "away", "div", "away_elo", "away_form_pts", "away_form_gd", "away_form_sotd"]]
        .set_axis(["date", "team", "div", "elo", "form_pts", "form_gd", "form_sotd"], axis=1)])
    start = long.sort_values("date").groupby("team").first()
    used = teams[teams["team_api_id"].isin(set(f["home_team_api_id"]) | set(f["away_team_api_id"]))]
    start["name"] = start.index.map(used.set_index("team_fifa_api_id")["team_long_name"])
    fx = f[["match_api_id", "date", "div", "home", "away", "result", "home_goals", "away_goals"]]
    return fx.reset_index(drop=True), start


def real_scorelines() -> dict:
    f = pd.read_csv(PROCESSED / "features.csv", usecols=["season", "result", "home_goals", "away_goals"])
    f = f[(f["season"] <= TRAIN_UNTIL) & f["result"].isin(CLASSES)]
    return {r: g[["home_goals", "away_goals"]].values.astype(int) for r, g in f.groupby("result")}


class Fifa16Season:
    def __init__(self, model: DecisionModel, players: pd.DataFrame, fx: pd.DataFrame, start: pd.DataFrame):
        self.model, self.players, self.fx, self.start = model, players, fx, start
        self.clubs = sorted(set(fx["home"]) | set(fx["away"]))
        self.squads = {t: players[players["club_team_id"] == t] for t in self.clubs}
        self.scores = real_scorelines()

    def xi(self, squads: dict) -> dict:
        return {t: s[s["starter"]] for t, s in squads.items()}

    @staticmethod
    def feats(xi: pd.DataFrame) -> np.ndarray:
        return ClubReplay.own_feats(xi["overall"].values.astype(float), xi["unit"].values)

    def match_features(self, own: dict, rows=None) -> np.ndarray:
        fx = self.fx if rows is None else self.fx.iloc[rows]
        h = np.stack([own[t] for t in fx["home"]])
        a = np.stack([own[t] for t in fx["away"]])
        sh, sa = self.start.loc[fx["home"]], self.start.loc[fx["away"]]
        full = {"elo_diff": sh["elo"].values - sa["elo"].values,
                "form_pts_diff": sh["form_pts"].values - sa["form_pts"].values,
                "form_gd_diff": sh["form_gd"].values - sa["form_gd"].values,
                "form_sotd_diff": sh["form_sotd"].values - sa["form_sotd"].values,
                "ovr_diff": h[:, 0] - a[:, 0], "weakest_rel_diff": h[:, 5] - a[:, 5],
                **{f"{u}_rel_diff": h[:, 1 + i] - a[:, 1 + i] for i, u in enumerate(UNITS)}}
        return np.stack([full[c] for c in self.model.cols], axis=-1).astype(float)

    def probabilities(self, squads: dict) -> np.ndarray:
        own = {t: self.feats(x) for t, x in self.xi(squads).items()}
        return self.model.probs(self.model.eta(self.match_features(own), self.fx["div"].values))

    def expected_points(self, squads: dict) -> pd.Series:
        p = self.probabilities(squads)
        pts = pd.concat([pd.Series(3 * p[:, 2] + p[:, 1], index=self.fx["home"]),
                         pd.Series(3 * p[:, 0] + p[:, 1], index=self.fx["away"])])
        return pts.groupby(level=0).sum()

    def fast_forward(self, squads: dict, n: int = N_SIMS) -> tuple[pd.DataFrame, pd.DataFrame]:
        p = self.probabilities(squads)
        u = RNG.random((n, len(p)))
        res = np.where(u < p[:, 0], 0, np.where(u < p[:, 0] + p[:, 1], 1, 2))
        hg, ag = np.zeros_like(res), np.zeros_like(res)
        for k, r in enumerate("ADH"):
            pool = self.scores[r]
            mask = res == k
            pick = pool[RNG.integers(0, len(pool), mask.sum())]
            hg[mask], ag[mask] = pick[:, 0], pick[:, 1]
        home_pts = np.select([res == 2, res == 1], [3, 1], 0)
        away_pts = np.select([res == 0, res == 1], [3, 1], 0)
        idx = {t: i for i, t in enumerate(self.clubs)}
        hi = self.fx["home"].map(idx).values
        ai = self.fx["away"].map(idx).values
        T = len(self.clubs)
        pts, gd, gf = (np.zeros((n, T)) for _ in range(3))
        for arr, i, sign_pts, goals_for, goals_against in ((pts, hi, home_pts, hg, ag), (pts, ai, away_pts, ag, hg)):
            np.add.at(arr.T, i, sign_pts.T)
            np.add.at(gd.T, i, (goals_for - goals_against).T)
            np.add.at(gf.T, i, goals_for.T)
        rows = []
        div_of = self.start["div"]
        for d, g in div_of.groupby(div_of):
            cols = [idx[t] for t in g.index]
            key = pts[:, cols] * 1e6 + gd[:, cols] * 1e3 + gf[:, cols] + RNG.random((n, len(cols)))
            rank = (-key).argsort(1).argsort(1) + 1
            for j, t in enumerate(g.index):
                r = rank[:, j]
                rows.append({"div": d, "team_id": t, "club": self.start.loc[t, "name"],
                             "exp_points": pts[:, cols[j]].mean(), "points_p10": np.percentile(pts[:, cols[j]], 10),
                             "points_p90": np.percentile(pts[:, cols[j]], 90),
                             "exp_position": r.mean(), "p_title": (r == 1).mean(), "p_top4": (r <= TOP).mean(),
                             "p_relegated": (r > len(cols) - RELEGATED[d]).mean()})
        summary = pd.DataFrame(rows)
        example = self.fx[["date", "div", "home", "away"]].assign(
            home_goals=hg[0], away_goals=ag[0],
            home_club=self.fx["home"].map(self.start["name"]).values,
            away_club=self.fx["away"].map(self.start["name"]).values)
        return summary, example

    def apply(self, transfers: list[tuple[int, int]]) -> dict:
        squads = {t: s.copy() for t, s in self.squads.items()}
        for pid, buyer in transfers:
            row = self.players[self.players["player_id"] == pid].iloc[0].copy()
            seller = row["club_team_id"]
            if seller in squads:
                s = squads[seller]
                was_starter = bool(s.loc[s["player_id"] == pid, "starter"].any())
                s = s[s["player_id"] != pid]
                if was_starter:
                    bench = s[(~s["starter"]) & (s["unit"] == row["unit"])]
                    if len(bench):
                        s.loc[bench["overall"].idxmax(), "starter"] = True
                squads[seller] = s
            b = squads[buyer]
            row["club_team_id"], row["starter"] = buyer, False
            b = pd.concat([b, row.to_frame().T]).reset_index(drop=True)
            b["overall"] = b["overall"].astype(float)
            unit_xi = b[b["starter"] & (b["unit"] == row["unit"])]
            new = b.index[-1]
            if len(unit_xi) and row["overall"] > unit_xi["overall"].min():
                b.loc[unit_xi["overall"].idxmin(), "starter"] = False
                b.loc[new, "starter"] = True
            squads[buyer] = b
        return squads


def club_quality(players: pd.DataFrame) -> pd.Series:
    return players[players["starter"]].groupby("club_team_id")["overall"].mean()


def rank_signings(season: Fifa16Season, club: int) -> pd.DataFrame:
    rows = np.flatnonzero((season.fx["home"] == club).values | (season.fx["away"] == club).values)
    home = (season.fx["home"].iloc[rows] == club).values
    own = {t: season.feats(x) for t, x in season.xi(season.squads).items()}
    xi = season.xi(season.squads)[club]
    r, u = xi["overall"].values.astype(float), xi["unit"].values

    def club_points(own_club: np.ndarray) -> float:
        o = dict(own)
        o[club] = own_club
        F = season.match_features(o, rows)
        p = season.model.probs(season.model.eta(F, season.fx["div"].values[rows]))
        return float(np.where(home, 3 * p[:, 2], 3 * p[:, 0]).sum() + p[:, 1].sum())

    base = club_points(season.feats(xi))
    gain = {}
    for unit in UNITS:
        in_u = np.flatnonzero(u == unit)
        if not len(in_u):
            continue
        k = in_u[np.argmin(r[in_u])]
        for rating in range(int(r[k]) + 1, 100):
            r2 = r.copy()
            r2[k] = rating
            gain[(unit, rating)] = club_points(ClubReplay.own_feats(r2, u)) - base
    c = season.players[season.players["club_team_id"] != club].copy()
    c["gain_pts"] = [gain.get((un, int(ov)), 0.0) for un, ov in zip(c["unit"], c["overall"])]
    q = club_quality(season.players)
    c["realistic"] = c["club_team_id"].map(q) <= q[club] + REALISTIC_MARGIN
    c["value_eur_m"] = c["value_eur"] / 1e6
    c["pts_per_10m"] = c["gain_pts"] / c["value_eur_m"].clip(lower=0.1) * 10
    c.attrs["base_points"] = base
    return c.sort_values(["gain_pts", "value_eur"], ascending=[False, True])


def best_plan(season: Fifa16Season, club: int, c: pd.DataFrame, budget_m: float,
              k_max: int = 3, per_unit: int = 6) -> dict:
    pool = c[c["realistic"] & (c["gain_pts"] > 0.05) & (c["value_eur_m"] <= budget_m)]
    short = []
    for _, g in pool.groupby("unit"):
        g = g.sort_values(["gain_pts", "value_eur"], ascending=[False, True]).drop_duplicates("gain_pts")
        front, cheapest = [], np.inf
        for _, row in g.iterrows():
            if row["value_eur"] < cheapest:
                front.append(row)
                cheapest = row["value_eur"]
        short += front[:per_unit]
    short = pd.DataFrame(short)
    base = season.expected_points(season.squads)[club]
    best = {"gain": 0.0, "players": pd.DataFrame(), "fee": 0.0}
    for k in range(1, k_max + 1):
        for combo in combinations(range(len(short)), k):
            s = short.iloc[list(combo)]
            fee = s["value_eur_m"].sum()
            if fee > budget_m or 1.05 * s["gain_pts"].sum() <= best["gain"]:
                continue
            squads = season.apply([(int(p), club) for p in s["player_id"]])
            g = season.expected_points(squads)[club] - base
            if g > best["gain"]:
                best = {"gain": g, "players": s, "fee": fee}
    return best


def main(club_name: str = "Liverpool", budget_m: float = 60.0) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    feats = pd.read_csv(PROCESSED / "features.csv", parse_dates=["date"])
    train = feats[(feats["season"] <= TRAIN_UNTIL) & feats["result"].isin(CLASSES)]
    model = DecisionModel(train, FEATURE_SETS["M1a"])
    players = load_fifa16()
    fx, start = season_fixtures()
    season = Fifa16Season(model, players, fx, start)
    club = int(start.index[start["name"] == club_name][0])
    div = start.loc[club, "div"]
    slug = club_name.lower().replace(" ", "_")
    print(f"FIFA 16 squads: {len(players):,} players at {players['club_team_id'].nunique():,} clubs; "
          f"{len(fx):,} fixtures in the five leagues; model trained on {len(train):,} matches to {TRAIN_UNTIL}")

    summary, example = season.fast_forward(season.squads)
    actual = pd.concat([fx[["home", "result"]].set_axis(["team", "r"], axis=1).assign(
        pts=lambda d: d["r"].map({"H": 3, "D": 1, "A": 0})),
        fx[["away", "result"]].set_axis(["team", "r"], axis=1).assign(
        pts=lambda d: d["r"].map({"A": 3, "D": 1, "H": 0}))]).groupby("team")["pts"].sum()
    summary["actual_points"] = summary["team_id"].map(actual)
    summary.round(3).to_csv(OUT / "fast_forward_as_shipped.csv", index=False)
    r = np.corrcoef(summary["exp_points"], summary["actual_points"])[0, 1]
    mae = (summary["exp_points"] - summary["actual_points"]).abs().mean()
    print(f"\npre-season forecast vs what really happened in 2015/16 (98 clubs): "
          f"correlation {r:.2f}, mean error {mae:.1f} points")
    lg = summary[summary["div"] == div].sort_values("exp_points", ascending=False)
    print(f"\n=== {LEAGUE_NAME[div]} 2015/16 fast-forward, FIFA 16 squads as shipped ({N_SIMS:,} seasons) ===")
    print(lg[["club", "exp_points", "points_p10", "points_p90", "p_title", "p_top4", "p_relegated",
              "actual_points"]].round(2).to_string(index=False))

    c = rank_signings(season, club)
    q = club_quality(players)
    xi = season.xi(season.squads)[club].sort_values("unit")
    print(f"\n=== {club_name} in FIFA 16: XI rated {q[club]:.1f}; expected {c.attrs['base_points']:.1f} pts ===")
    print("team sheet:", "; ".join(f"{u}: " + ", ".join(f"{n} {o}" for n, o in zip(g['short_name'], g['overall']))
                                   for u, g in xi.groupby("unit")))
    show = ["short_name", "club_name", "unit", "age", "overall", "value_eur_m", "wage_eur", "gain_pts", "pts_per_10m"]
    rr = c[c["realistic"]]
    print("most extra points this season (realistic targets):")
    print(rr[show].head(10).round(2).to_string(index=False))
    print(f"best value (realistic, >= 1 point):")
    print(rr[rr["gain_pts"] >= 1].sort_values("pts_per_10m", ascending=False)[show].head(8).round(2).to_string(index=False))
    c[["player_id", "realistic"] + show + ["club_team_id"]].round(3).to_csv(OUT / f"{slug}_signings.csv", index=False)

    plan = best_plan(season, club, c, budget_m)
    p = plan["players"]
    print(f"\nbest plan within EUR {budget_m:.0f}m (fees): +{plan['gain']:.2f} expected points, "
          f"EUR {plan['fee']:.1f}m")
    if len(p):
        print(p[show].round(2).to_string(index=False))
    alt = best_plan(season, club, c[c["unit"] != "GK"], budget_m)
    print(f"same budget, no goalkeepers: +{alt['gain']:.2f} expected points, EUR {alt['fee']:.1f}m: "
          + ", ".join(f"{n} ({u}, {o})" for n, u, o in zip(alt["players"]["short_name"],
                                                         alt["players"]["unit"], alt["players"]["overall"])))
    squads = season.apply([(int(x), club) for x in p["player_id"]])
    after, example_after = season.fast_forward(squads)
    both = lg.set_index("team_id")[["club", "exp_points", "exp_position", "p_title", "p_top4"]].join(
        after.set_index("team_id")[["exp_points", "exp_position", "p_title", "p_top4"]], rsuffix="_with_plan")
    print(f"\n=== {LEAGUE_NAME[div]} fast-forward again with {club_name}'s plan ===")
    print(both.sort_values("exp_points_with_plan", ascending=False).round(2).to_string(index=False))
    both.round(3).to_csv(OUT / f"{slug}_plan_effect.csv")

    ex = example_after[example_after["div"] == div].copy()
    mine = ex[(ex["home"] == club) | (ex["away"] == club)].sort_values("date")
    mine[["date", "home_club", "home_goals", "away_goals", "away_club"]].to_csv(
        OUT / f"{slug}_example_season_with_plan.csv", index=False)
    table = league_table(ex, start)
    table.to_csv(OUT / f"{slug}_example_table_with_plan.csv", index=False)
    print(f"\none fast-forwarded season with the plan (one of {N_SIMS:,}):")
    print(table.head(8).to_string(index=False))
    pos = int(table.index[table["club"] == club_name][0]) + 1
    print(f"... {club_name} finish position {pos} in this run")

    mod = p.assign(to_team_id=club, to_team=club_name)[
        ["player_id", "long_name", "club_team_id", "club_name", "to_team_id", "to_team", "overall",
         "value_eur", "wage_eur"]].rename(columns={"player_id": "fifa16_player_id", "club_team_id": "from_team_id",
                                                   "club_name": "from_team"})
    mod.to_csv(OUT / f"{slug}_mod_transfers.csv", index=False)
    print(f"\nmod transfer list: results/fifa16/{slug}_mod_transfers.csv")
    plot_points(summary, after, club, club_name, OUT / f"{slug}_fast_forward.png")


def league_table(ex: pd.DataFrame, start: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, m in ex.iterrows():
        for team, gf, ga in ((m["home"], m["home_goals"], m["away_goals"]), (m["away"], m["away_goals"], m["home_goals"])):
            rows.append({"team": team, "W": gf > ga, "D": gf == ga, "L": gf < ga, "GF": gf, "GA": ga,
                         "Pts": 3 * (gf > ga) + (gf == ga)})
    t = pd.DataFrame(rows).groupby("team").sum()
    t["GD"] = t["GF"] - t["GA"]
    t["club"] = t.index.map(start["name"])
    t = t.sort_values(["Pts", "GD", "GF"], ascending=False).reset_index(drop=True)
    return t[["club", "W", "D", "L", "GF", "GA", "GD", "Pts"]]


def plot_points(before: pd.DataFrame, after: pd.DataFrame, club: int, name: str, path) -> None:
    b = before.set_index("team_id").loc[club]
    a = after.set_index("team_id").loc[club]
    fig, ax = plt.subplots(figsize=(7, 4))
    labels = ["Title", "Top four", "Relegated"]
    x = np.arange(3)
    ax.bar(x - 0.2, [b["p_title"], b["p_top4"], b["p_relegated"]], 0.4, label=f"as in FIFA 16 ({b['exp_points']:.0f} pts)",
           color="#9aa5b1")
    ax.bar(x + 0.2, [a["p_title"], a["p_top4"], a["p_relegated"]], 0.4, label=f"with our signings ({a['exp_points']:.0f} pts)",
           color="#2a9d8f")
    ax.set_xticks(x, labels)
    ax.set_ylabel(f"Chance, over {N_SIMS:,} fast-forwarded seasons")
    ax.set_title(f"{name} 2015/16: what our signings change")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    args = sys.argv[1:]
    main(args[0] if args else "Liverpool", float(args[1]) if len(args) > 1 else 60.0)
