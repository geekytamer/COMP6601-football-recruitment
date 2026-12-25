"""Rate the same signings with the line-up network (needs requirements-nn.txt)."""
import sqlite3
import sys

import numpy as np
import pandas as pd
import torch

from features import UNITS
from models import CLASSES, FEATURE_SETS
from nn_data import PLAYER_FEATURES, SKILLS
from nn_models import DEV, N_UNIT, LineupNet, train
from recruitment import EXAMPLE_CLUBS, OUT, DecisionModel, Window, evaluate_club
from sources import ROOT, find_esd

SEEDS, HIDDEN, DROPOUT, WD, EPOCHS = 5, 64, 0.4, 1e-2, 9
PROCESSED = ROOT / "data" / "processed"


def attributes_at(when: pd.Timestamp) -> pd.DataFrame:
    with sqlite3.connect(find_esd()) as con:
        pa = pd.read_sql_query(
            f"SELECT player_api_id, date, overall_rating, potential, {', '.join(SKILLS)} "
            "FROM Player_Attributes WHERE overall_rating IS NOT NULL AND date < ?", con,
            params=[str(when.date())], parse_dates=["date"])
        born = pd.read_sql_query("SELECT player_api_id, birthday FROM Player", con,
                                 parse_dates=["birthday"]).set_index("player_api_id")["birthday"]
    pa = pa.sort_values("date").groupby("player_api_id").last()
    pa = pa[pa["date"] >= when - pd.Timedelta(days=730)].drop(columns="date")
    pa["age"] = (when - pa.index.map(born)).days / 365.25
    return pa


class NetEnsemble:
    def __init__(self, d: dict, train_idx: np.ndarray):
        X, M = d["X"], d["mask"]
        num = X[..., :-N_UNIT]
        tr = num[train_idx][M[train_idx].astype(bool)]
        self.mu, self.sd = tr.mean(0), tr.std(0) + 1e-6
        ctx = d["ctx"][train_idx]
        self.cmu, self.csd = np.nanmean(ctx, 0), np.nanstd(ctx, 0) + 1e-6
        inputs = self.tensors(X[train_idx], M[train_idx], d["ctx"][train_idx], d["league"][train_idx])
        y = torch.tensor(d["y"][train_idx], device=DEV, dtype=torch.long)
        f, c = X.shape[-1], d["ctx"].shape[1] + d["league"].shape[1]
        self.models = [train(lambda: LineupNet(f, c, HIDDEN, DROPOUT), inputs, y, epochs=EPOCHS,
                             wd=WD, seed=100 + s)[0] for s in range(SEEDS)]
        for m in self.models:
            m.eval()

    def tensors(self, X, M, ctx, league):
        xs = ((X[..., :-N_UNIT] - self.mu) / self.sd) * M[..., None]
        units = X[..., -N_UNIT:].astype(np.float32)
        x = np.concatenate([xs, units], -1).astype(np.float32)
        c = np.nan_to_num((ctx - self.cmu) / self.csd, nan=0.0)
        c = np.concatenate([c, league], 1).astype(np.float32)
        t = lambda a: torch.tensor(a, device=DEV)
        return [t(x[:, 0]), t(M[:, 0].astype(np.float32)), t(units[:, 0]),
                t(x[:, 1]), t(M[:, 1].astype(np.float32)), t(units[:, 1]), t(c)]

    @torch.no_grad()
    def probs(self, X, M, ctx, league, batch=8192) -> np.ndarray:
        out = []
        for b in range(0, len(X), batch):
            inp = self.tensors(X[b:b + batch], M[b:b + batch], ctx[b:b + batch], league[b:b + batch])
            out.append(np.mean([torch.softmax(m(*inp), 1).cpu().numpy() for m in self.models], 0))
        return np.concatenate(out)


def player_vectors(lu: pd.DataFrame, attrs: pd.DataFrame) -> np.ndarray:
    a = attrs.reindex(lu["player_api_id"].values)
    v = pd.DataFrame({c: a[c].values for c in ["overall_rating", "potential"] + SKILLS + ["age"]})
    v["x"], v["y"] = lu["x"].values, lu["y"].values
    for u in UNITS:
        v[f"unit_{u}"] = (lu["unit"].values == u).astype(float)
    return v[PLAYER_FEATURES].values.astype(np.float32)


def club_gains(w: Window, team_id: int, cands: pd.DataFrame, attrs: pd.DataFrame,
               net: NetEnsemble, d: dict, row_of: dict) -> np.ndarray:
    lu = w.all_lineups[w.all_lineups["season"] == w.season].copy()
    lu["unit"] = pd.cut(lu["y"], [0, 1.5, 4.5, 8.5, 12], labels=UNITS).astype(str)
    fx = w.fixtures[(w.fixtures["home_team_api_id"] == team_id) | (w.fixtures["away_team_api_id"] == team_id)]
    n, F = len(fx), len(PLAYER_FEATURES)
    X = np.zeros((n, 2, 11, F), np.float32)
    M = np.zeros((n, 2, 11), np.float32)
    weakest = {}
    for i, (mid, home_id) in enumerate(zip(fx["match_api_id"], fx["home_team_api_id"])):
        g = lu[lu["match_api_id"] == mid]
        vec = player_vectors(g, attrs)
        ok = ~np.isnan(vec[:, 0])
        s = (g["side"] == "away").astype(int).values
        k = g["slot"].astype(int).values - 1
        X[i, s[ok], k[ok]] = np.nan_to_num(vec[ok])
        M[i, s[ok], k[ok]] = 1
        own_side = 0 if home_id == team_id else 1
        own = g[(s == own_side) & ok].assign(ovr=vec[(s == own_side) & ok, 0])
        for u, gu in own.groupby("unit"):
            j = gu["ovr"].idxmin()
            weakest[(i, u)] = (own_side, int(gu.loc[j, "slot"]) - 1, gu.loc[j, "ovr"])
    rows = [row_of[m] for m in fx["match_api_id"]]
    ctx, league = d["ctx"][rows], d["league"][rows]
    home = (fx["home_team_api_id"] == team_id).values

    def exp_pts(p):
        return np.where(home, 3 * p[:, 2], 3 * p[:, 0]) + p[:, 1]

    base = exp_pts(net.probs(X, M, ctx, league))
    cand_vec = attrs.reindex(cands["player_api_id"].values)
    gains = np.zeros(len(cands))
    for ci, (pid, unit) in enumerate(zip(cands["player_api_id"], cands["unit"])):
        c = cand_vec.iloc[ci]
        Xc, Mc, idx = X.copy(), M.copy(), []
        for i in range(n):
            if (i, unit) not in weakest:
                continue
            side, slot, ovr = weakest[(i, unit)]
            if c["overall_rating"] <= ovr:
                continue
            x_, y_ = X[i, side, slot, PLAYER_FEATURES.index("x")], X[i, side, slot, PLAYER_FEATURES.index("y")]
            vals = {**{f: c[f] for f in ["overall_rating", "potential"] + SKILLS + ["age"]},
                    "x": x_, "y": y_, **{f"unit_{u}": float(u == unit) for u in UNITS}}
            Xc[i, side, slot] = np.nan_to_num(np.array([vals[f] for f in PLAYER_FEATURES], np.float32))
            idx.append(i)
        if idx:
            p = net.probs(Xc[idx], Mc[idx], ctx[idx], league[idx])
            gains[ci] = (exp_pts_rows(p, home[idx]) - base[idx]).sum()
    return gains


def exp_pts_rows(p, home):
    return np.where(home, 3 * p[:, 2], 3 * p[:, 0]) + p[:, 1]


def main(when: str = "2015-07-01") -> None:
    print(f"device: {DEV} {torch.cuda.get_device_name(0) if DEV.type == 'cuda' else ''}")
    w = Window(when)
    feats = pd.read_csv(PROCESSED / "features.csv", usecols=["match_api_id", "season", "result"])
    feats = feats[feats["result"].isin(CLASSES)].reset_index(drop=True)
    d = dict(np.load(PROCESSED / "nn_lineups.npz", allow_pickle=True))
    assert (d["match_api_id"] == feats["match_api_id"].values).all()
    row_of = {m: i for i, m in enumerate(d["match_api_id"])}
    train_idx = np.where(feats["season"].values <= w.season)[0]
    net = NetEnsemble(d, train_idx)
    print(f"line-up network: {SEEDS} seeds trained on {len(train_idx):,} matches")
    attrs = attributes_at(w.when)
    m1a = DecisionModel(w.train, FEATURE_SETS["M1a"])
    cands = w.candidates()
    cands = cands[cands["player_api_id"].isin(attrs.index)]

    rows = []
    for name in EXAMPLE_CLUBS:
        t = w.team_id(name)
        c = evaluate_club(w, m1a, cands, t)
        c["gain_now_nn"] = club_gains(w, t, c, attrs, net, d, row_of)
        r = c[c["realistic"]]
        rho = r[["gain_now", "gain_now_nn"]].corr(method="spearman").iloc[0, 1]
        top_ol = set(r.nlargest(10, "gain_now")["player_api_id"])
        top_nn = set(r.nlargest(10, "gain_now_nn")["player_api_id"])
        print(f"\n=== {name}: logit vs line-up network, one season at window ratings "
              f"(realistic targets: {len(r)}) ===")
        print(f"rank correlation {rho:.3f}; top-10 overlap {len(top_ol & top_nn)}/10; "
              f"mean gain logit {r['gain_now'].mean():.2f} vs network {r['gain_now_nn'].mean():.2f}")
        cols = ["name", "club_now", "unit", "age", "overall_rating", "gain_now", "gain_now_nn"]
        print("network's top 8:")
        print(r.nlargest(8, "gain_now_nn")[cols].round(2).to_string(index=False))
        r = r.assign(rank_ol=r["gain_now"].rank(ascending=False), rank_nn=r["gain_now_nn"].rank(ascending=False))
        top = r[(r["rank_ol"] <= 50) | (r["rank_nn"] <= 50)]
        print("same overall, valued differently (among either model's top 50; network minus logit):")
        diff = top.assign(d=top["rank_ol"] - top["rank_nn"]).sort_values("d")
        print(pd.concat([diff.tail(4), diff.head(4)])[cols + ["rank_ol", "rank_nn"]].round(2).to_string(index=False))
        rows.append(c.assign(club=name)[["club", "player_api_id", "realistic"] + cols])
        rows[-1]["rank_corr_realistic"] = rho
    pd.concat(rows).round(3).to_csv(OUT / f"nn_second_opinion_{w.when.year}.csv", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:2])
