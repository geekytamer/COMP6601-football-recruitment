"""Neural networks, tested like models.py (needs requirements-nn.txt)."""
from itertools import product
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from models import (CLASSES, FEATURE_SETS, RESULTS, TEST_SEASONS, block_bootstrap, design,
                    implied, metrics)
from sources import ROOT

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROCESSED = ROOT / "data" / "processed"
N_UNIT = 4
MAX_EPOCHS, PATIENCE, BATCH = 300, 25, 256
REFIT_SEEDS, TUNE_SEEDS = 5, 3


class MLP(nn.Module):
    def __init__(self, d, h, p):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h, h // 2), nn.ReLU(), nn.Dropout(p),
                                 nn.Linear(h // 2, 3))

    def forward(self, x):
        return self.net(x)


class LineupNet(nn.Module):
    def __init__(self, f, c, h, p, z=32):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(f, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, z), nn.ReLU())
        self.rho = nn.Sequential(nn.Linear((1 + N_UNIT) * z, z), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(3 * z + c, h), nn.ReLU(), nn.Dropout(p), nn.Linear(h, 3))

    def team(self, x, m, u):
        e = self.phi(x) * m.unsqueeze(-1)
        all_mean = e.sum(1) / m.sum(1, keepdim=True).clamp(min=1)
        um = u * m.unsqueeze(-1)
        unit_mean = torch.einsum("bku,bkz->buz", um, e) / um.sum(1).clamp(min=1).unsqueeze(-1)
        return self.rho(torch.cat([all_mean, unit_mean.flatten(1)], 1))

    def forward(self, xh, mh, uh, xa, ma, ua, ctx):
        h, a = self.team(xh, mh, uh), self.team(xa, ma, ua)
        return self.head(torch.cat([h, a, h - a, ctx], 1))


def lineup_tensors(d: dict, idx: np.ndarray, train_idx: np.ndarray) -> list[torch.Tensor]:
    X, M = d["X"], d["mask"]
    num = X[..., :-N_UNIT]
    present = M[train_idx].astype(bool)
    tr_players = num[train_idx][present]
    mu, sd = tr_players.mean(0), tr_players.std(0) + 1e-6
    xs = ((num[idx] - mu) / sd) * M[idx][..., None]
    units = X[idx][..., -N_UNIT:]
    x = np.concatenate([xs, units], -1).astype(np.float32)
    ctx = d["ctx"]
    cmu, csd = np.nanmean(ctx[train_idx], 0), np.nanstd(ctx[train_idx], 0) + 1e-6
    c = np.nan_to_num((ctx[idx] - cmu) / csd, nan=0.0)
    c = np.concatenate([c, d["league"][idx]], 1).astype(np.float32)
    t = lambda a: torch.tensor(a, device=DEV)
    return [t(x[:, 0]), t(M[idx][:, 0]), t(units[:, 0].astype(np.float32)),
            t(x[:, 1]), t(M[idx][:, 1]), t(units[:, 1].astype(np.float32)), t(c)]


def train(make, inputs_tr, y_tr, inputs_val=None, y_val=None, epochs=None, wd=1e-3, seed=0):
    torch.manual_seed(seed)
    model = make().to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=wd)
    lossf = nn.CrossEntropyLoss()
    n = len(y_tr)
    best, best_ep, best_state, bad = np.inf, 0, None, 0
    g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(1, (epochs or MAX_EPOCHS) + 1):
        model.train()
        perm = torch.randperm(n, generator=g).to(DEV)
        for b in range(0, n, BATCH):
            ix = perm[b:b + BATCH]
            opt.zero_grad()
            lossf(model(*[t[ix] for t in inputs_tr]), y_tr[ix]).backward()
            opt.step()
        if inputs_val is not None:
            model.eval()
            with torch.no_grad():
                v = lossf(model(*inputs_val), y_val).item()
            if v < best - 1e-5:
                best, best_ep, bad = v, ep, 0
                best_state = {k: t.clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep, best


def predict(model, inputs) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(*inputs), 1).cpu().numpy()


GRID = list(product([32, 64], [0.2, 0.4], [1e-3, 1e-2]))

if os.environ.get("NN_SMOKE"):
    MAX_EPOCHS, PATIENCE, REFIT_SEEDS, TUNE_SEEDS, GRID = 3, 2, 1, 1, GRID[:1]


def run_fold(kind: str, make_inputs, seasons: np.ndarray, y: np.ndarray, s: str, dims) -> np.ndarray:
    train_mask = seasons < s
    last = seasons[train_mask].max()
    inner, val, test = (seasons < last), (seasons == last), (seasons == s)
    yt = lambda m: torch.tensor(y[m], device=DEV, dtype=torch.long)

    def builder(h, p):
        return (lambda: MLP(dims, h, p)) if kind == "mlp" else (lambda: LineupNet(*dims, h, p))

    inp_inner, inp_val = make_inputs(np.where(inner)[0], np.where(inner)[0]), \
        make_inputs(np.where(val)[0], np.where(inner)[0])
    scores = []
    for h, p, wd in GRID:
        runs = [train(builder(h, p), inp_inner, yt(inner), inp_val, yt(val), wd=wd, seed=sd)
                for sd in range(TUNE_SEEDS)]
        scores.append((np.mean([r[2] for r in runs]), int(np.median([r[1] for r in runs])), h, p, wd))
    val_loss, ep, h, p, wd = min(scores)

    tr_idx = np.where(train_mask)[0]
    inp_tr, inp_te = make_inputs(tr_idx, tr_idx), make_inputs(np.where(test)[0], tr_idx)
    probs = [predict(train(builder(h, p), inp_tr, yt(train_mask), epochs=max(ep, 5), wd=wd,
                           seed=100 + sd)[0], inp_te) for sd in range(REFIT_SEEDS)]
    print(f"  {kind:7s} {s}: hidden={h} dropout={p} wd={wd} epochs={ep} val_logloss={val_loss:.4f}")
    return np.mean(probs, 0)


def main() -> None:
    print(f"device: {DEV} {torch.cuda.get_device_name(0) if DEV.type == 'cuda' else ''}")
    t0 = time.time()
    df = pd.read_csv(PROCESSED / "features.csv", parse_dates=["date"])
    df = df[df["result"].isin(CLASSES)].reset_index(drop=True)
    d = dict(np.load(PROCESSED / "nn_lineups.npz", allow_pickle=True))
    assert (d["match_api_id"] == df["match_api_id"].values).all(), "row order mismatch"
    seasons, y = df["season"].values, d["y"]

    out = []
    for s in TEST_SEASONS:
        te = df[df["season"] == s]
        base = te[["match_api_id", "div", "season", "stage", "result"]]
        for name in ("M1a", "M3"):
            cols = FEATURE_SETS[name]
            def mk(idx, tr_idx, cols=cols):
                X = design(df.iloc[idx], cols, df.iloc[tr_idx]).astype(np.float32)
                return [torch.tensor(X, device=DEV)]
            dim = len(cols) + 4
            p = run_fold("mlp", mk, seasons, y, s, dim)
            out.append(base.assign(model=f"MLP-{name}", learner="neural_net",
                                   pA=p[:, 0], pD=p[:, 1], pH=p[:, 2]))
        mk = lambda idx, tr_idx: lineup_tensors(d, idx, tr_idx)
        p = run_fold("lineup", mk, seasons, y, s, (d["X"].shape[-1], d["ctx"].shape[1] + 4))
        out.append(base.assign(model="LineupNet", learner="neural_net",
                               pA=p[:, 0], pD=p[:, 1], pH=p[:, 2]))
    nn_preds = pd.concat(out, ignore_index=True)
    nn_preds.to_csv(RESULTS / "test_predictions_nn.csv", index=False)
    print(f"training time: {(time.time() - t0) / 60:.1f} min")

    P = pd.read_csv(RESULTS / "test_predictions.csv")
    ol = P[(P["model"] == "M1a") & (P["learner"] == "ordered_logit")].set_index("match_api_id")
    ln = nn_preds[nn_preds["model"] == "LineupNet"].set_index("match_api_id")
    ens = ln.copy()
    ens[["pA", "pD", "pH"]] = (ln[["pA", "pD", "pH"]] + ol.loc[ln.index, ["pA", "pD", "pH"]]) / 2
    ens = ens.reset_index().assign(model="Ensemble (M1a logit + LineupNet)", learner="ensemble")
    P = pd.concat([P, nn_preds, ens], ignore_index=True)
    have = P[P["model"].isin(["Bet365", "Pinnacle"])].groupby("match_api_id")["pA"].apply(
        lambda s: s.notna().all())
    common = set(have[have].index)
    C = P[P["match_api_id"].isin(common)]

    keep = [("benchmark", "Frequencies"), ("ordered_logit", "M0"), ("ordered_logit", "M1a"),
            ("ordered_logit", "M1"), ("ordered_logit", "M3"), ("gradient_boosting", "M1a"),
            ("neural_net", "MLP-M1a"), ("neural_net", "MLP-M3"), ("neural_net", "LineupNet"),
            ("ensemble", "Ensemble (M1a logit + LineupNet)"), ("benchmark", "Bet365"),
            ("benchmark", "Pinnacle")]
    rows = []
    for learner, model in keep:
        g = C[(C["learner"] == learner) & (C["model"] == model)]
        mt = metrics(g[["pA", "pD", "pH"]].values, g["result"])
        mt.pop("_ll")
        rows.append({"learner": learner, "model": model, "n": len(g), **mt})
    table = pd.DataFrame(rows).round(4)
    table.to_csv(RESULTS / "metrics_with_nn.csv", index=False)
    print(f"\n=== Test seasons 2013/14-2015/16, {len(common):,} matches ===")
    print(table.to_string(index=False))

    def ll(learner, model):
        g = C[(C["learner"] == learner) & (C["model"] == model)].sort_values("match_api_id")
        return metrics(g[["pA", "pD", "pH"]].values, g["result"])["_ll"], g
    comps = []
    ref, g = ll("ordered_logit", "M1a")
    blocks = (g["div"] + g["season"] + g["stage"].astype(str)).values
    for learner, model in [("neural_net", "MLP-M1a"), ("neural_net", "MLP-M3"),
                           ("neural_net", "LineupNet"), ("ensemble", "Ensemble (M1a logit + LineupNet)")]:
        a, _ = ll(learner, model)
        comps.append((f"{model} - M1a ordered logit", *block_bootstrap(a - ref, blocks)))
    pin, _ = ll("benchmark", "Pinnacle")
    for learner, model in [("neural_net", "LineupNet"), ("ensemble", "Ensemble (M1a logit + LineupNet)")]:
        a, _ = ll(learner, model)
        comps.append((f"{model} - Pinnacle", *block_bootstrap(a - pin, blocks)))
    boot = pd.DataFrame(comps, columns=["comparison", "mean_diff", "ci_low", "ci_high"])
    boot["verdict"] = np.where(boot["ci_high"] < 0, "first is better",
                               np.where(boot["ci_low"] > 0, "second is better", "no clear difference"))
    boot.round(5).to_csv(RESULTS / "bootstrap_nn.csv", index=False)
    print("\n=== Log-loss differences, 95% block-bootstrap intervals (negative = first better) ===")
    print(boot.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
