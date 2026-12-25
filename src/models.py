"""Models M0 to M3, tested walk-forward against the bookmakers."""
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from statsmodels.miscmodels.ordinal_model import OrderedModel

from features import STYLE, UNITS
from sources import ROOT

warnings.filterwarnings("ignore")
RESULTS = ROOT / "results"
SEASONS = ["2010/2011", "2011/2012", "2012/2013", "2013/2014", "2014/2015", "2015/2016"]
TEST_SEASONS = SEASONS[3:]
CLASSES = ["A", "D", "H"]  # ordered: away win < draw < home win
LEAGUES = ["D1", "F1", "I1", "SP1"]
RNG = np.random.default_rng(2026)

M0 = ["elo_diff", "form_pts_diff", "form_gd_diff", "form_sotd_diff"]
M1A = M0 + ["ovr_diff"]
M1 = M1A + [f"{u}_rel_diff" for u in UNITS] + ["weakest_rel_diff"]
M2 = M1 + [f"h_{s}" for s in STYLE] + [f"a_{s}" for s in STYLE]
M3 = M2 + ["mx_speed_press", "mx_mid_press", "mx_def_speed", "mx_fwd_width", "mx_gk_shoot"]
FEATURE_SETS = {"M0": M0, "M1a": M1A, "M1": M1, "M2": M2, "M3": M3}


def onehot(y: pd.Series) -> np.ndarray:
    return np.stack([(y == c).values for c in CLASSES], axis=1).astype(float)


def metrics(p: np.ndarray, y: pd.Series) -> dict:
    o = onehot(y)
    p = np.clip(p, 1e-12, 1)
    ll = -np.log((p * o).sum(axis=1))
    brier = ((p - o) ** 2).sum(axis=1)
    rps = (((np.cumsum(p, axis=1) - np.cumsum(o, axis=1))[:, :2]) ** 2).sum(axis=1) / 2
    acc = (p.argmax(axis=1) == o.argmax(axis=1)).astype(float)
    return {"log_loss": ll.mean(), "brier": brier.mean(), "rps": rps.mean(), "accuracy": acc.mean(),
            "_ll": ll}


def design(df: pd.DataFrame, cols: list[str], train: pd.DataFrame) -> np.ndarray:
    X = df[cols].astype(float)
    mu, sd = train[cols].astype(float).mean(), train[cols].astype(float).std().replace(0, 1)
    X = ((X.fillna(mu) - mu) / sd).values
    dummies = np.stack([(df["div"] == d).values for d in LEAGUES], axis=1).astype(float)
    return np.hstack([X, dummies])


def fit_predict_ordered(tr, te, cols):
    X_tr, X_te = design(tr, cols, tr), design(te, cols, tr)
    y = pd.Series(pd.Categorical(tr["result"], categories=CLASSES, ordered=True))
    res = OrderedModel(y, X_tr, distr="logit").fit(method="bfgs", disp=False, maxiter=5000)
    return np.asarray(res.model.predict(res.params, exog=X_te)), res


def fit_predict_mnl(tr, te, cols, C):
    X_tr, X_te = design(tr, cols, tr), design(te, cols, tr)
    m = LogisticRegression(C=C, max_iter=5000).fit(X_tr, tr["result"])
    return m.predict_proba(X_te)[:, [list(m.classes_).index(c) for c in CLASSES]]


def fit_predict_gbt(tr, te, cols, params):
    X_tr, X_te = design(tr, cols, tr), design(te, cols, tr)
    m = HistGradientBoostingClassifier(random_state=0, early_stopping=False, **params)
    m.fit(X_tr, tr["result"])
    return m.predict_proba(X_te)[:, [list(m.classes_).index(c) for c in CLASSES]]


MNL_GRID = [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]
GBT_GRID = [dict(learning_rate=lr, max_leaf_nodes=leaves, max_iter=it, min_samples_leaf=60,
                 l2_regularization=1.0)
            for lr in (0.02, 0.05) for leaves in (4, 8) for it in (100, 250, 500)]


def tune(train: pd.DataFrame, cols: list[str], learner: str):
    last = train["season"].max()
    inner_tr, val = train[train["season"] < last], train[train["season"] == last]
    if learner == "mnl":
        scores = [(metrics(fit_predict_mnl(inner_tr, val, cols, C), val["result"])["log_loss"], C)
                  for C in MNL_GRID]
    else:
        scores = [(metrics(fit_predict_gbt(inner_tr, val, cols, p), val["result"])["log_loss"], i)
                  for i, p in enumerate(GBT_GRID)]
        return GBT_GRID[min(scores)[1]]
    return min(scores)[1]


def implied(df: pd.DataFrame, prefix: str) -> np.ndarray:
    inv = 1 / df[[f"{prefix}_a", f"{prefix}_d", f"{prefix}_h"]].astype(float).values
    return inv / inv.sum(axis=1, keepdims=True)


def block_bootstrap(diff: np.ndarray, blocks: np.ndarray, n: int = 1000) -> tuple[float, float, float]:
    ids, inv = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inv, weights=diff)
    counts = np.bincount(inv)
    draws = RNG.integers(0, len(ids), size=(n, len(ids)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return diff.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "processed" / "features.csv", parse_dates=["date"])
    df = df[df["result"].isin(CLASSES)].reset_index(drop=True)

    preds = []
    chosen = []
    for s in TEST_SEASONS:
        tr, te = df[df["season"] < s], df[df["season"] == s]
        base = te[["match_api_id", "div", "season", "stage", "result"]].copy()
        freq = tr["result"].value_counts(normalize=True).reindex(CLASSES).values
        preds.append(base.assign(model="Frequencies", learner="benchmark",
                                 pA=freq[0], pD=freq[1], pH=freq[2]))
        for book, prefix in (("Bet365", "b365"), ("Pinnacle", "pin")):
            p = implied(te, prefix)
            preds.append(base.assign(model=book, learner="benchmark", pA=p[:, 0], pD=p[:, 1], pH=p[:, 2]))
        for name, cols in FEATURE_SETS.items():
            p, _ = fit_predict_ordered(tr, te, cols)
            preds.append(base.assign(model=name, learner="ordered_logit",
                                     pA=p[:, 0], pD=p[:, 1], pH=p[:, 2]))
            C = tune(tr, cols, "mnl")
            p = fit_predict_mnl(tr, te, cols, C)
            preds.append(base.assign(model=name, learner="multinomial_logit",
                                     pA=p[:, 0], pD=p[:, 1], pH=p[:, 2]))
            gp = tune(tr, cols, "gbt")
            p = fit_predict_gbt(tr, te, cols, gp)
            preds.append(base.assign(model=name, learner="gradient_boosting",
                                     pA=p[:, 0], pD=p[:, 1], pH=p[:, 2]))
            chosen.append({"test_season": s, "model": name, "mnl_C": C, **{f"gbt_{k}": v for k, v in gp.items()}})
        print(f"done {s}: trained on {len(tr):,} matches, tested on {len(te):,}")
    P = pd.concat(preds, ignore_index=True)
    P.to_csv(RESULTS / "test_predictions.csv", index=False)
    pd.DataFrame(chosen).to_csv(RESULTS / "chosen_hyperparameters.csv", index=False)

    have_odds = P[P["model"].isin(["Bet365", "Pinnacle"])].groupby("match_api_id")["pA"].apply(
        lambda s: s.notna().all())
    common = set(have_odds[have_odds].index)

    def table(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        rows = []
        for keys, g in frame.groupby(by, sort=False):
            mt = metrics(g[["pA", "pD", "pH"]].values, g["result"])
            mt.pop("_ll")
            rows.append({**dict(zip(by, keys if isinstance(keys, tuple) else (keys,))), "n": len(g), **mt})
        return pd.DataFrame(rows)

    C_ = P[P["match_api_id"].isin(common)]
    overall = table(C_, ["learner", "model"]).round(4)
    overall.to_csv(RESULTS / "metrics_overall.csv", index=False)
    by_season = table(C_, ["learner", "model", "season"]).round(4)
    by_season.to_csv(RESULTS / "metrics_by_season.csv", index=False)
    by_league = table(C_[C_["learner"].isin(["ordered_logit", "benchmark"])], ["model", "div"]).round(4)
    by_league.to_csv(RESULTS / "metrics_by_league.csv", index=False)
    print(f"\nTest matches with Bet365 and Pinnacle odds (common evaluation set): {len(common):,} "
          f"of {P['match_api_id'].nunique():,}")
    print("\n=== Overall, 2013/14-2015/16 (lower is better except accuracy) ===")
    print(overall.to_string(index=False))

    def ll_of(model, learner):
        g = C_[(C_["model"] == model) & (C_["learner"] == learner)].sort_values("match_api_id")
        return metrics(g[["pA", "pD", "pH"]].values, g["result"])["_ll"], g
    comps = []
    for learner in ("ordered_logit", "multinomial_logit", "gradient_boosting"):
        for a, b in (("M1a", "M0"), ("M1", "M1a"), ("M1", "M0"), ("M2", "M1"), ("M3", "M2"),
                     ("M3", "M0")):
            la, g = ll_of(a, learner)
            lb, _ = ll_of(b, learner)
            blocks = (g["div"] + g["season"] + g["stage"].astype(str)).values
            mean, lo, hi = block_bootstrap(la - lb, blocks)
            comps.append({"learner": learner, "comparison": f"{a} - {b}", "mean_diff": mean,
                          "ci_low": lo, "ci_high": hi})
    for model in ("M0", "M1", "M3"):
        la, g = ll_of(model, "ordered_logit")
        for book in ("Bet365", "Pinnacle"):
            lb, _ = ll_of(book, "benchmark")
            blocks = (g["div"] + g["season"] + g["stage"].astype(str)).values
            mean, lo, hi = block_bootstrap(la - lb, blocks)
            comps.append({"learner": "ordered_logit", "comparison": f"{model} - {book}",
                          "mean_diff": mean, "ci_low": lo, "ci_high": hi})
    boot = pd.DataFrame(comps)
    boot["verdict"] = np.where(boot["ci_high"] < 0, "first is better",
                               np.where(boot["ci_low"] > 0, "second is better", "no clear difference"))
    boot.round(5).to_csv(RESULTS / "bootstrap_log_loss.csv", index=False)
    print("\n=== Log-loss differences, 95% block-bootstrap intervals (negative = first model better) ===")
    print(boot.round(5).to_string(index=False))

    rows = []
    for name in ("M1", "M3"):
        cols = FEATURE_SETS[name]
        _, res = fit_predict_ordered(df, df.iloc[:5], cols)
        names = cols + [f"league_{d}" for d in LEAGUES]
        for i, n in enumerate(names):
            rows.append({"model": name, "feature": n, "coef_per_sd": res.params.iloc[i],
                         "std_err": res.bse.iloc[i], "p_value": res.pvalues.iloc[i]})
    coefs = pd.DataFrame(rows).round(4)
    coefs.to_csv(RESULTS / "ordered_logit_coefficients.csv", index=False)
    print("\n=== Ordered logit coefficients (all seasons, per standard deviation; + favours home) ===")
    show = coefs[(coefs["model"] == "M1") | coefs["feature"].str.startswith("mx_")]
    print(show[~show["feature"].str.startswith("league_")].to_string(index=False))

    best = overall[overall["learner"] == "ordered_logit"].sort_values("log_loss").iloc[0]["model"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (cls, col) in zip(axes, (("H", "pH"), ("D", "pD"), ("A", "pA"))):
        for model, learner, style in ((best, "ordered_logit", "o-"), ("Pinnacle", "benchmark", "s--")):
            g = C_[(C_["model"] == model) & (C_["learner"] == learner)]
            bins = pd.qcut(g[col], 10, duplicates="drop")
            cal = g.groupby(bins, observed=True).agg(pred=(col, "mean"),
                                                     obs=("result", lambda r: (r == cls).mean()))
            ax.plot(cal["pred"], cal["obs"], style, label=f"{model}" + (" (ordered logit)" if learner != "benchmark" else ""))
        lim = [0, max(0.85, ax.get_xlim()[1])]
        ax.plot(lim, lim, color="grey", lw=0.8)
        ax.set_title({"H": "Home win", "D": "Draw", "A": "Away win"}[cls])
        ax.set_xlabel("Predicted probability (decile mean)")
        ax.set_ylabel("Observed frequency")
        ax.legend(fontsize=8)
    fig.suptitle("Calibration on test seasons 2013/14-2015/16")
    fig.tight_layout()
    fig.savefig(RESULTS / "calibration.png", dpi=130)
    print(f"\ncalibration plot: results/calibration.png (best ordered-logit model: {best})")


if __name__ == "__main__":
    main()
