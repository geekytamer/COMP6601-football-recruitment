"""Tables, figures and extra checks for the report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import statsmodels.api as sm

from features import UNITS
from models import CLASSES, FEATURE_SETS, RESULTS, metrics
from recruitment import DecisionModel
from sources import ROOT

OUT = RESULTS / "report"
PROCESSED = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
LEAGUE_NAMES = {"D1": "Germany", "E0": "England", "F1": "France", "I1": "Italy", "SP1": "Spain"}
N_BOOT = 4000
GREEN, GREY, ORANGE = "#1e5c4a", "#9aa5b1", "#e9a23b"
PROBS = ["pA", "pD", "pH"]


def load_predictions() -> pd.DataFrame:
    P = pd.concat([pd.read_csv(RESULTS / "test_predictions.csv"),
                   pd.read_csv(RESULTS / "test_predictions_nn.csv")], ignore_index=True)
    logit = P[(P["model"] == "M1a") & (P["learner"] == "ordered_logit")].set_index("match_api_id")
    net = P[P["model"] == "LineupNet"].set_index("match_api_id")
    both = net.copy()
    both[PROBS] = (net[PROBS] + logit.loc[net.index, PROBS]) / 2
    P = pd.concat([P, both.reset_index().assign(model="M1a + LineupNet", learner="average")],
                  ignore_index=True)
    odds = P[P["model"].isin(["Bet365", "Pinnacle"])]
    have = odds.groupby("match_api_id")["pA"].apply(lambda s: s.notna().all())
    return P[P["match_api_id"].isin(have[have].index)].reset_index(drop=True)


def pick(P: pd.DataFrame, model: str, learner: str) -> pd.DataFrame:
    g = P[(P["model"] == model) & (P["learner"] == learner)].sort_values("match_api_id")
    return g.assign(ll=metrics(g[PROBS].values, g["result"])["_ll"])


def table2() -> pd.DataFrame:
    m = pd.read_csv(PROCESSED / "merge_audit.csv")
    p = pd.read_csv(PROCESSED / "player_link_audit.csv")
    slots = pd.read_csv(INTERIM / "lineups.csv", usecols=["player_api_id"])["player_api_id"]
    tm = p[p["season"] >= "2012/2013"]["tm_linked"]
    fifa = p["in_same_season_fifa"].dropna()
    matched = m["fd_matched"].sum()
    return pd.DataFrame([
        ("European Soccer Database", f"{m['esd_matches'].sum():,} matches; "
                                     f"{slots.notna().mean():.1%} of starting slots filled"),
        ("football-data.co.uk (mirror)", f"{matched:,} of {m['esd_matches'].sum():,}; "
                                         f"{matched - m['score_agrees'].sum()} score disagreements"),
        ("FIFA 15-23 player data", f"{fifa.min():.1%} to {fifa.max():.1%} of starts in 2014/15-2015/16"),
        ("Transfermarkt", f"{tm.min():.1%} to {tm.max():.1%} of starts from 2012/13"),
    ], columns=["source", "coverage"])


def table3() -> pd.DataFrame:
    rows, before = [], []
    for name, cols in FEATURE_SETS.items():
        rows.append({"model": name, "inputs": len(cols),
                     "adds": ", ".join(c for c in cols if c not in before)})
        before = cols
    return pd.DataFrame(rows)


TABLE4 = [("Frequencies", "benchmark", "baseline"), ("M0", "ordered_logit", "ordered logit"),
          ("M1a", "ordered_logit", "ordered logit"), ("M1", "ordered_logit", "ordered logit"),
          ("M2", "ordered_logit", "ordered logit"), ("M3", "ordered_logit", "ordered logit"),
          ("M1a", "multinomial_logit", "multinomial logit"), ("M1a", "gradient_boosting", "boosted trees"),
          ("MLP-M1a", "neural_net", "MLP (5 seeds)"), ("LineupNet", "neural_net", "LineupNet"),
          ("M1a + LineupNet", "average", "average"), ("Bet365", "benchmark", "odds"),
          ("Pinnacle", "benchmark", "odds")]


def table4(P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, learner, label in TABLE4:
        g = pick(P, model, learner)
        mt = metrics(g[PROBS].values, g["result"])
        by_season = g.groupby("season")["ll"].mean()
        rows.append({"model": model, "learner": label, "log_loss_mean": by_season.mean(),
                     "log_loss_sd": by_season.std(ddof=1), "log_loss_pooled": mt["log_loss"],
                     "rps": mt["rps"], "brier": mt["brier"], "accuracy": mt["accuracy"], "n": len(g)})
    return pd.DataFrame(rows)


TABLE5 = [("logit", "ordered_logit", "M1a - M0"), ("logit", "ordered_logit", "M1 - M1a"),
          ("logit", "ordered_logit", "M2 - M1"), ("logit", "ordered_logit", "M3 - M2"),
          ("logit", "multinomial_logit", "M1a - M0"), ("logit", "gradient_boosting", "M1a - M0"),
          ("nn", "", "LineupNet - M1a ordered logit"),
          ("nn", "", "Ensemble (M1a logit + LineupNet) - M1a ordered logit"),
          ("nn", "", "MLP-M3 - M1a ordered logit"), ("logit", "ordered_logit", "M1 - Pinnacle"),
          ("nn", "", "Ensemble (M1a logit + LineupNet) - Pinnacle")]


def table5() -> pd.DataFrame:
    logit = pd.read_csv(RESULTS / "bootstrap_log_loss.csv")
    nn = pd.read_csv(RESULTS / "bootstrap_nn.csv").assign(learner="")
    rows = []
    for source, learner, comparison in TABLE5:
        t = logit if source == "logit" else nn
        rows.append(t[(t["learner"] == learner) & (t["comparison"] == comparison)])
    return pd.concat(rows, ignore_index=True)[["comparison", "learner", "mean_diff", "ci_low",
                                              "ci_high", "verdict"]]


def matchweek_interval(g: pd.DataFrame, d: np.ndarray, rng) -> np.ndarray:
    block = pd.factorize(g["div"] + g["season"] + g["stage"].astype(str))[0]
    sums, counts = np.bincount(block, d), np.bincount(block)
    draw = rng.integers(0, len(sums), (N_BOOT, len(sums)))
    return np.percentile(sums[draw].sum(1) / counts[draw].sum(1), [2.5, 97.5])


def gain_splits(P: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    a = pick(P, "M1a", "ordered_logit")
    other = {name: pick(P, name, learner)["ll"].values for name, learner in
             (("Pinnacle", "benchmark"), ("Bet365", "benchmark"), ("M0", "ordered_logit"))}

    def row(name, group, mask):
        g, d = a[mask], (a["ll"].values - other[name])[mask]
        lo, hi = matchweek_interval(g, d, rng)
        verdict = "M1a better" if hi < 0 else f"{name} better" if lo > 0 else "no clear difference"
        return {"comparison": f"M1a - {name}", "group": group, "matches": len(g), "mean_diff": d.mean(),
                "ci_low": lo, "ci_high": hi, "verdict": verdict}

    everything = np.ones(len(a), dtype=bool)
    rows = [row("Pinnacle", "all", everything), row("Bet365", "all", everything)]
    rows += [row("M0", s, (a["season"] == s).values) for s in sorted(a["season"].unique())]
    rows += [row("M0", LEAGUE_NAMES[d], (a["div"] == d).values) for d in sorted(a["div"].unique())]
    return pd.DataFrame(rows)


def choice_without_last_season(P: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(2026)
    early = P[P["season"] < P["season"].max()]
    a = pick(early, "M1a", "ordered_logit")
    rows = []
    for model, learner in early[["model", "learner"]].drop_duplicates().values:
        d = pick(early, model, learner)["ll"].values - a["ll"].values
        lo, hi = matchweek_interval(a, d, rng)
        rows.append({"model": model, "learner": learner, "matches": len(a), "log_loss": a["ll"].mean() + d.mean(),
                     "minus_M1a_logit": d.mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows).sort_values("log_loss")


def validation_by_season() -> pd.DataFrame:
    q = pd.read_csv(RESULTS / "recruitment" / "validation_squad_change.csv")
    last = q["pair"].max()
    groups = [("all", q), ("seasons also used in training", q[q["pair"] != last]),
              (f"unseen season {last}", q[q["pair"] == last])]
    groups += [(s, g) for s, g in q.groupby("pair")]
    rows = []
    for name, g in groups:
        fit = sm.OLS(g["d_ppg"], sm.add_constant(g[["d_quality", "ppg_prev_c"]])).fit(
            cov_type="cluster", cov_kwds={"groups": g["team"]})
        lo, hi = fit.conf_int().loc["d_quality"]
        rows.append({"group": name, "team_seasons": len(g), "slope_ppg_per_point": fit.params["d_quality"],
                     "ci_low": lo, "ci_high": hi, "r2": fit.rsquared})
    return pd.DataFrame(rows)


MATCHUP_OF = {"mx_mid_press": ("MID", "defencePressure"), "mx_def_speed": ("DEF", "buildUpPlaySpeed"),
              "mx_fwd_width": ("FWD", "defenceTeamWidth"), "mx_gk_shoot": ("GK", "chanceCreationShooting")}
OPPONENT_STYLE = [style for _, style in MATCHUP_OF.values()]


def best_position(f: pd.DataFrame, sizes: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = FEATURE_SETS["M3"]
    at = {c: i for i, c in enumerate(cols)}
    n = sizes.sum()
    opponent = lambda t: pd.concat([t[[f"{side}_{s}" for s in OPPONENT_STYLE]].set_axis(OPPONENT_STYLE, axis=1)
                                    for side in ("a", "h")], ignore_index=True).dropna()

    def weights(model, unit, O):
        W = np.zeros((len(O), len(model.beta)))
        rel = {u: (1 / sizes[unit] if u == unit else 0) - 1 / n for u in UNITS}
        W[:, at["ovr_diff"]], W[:, at["weakest_rel_diff"]] = 1 / n, -1 / n
        for u in UNITS:
            W[:, at[f"{u}_rel_diff"]] = rel[u]
        for matchup, (u, style) in MATCHUP_OF.items():
            W[:, at[matchup]] = rel[u] * O[style].values
        W[:, :len(cols)] /= model.sd
        return W

    last = f["season"].max()
    shares, changes = [], []
    for sample, train, test in (("all six seasons", f, f),
                                (f"trained before {last}, opponents of {last}",
                                 f[f["season"] < last], f[f["season"] == last])):
        model, O = DecisionModel(train, cols), opponent(test)
        value = np.stack([weights(model, u, O) @ model.beta for u in UNITS], axis=1)
        best = pd.Series(np.array(UNITS)[value.argmax(axis=1)], index=O.index)

        def share(group, mask):
            s = best[mask].value_counts(normalize=True).reindex(UNITS, fill_value=0)
            shares.append({"sample": sample, "opponents": group, "team_matches": int(mask.sum()),
                           **{f"best_{u}": s[u] for u in UNITS}})
        share("all", pd.Series(True, index=O.index))
        for style in OPPONENT_STYLE:
            low, high = O[style].quantile([0.25, 0.75])
            share(f"lowest quarter of {style}", O[style] <= low)
            share(f"highest quarter of {style}", O[style] >= high)

        average = model.beta[at["ovr_diff"]] / model.sd[at["ovr_diff"]] / n
        for unit, style in MATCHUP_OF.values():
            low, high = O.mean().to_frame().T, O.mean().to_frame().T
            low[style], high[style] = O[style].quantile([0.1, 0.9])
            d = (weights(model, unit, high) - weights(model, unit, low))[0]
            change, se = d @ model.beta, np.sqrt(d @ model.cov @ d)
            changes.append({"sample": sample, "unit": unit, "opponent_style": style,
                            "change_pct": 100 * change / average,
                            "ci_low_pct": 100 * (change - 1.96 * se) / average,
                            "ci_high_pct": 100 * (change + 1.96 * se) / average})
    return pd.DataFrame(shares), pd.DataFrame(changes)


def fig1(f: pd.DataFrame, path) -> pd.DataFrame:
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.6))
    shares = []
    for ax, col, label in ((axes[0], "elo_diff", "Elo difference (home minus away), quintile"),
                           (axes[1], "ovr_diff", "Starting-XI FIFA rating difference, quintile")):
        fifth = pd.qcut(f[col], 5, labels=[1, 2, 3, 4, 5])
        s = pd.crosstab(fifth, f["result"], normalize="index")
        shares.append(s.assign(input=col))
        bottom = np.zeros(5)
        for outcome, name, colour, ink in (("H", "Home win", GREEN, "white"), ("D", "Draw", GREY, "black"),
                                           ("A", "Away win", ORANGE, "white")):
            ax.bar(range(5), s[outcome], 0.8, bottom=bottom, color=colour, label=name)
            for i, v in enumerate(s[outcome]):
                ax.text(i, bottom[i] + v / 2, f"{v:.0%}", ha="center", va="center", color=ink, fontsize=7)
            bottom += s[outcome].values
        ax.set_xticks(range(5), ["1\nlowest", "2", "3", "4", "5\nhighest"], fontsize=7)
        ax.tick_params(axis="y", labelsize=9)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_ylim(0, 1.05)
        ax.set_xlabel(label, fontsize=8)
        ax.set_ylabel("Share of matches", fontsize=8)
    axes[0].legend(ncol=3, fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return pd.concat(shares)


STEPS = [("1. Collect", "ESD, football-data.co.uk,\nFIFA 15-23, Transfermarkt"),
         ("2. Link and check", "teams from shared fixtures; players by ID,\nor birth date + name; 0 score mismatches"),
         ("3. Pre-match features", "Elo, form, starting-XI FIFA rating,\nposition units, tactics, matchups"),
         ("4. Models M0 to M3", "ordered logit (main), multinomial logit,\nboosted trees, neural networks"),
         ("5. Walk-forward test", "2013/14, 2014/15, 2015/16; log loss,\nbookmaker benchmarks, matchweek bootstrap"),
         ("6. Recruitment layer", "replay last season with each candidate;\nageing, cost, budget plans, validation")]


def fig2(path) -> None:
    fig = plt.figure(figsize=(3.5, 5.2))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 3.5)
    ax.set_ylim(5.2, 0)
    ax.axis("off")
    height, gap, top = 0.61, 0.212, 0.257
    for i, (title, text) in enumerate(STEPS):
        y = top + i * (height + gap)
        ax.add_patch(FancyBboxPatch((0.25, y + 0.02), 3.0, height - 0.04, lw=1,
                                    boxstyle="round,pad=0.02,rounding_size=0.03", edgecolor=GREEN,
                                    facecolor="#fff2cc" if i == len(STEPS) - 1 else "#e6f2ec"))
        ax.text(1.75, y + 0.165, title, ha="center", va="center", fontsize=9, weight="bold", color=GREEN)
        ax.text(1.75, y + 0.41, text, ha="center", va="center", fontsize=7)
        if i < len(STEPS) - 1:
            ax.annotate("", xy=(1.75, y + height + gap - 0.01), xytext=(1.75, y + height + 0.025),
                        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.3, shrinkA=0, shrinkB=0))
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig3(P: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(3.4, 6.4))
    for ax, (cls, title) in zip(axes, (("H", "Home win"), ("D", "Draw"), ("A", "Away win"))):
        col = f"p{cls}"
        for model, learner, label, style, colour in (
                ("M1a", "ordered_logit", "M1a ordered logit", "o-", "#1f77b4"),
                ("Pinnacle", "benchmark", "Pinnacle", "s--", "#ff7f0e")):
            g = pick(P, model, learner)
            tenth = pd.qcut(g[col], 10, duplicates="drop")
            cal = g.assign(hit=g["result"] == cls).groupby(tenth, observed=True).agg(
                predicted=(col, "mean"), observed=("hit", "mean"))
            ax.plot(cal["predicted"], cal["observed"], style, color=colour, ms=3.5, label=label)
        ax.plot([0, 0.85], [0, 0.85], color="grey", lw=0.7)
        ax.set_xlim(0, 0.85)
        ax.set_ylim(0, 0.9)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("Observed frequency", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[0].legend(fontsize=7, loc="upper left")
    axes[2].set_xlabel("Predicted probability (decile mean)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    f = pd.read_csv(PROCESSED / "features.csv", low_memory=False)
    f = f[f["result"].isin(CLASSES)].reset_index(drop=True)
    P = load_predictions()
    pv = pd.read_csv(RESULTS / "recruitment" / "position_values.csv")
    sizes = pv[pv["model"].str.startswith("M1a")].set_index("unit")["starters_in_unit"]
    shares, changes = best_position(f, sizes)

    for title, name, table, digits in (
            ("Table II: coverage", "table2_data_coverage", table2(), 4),
            ("Table III: feature sets", "table3_feature_sets", table3(), 4),
            ("Table IV: main comparison", "table4_main_comparison", table4(P), 4),
            ("Table V: paired differences", "table5_bootstrap", table5(), 5),
            ("Gain from the starting-XI rating by season and league (negative = M1a better)",
             "gain_by_season_and_league", gain_splits(P), 4),
            ("Model choice without 2015/16 (positive = worse than the M1a logit)",
             "model_choice_without_2015_16", choice_without_last_season(P), 4),
            ("Squad changes against points per game, by season", "validation_by_season",
             validation_by_season(), 3),
            ("Best position to strengthen, share of opponents", "best_position_by_opponent", shares, 3),
            ("Change in a position's value from a low to a high opponent setting (%)",
             "position_value_by_style", changes, 0)):
        table = table.round(digits)
        table.to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n=== {title} ===\n{table.to_string(index=False)}")

    fig1(f, OUT / "fig1_result_by_strength.png")
    fig2(OUT / "fig2_pipeline.png")
    fig3(P, OUT / "fig3_calibration.png")
    print("\nfigures: results/report/fig1_result_by_strength.png, fig2_pipeline.png, fig3_calibration.png")


if __name__ == "__main__":
    main()
