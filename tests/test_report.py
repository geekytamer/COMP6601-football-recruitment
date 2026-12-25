"""The numbers in the report match the saved results."""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results" / "report"


def close(got, want, digits, what):
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    assert np.all(np.abs(got - want) <= 0.5 * 10.0 ** -digits + 1e-9), (what, got, want)


def main() -> None:
    t4 = pd.read_csv(R / "table4_main_comparison.csv").set_index(["model", "learner"])
    for key, row in {
        ("Frequencies", "baseline"): (1.0667, 0.0065, 0.2284, 0.6445, 45.3),
        ("M0", "ordered logit"): (0.9841, 0.0145, 0.2007, 0.5863, 52.0),
        ("M1a", "ordered logit"): (0.9802, 0.0174, 0.1993, 0.5836, 52.6),
        ("M1", "ordered logit"): (0.9814, 0.0187, 0.1997, 0.5846, 52.5),
        ("M2", "ordered logit"): (0.9831, 0.0181, 0.2002, 0.5857, 52.2),
        ("M3", "ordered logit"): (0.9833, 0.0182, 0.2002, 0.5859, 52.2),
        ("M1a", "multinomial logit"): (0.9818, 0.0185, 0.1995, 0.5849, 52.6),
        ("M1a", "boosted trees"): (0.9855, 0.0180, 0.2004, 0.5867, 52.8),
        ("MLP-M1a", "MLP (5 seeds)"): (0.9800, 0.0181, 0.1993, 0.5838, 52.7),
        ("LineupNet", "LineupNet"): (0.9813, 0.0217, 0.1998, 0.5846, 52.3),
        ("M1a + LineupNet", "average"): (0.9791, 0.0196, 0.1991, 0.5831, 52.4),
        ("Bet365", "odds"): (0.9698, 0.0187, 0.1963, 0.5768, 53.2),
        ("Pinnacle", "odds"): (0.9689, 0.0194, 0.1961, 0.5763, 53.3),
    }.items():
        got = t4.loc[key]
        close(got[["log_loss_mean", "log_loss_sd", "rps", "brier"]], row[:4], 4, key)
        close(got["accuracy"] * 100, row[4], 1, key)
    assert (t4["n"] == 5471).all()

    t5 = pd.read_csv(R / "table5_bootstrap.csv")
    close(t5[["mean_diff", "ci_low", "ci_high"]], [
        (-0.0040, -0.0065, -0.0017), (0.0013, -0.0003, 0.0026), (0.0017, 0.0004, 0.0028),
        (0.0003, -0.0002, 0.0008), (-0.0041, -0.0064, -0.0020), (-0.0036, -0.0063, -0.0007),
        (0.0012, -0.0019, 0.0041), (-0.0010, -0.0024, 0.0003), (0.0051, 0.0026, 0.0079),
        (0.0125, 0.0083, 0.0167), (0.0102, 0.0061, 0.0141)], 4, "Table V")

    g = pd.read_csv(R / "gain_by_season_and_league.csv")
    g = g[g["comparison"] == "M1a - M0"].set_index("group")
    for group, row in {"2013/2014": (-0.0068, -0.0102, -0.0032), "2014/2015": (-0.0047, -0.0089, -0.0006),
                       "2015/2016": (-0.0004, -0.0044, 0.0035), "France": (-0.0092, -0.0146, -0.0035),
                       "Italy": (-0.0075, -0.0124, -0.0028), "Spain": (-0.0052, -0.0096, -0.0008),
                       "Germany": (0.0002, -0.0057, 0.0061), "England": (0.0026, -0.0020, 0.0072)}.items():
        close(g.loc[group, ["mean_diff", "ci_low", "ci_high"]], row, 4, group)

    m = pd.read_csv(R / "model_choice_without_2015_16.csv").set_index(["model", "learner"])
    close(m.loc[[("M1a", "ordered_logit"), ("M1", "ordered_logit")], "log_loss"], (0.9726, 0.9739), 4, "model choice")
    ours = m.drop(["Bet365", "Pinnacle"], level="model")
    simple = ours.loc[(slice(None), ["ordered_logit", "multinomial_logit", "gradient_boosting"]), :]
    assert simple["log_loss"].idxmin() == ("M1a", "ordered_logit") and (ours["ci_high"] >= 0).all()

    v = pd.read_csv(R / "validation_by_season.csv").set_index("group")
    for group, n, row in (("all", 419, (0.063, 0.034, 0.092)),
                          ("unseen season 2015/2016", 84, (0.087, 0.022, 0.152))):
        assert v.loc[group, "team_seasons"] == n
        close(v.loc[group, ["slope_ppg_per_point", "ci_low", "ci_high"]], row, 3, group)
    assert v.loc["seasons also used in training", "team_seasons"] == 335

    b = pd.read_csv(R / "best_position_by_opponent.csv")
    b = b[b["sample"] == "all six seasons"].set_index("opponents")
    close(b.loc["all", ["best_MID", "best_DEF", "best_FWD"]] * 100, (50, 36, 14), 0, "best position")
    close(b.loc[["highest quarter of buildUpPlaySpeed", "lowest quarter of buildUpPlaySpeed"],
                "best_DEF"] * 100, (83, 1), 0, "best position by build-up speed")
    c = pd.read_csv(R / "position_value_by_style.csv")
    assert ((c["ci_low_pct"] < 0) & (c["ci_high_pct"] > 0)).all()

    for name in ("fig1_result_by_strength", "fig2_pipeline", "fig3_calibration"):
        assert (R / f"{name}.png").stat().st_size > 10_000, name
    print("Tables IV and V, the season and league gains, the model choice, the squad-change check "
          "and the best-position numbers match the report")


if __name__ == "__main__":
    main()
