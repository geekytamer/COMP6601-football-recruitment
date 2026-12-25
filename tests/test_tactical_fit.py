"""Checks of the tactical-fit scores."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tactical_fit import (ROLES, STYLE_COLS, DemandModel, TacticalContext, eligible_from_shares,
                          load_all, role_from_xy, skills_for)


def main() -> None:
    roles = role_from_xy([1, 2, 4, 6, 8, 2, 5, 3, 3, 3, 5], [1, 3, 3, 3, 3, 6, 6, 6, 8, 10, 10])
    assert list(roles) == ["GK", "FB", "CB", "CB", "FB", "WM", "CM", "CM", "WM", "W", "ST"], roles
    s = pd.Series({"GK": 0, "CB": 0.1, "FB": 0.0, "CM": 0.0, "WM": 0.75, "ST": 0.15, "W": 0.0})
    assert eligible_from_shares(s) == ("WM", "W"), eligible_from_shares(s)

    when = pd.Timestamp("2015-07-01")
    ctx = TacticalContext(when)
    lu, slots, pa, tac = load_all()
    assert ctx.attrs["date"].max() < when
    assert ctx.seasons[-1] == "2014/2015"
    train = slots[(slots["season"] <= ctx.season) & (slots["date"] < when)]
    for role in ROLES:
        g = train[train["role"] == role]
        Z = ctx.style.z(g, role)
        r = g["overall_rating"].values
        corr = np.array([np.corrcoef(Z[:, k], r)[0, 1] for k in range(Z.shape[1])])
        assert np.nanmax(np.abs(corr)) < 0.02, (role, np.nanmax(np.abs(corr)))
    dm = ctx.demand_model
    for role in ROLES:
        assert np.allclose(dm.demand(dm.xbar[role], role), 0)
    t = ctx.role_slots.index[0]
    ids = ctx.role_share.index[:50]
    ids = [i for i in ids if i in ctx.attrs.index][:20]
    f = ctx.fit(ids, t, "CM")
    Z = ctx.player_style(ids, "CM")
    assert np.allclose(f["fit_tactical"].values, Z @ ctx.demand(t, "CM"))
    names = {"heading", "short passing", "long passing", "ball control", "sprint speed", "shot power",
             "long shots", "standing tackle", "sliding tackle", "attacking work rate", "defensive work rate"}
    names |= {s.replace("_", " ") for s in skills_for("CM")}
    for txt in f["fit_reasons"]:
        for group in filter(None, txt.split("; ")):
            head, items = group.split(": ")
            assert head in ("fits", "against"), group
            for part in items.split(", "):
                level, skill = part.split(" ", 1)
                assert level in ("high", "low") and skill in names, part
    one = DemandModel(ctx.profiles, ctx.cs, ["2014/2015"])
    assert all(one.n[r] <= 100 for r in ROLES), one.n
    print(f"tactical fit: roles, eligibility, no look-ahead, style independent of rating, zero demand "
          f"at the average club, fit = style . demand, season restriction - all pass "
          f"({len(STYLE_COLS)} club-style inputs)")


if __name__ == "__main__":
    main()
