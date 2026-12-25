"""Checks of the signing calculations."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models import FEATURE_SETS, design
from recruitment import ClubReplay, DecisionModel, Window


def main() -> None:
    w = Window("2015-07-01")
    for name in ("M1a", "M1"):
        model = DecisionModel(w.train, FEATURE_SETS[name])
        te = w.train.tail(300)
        X = design(te, model.cols, w.train)
        ref = np.asarray(model.res.model.predict(model.res.params, exog=X))
        mine = model.probs(model.eta(te[model.cols].astype(float).values, te["div"].values))
        assert np.allclose(ref, mine, atol=1e-8), (name, np.abs(ref - mine).max())

        cr = ClubReplay(w, w.team_id("Liverpool"), model)
        unit_roles = {"GK": ("GK",), "DEF": ("CB", "FB"), "MID": ("CM", "WM"), "FWD": ("ST", "W")}
        for roles in list(unit_roles.values()) + [("FB",), ("CB",), ("WM", "W")]:
            ratings = np.array([50.0, 78.0, 84.0, 90.0])
            gain, starts = cr.single_gains(roles, ratings)
            for r, g in zip(ratings, gain):
                assert abs(cr.replay([(roles, r)]) - g) < 1e-9, (name, roles, r)
            assert abs(gain[0]) < 1e-9 and starts[0] == 0, (gain[0], starts[0])
            if name == "M1a":
                assert np.all(np.diff(gain) >= -1e-12)
        g1 = cr.replay([(("CB", "FB"), 85.0)])
        g2 = cr.replay([(("CB", "FB"), 85.0), (("CB", "FB"), 85.0)])
        assert g2 <= 2 * g1 + 1e-9
        if name == "M1a":
            for r in (80.0, 86.0):
                assert cr.single_gains(("FB",), [r])[0][0] <= cr.single_gains(("CB", "FB"), [r])[0][0] + 1e-12
        empty = [k for k in ("W", "WM", "FB") if not any(k in ro for _, _, ro in cr.xi)]
        for k in empty:
            assert cr.single_gains((k,), [95.0])[0][0] == 0
        print(f"{name}: probabilities, replay equivalence, monotonicity, same-role and role-restriction checks pass")


if __name__ == "__main__":
    main()
