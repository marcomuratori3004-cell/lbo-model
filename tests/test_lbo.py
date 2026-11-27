import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lbo.model import LBOInputs, irr, max_entry_multiple, run_lbo

EXAMPLE = Path(__file__).parents[1] / "examples" / "atlas_packaging.json"


@pytest.fixture
def inp():
    return LBOInputs.from_json(EXAMPLE)


def test_sources_equal_uses(inp):
    su = run_lbo(inp).sources_uses
    s = su.loc[su.Side == "Sources", "Amount"].sum()
    u = su.loc[su.Side == "Uses", "Amount"].sum()
    assert math.isclose(s, u)


def test_irr_known_value():
    assert math.isclose(irr([-100, 0, 0, 0, 0, 200]), 2 ** (1 / 5) - 1, abs_tol=1e-9)


def test_irr_consistent_with_moic(inp):
    r = run_lbo(inp)
    assert math.isclose((1 + r.irr) ** inp.hold_period, r.moic, rel_tol=1e-9)


def test_attribution_reconciles(inp):
    a = run_lbo(inp).attribution
    assert math.isclose(a.iloc[:-1].sum(), a.iloc[-1], rel_tol=1e-9)


def test_cash_never_below_minimum(inp):
    d = run_lbo(inp).debt
    assert (d["Cash – closing"] >= inp.minimum_cash - 1e-9).all()


def test_debt_balances_roll_forward(inp):
    d = run_lbo(inp).debt
    for name in ("Term Loan B", "Senior Notes"):
        rolled = d[f"{name} – opening"] + d[f"{name} – mandatory repayment"] + d[f"{name} – optional prepayment"]
        assert np.allclose(rolled, d[f"{name} – closing"])
    assert np.allclose(d["HoldCo PIK – opening"] + d["HoldCo PIK – PIK accrual"], d["HoldCo PIK – closing"])


def test_interest_circularity_converged(inp):
    r = run_lbo(inp)
    d, op = r.debt, r.operating
    recomputed = (d["Term Loan B – opening"] + d["Term Loan B – closing"]) / 2 * 0.0775
    assert np.allclose(recomputed, d["Term Loan B – cash interest"])
    assert r.iterations < 100


def test_revolver_draws_when_cash_short(inp):
    stressed = replace(inp, ebitda_margin=[0.09] * inp.years, sweep_pct=1.0)
    d = run_lbo(stressed).debt
    assert d["Revolver – closing"].max() > 0


def test_higher_entry_price_lowers_irr(inp):
    assert run_lbo(inp, entry_multiple=9).irr > run_lbo(inp).irr > run_lbo(inp, entry_multiple=11).irr


def test_max_entry_multiple_hits_target(inp):
    m = max_entry_multiple(inp, 0.20)
    assert math.isclose(run_lbo(inp, entry_multiple=m).irr, 0.20, abs_tol=1e-6)


def test_over_levered_deal_rejected(inp):
    with pytest.raises(ValueError):
        run_lbo(inp, entry_multiple=5.0)   # 6.0x debt > 5.0x purchase price
