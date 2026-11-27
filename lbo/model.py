"""Leveraged buyout model.

Covers the full private-equity paper-LBO / full-LBO workflow:
  * Sources & uses with transaction and financing fees, sponsor equity as the plug
  * Multi-tranche capital structure: revolver, amortising Term Loan B with excess-cash sweep,
    bullet senior notes (cash or PIK interest)
  * Operating model -> levered free cash flow -> debt waterfall
  * Interest on average balances, with the circularity solved by fixed-point iteration
  * Credit statistics (leverage, interest coverage) and sponsor returns (IRR, MOIC)
  * Returns attribution: EBITDA growth vs multiple expansion vs deleveraging
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd


@dataclass
class Tranche:
    name: str
    multiple_of_ebitda: float           # amount raised = multiple x entry EBITDA
    rate: float                         # cash interest rate (fixed, or spread + base for floating)
    amortization_pct: float = 0.0       # mandatory annual amortisation, % of original principal
    sweep: bool = False                 # participates in the excess cash sweep
    pik: bool = False                   # interest accrues to principal instead of being paid in cash
    maturity_years: int = 7


@dataclass
class Revolver:
    commitment: float
    rate: float
    undrawn_fee: float = 0.0035


@dataclass
class LBOInputs:
    company: str
    currency: str
    entry_year: int
    ltm_revenue: float
    ltm_ebitda: float
    entry_multiple: float
    revenue_growth: List[float]
    ebitda_margin: List[float]
    da_pct_revenue: List[float]
    capex_pct_revenue: List[float]
    nwc_pct_revenue: List[float]
    base_nwc: float
    tax_rate: float
    tranches: List[Tranche]
    revolver: Revolver
    exit_multiple: float
    minimum_cash: float = 25.0
    cash_to_balance_sheet: float = 25.0     # cash funded at close
    transaction_fee_pct: float = 0.02      # % of enterprise value (M&A advisory, legal, etc.)
    financing_fee_pct: float = 0.025       # % of funded debt, capitalised and amortised
    financing_fee_amort_years: int = 7
    sweep_pct: float = 1.0                 # share of excess cash used to prepay sweep tranches
    management_option_pool: float = 0.0    # % of exit equity value paid to management
    average_balance_interest: bool = True
    exit_year: Optional[int] = None        # years after close; defaults to projection length

    @classmethod
    def from_json(cls, path: str | Path) -> "LBOInputs":
        raw = json.loads(Path(path).read_text())
        raw["tranches"] = [Tranche(**t) for t in raw["tranches"]]
        raw["revolver"] = Revolver(**raw["revolver"])
        return cls(**raw)

    @property
    def years(self) -> int:
        return len(self.revenue_growth)

    @property
    def hold_period(self) -> int:
        return self.exit_year or self.years


@dataclass
class LBOResult:
    sources_uses: pd.DataFrame
    operating: pd.DataFrame
    debt: pd.DataFrame
    credit_stats: pd.DataFrame
    sponsor_equity: float
    exit_equity: float
    moic: float
    irr: float
    attribution: pd.Series
    iterations: int


def sources_and_uses(inp: LBOInputs) -> tuple[pd.DataFrame, dict]:
    ev = inp.ltm_ebitda * inp.entry_multiple
    debt = {t.name: t.multiple_of_ebitda * inp.ltm_ebitda for t in inp.tranches}
    funded_debt = sum(debt.values())
    fin_fees = funded_debt * inp.financing_fee_pct
    txn_fees = ev * inp.transaction_fee_pct
    uses = {
        "Purchase enterprise value": ev,
        "Cash to balance sheet": inp.cash_to_balance_sheet,
        "Transaction fees": txn_fees,
        "Financing fees": fin_fees,
    }
    total_uses = sum(uses.values())
    equity = total_uses - funded_debt
    if equity <= 0:
        raise ValueError("Debt exceeds total uses – sponsor equity would be negative")
    sources = {**debt, "Sponsor equity": equity}

    rows = [("Sources", k, v) for k, v in sources.items()] + [("Uses", k, v) for k, v in uses.items()]
    df = pd.DataFrame(rows, columns=["Side", "Item", "Amount"])
    df["% of total"] = df["Amount"] / total_uses
    df["x EBITDA"] = df["Amount"] / inp.ltm_ebitda
    meta = {"ev": ev, "debt": debt, "equity": equity, "fin_fees": fin_fees, "total": total_uses}
    return df, meta


def irr(cash_flows: List[float]) -> float:
    """IRR by bisection on NPV (robust for conventional cash flows)."""
    if all(cf <= 0 for cf in cash_flows[1:]):
        return -1.0                       # total loss
    lo, hi = -0.9999, 10.0
    npv = lambda r: sum(cf / (1 + r) ** t for t, cf in enumerate(cash_flows))
    if npv(lo) * npv(hi) > 0:
        raise ValueError("IRR not bracketed")
    for _ in range(300):
        mid = (lo + hi) / 2
        if npv(lo) * npv(mid) <= 0:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def run_lbo(inp: LBOInputs, entry_multiple: float | None = None, exit_multiple: float | None = None,
            exit_year: int | None = None, max_iter: int = 100, tol: float = 1e-8) -> LBOResult:
    if entry_multiple is not None or exit_multiple is not None or exit_year is not None:
        from dataclasses import replace
        inp = replace(inp,
                      entry_multiple=entry_multiple if entry_multiple is not None else inp.entry_multiple,
                      exit_multiple=exit_multiple if exit_multiple is not None else inp.exit_multiple,
                      exit_year=exit_year if exit_year is not None else inp.exit_year)
    su, meta = sources_and_uses(inp)
    n = inp.years
    hold = inp.hold_period
    if not 1 <= hold <= n:
        raise ValueError(f"exit year must be between 1 and {n}")
    years = [inp.entry_year + i for i in range(1, n + 1)]

    # ---- operating model (independent of financing)
    rev = inp.ltm_revenue * np.cumprod(1 + np.array(inp.revenue_growth))
    ebitda = rev * np.array(inp.ebitda_margin)
    da = rev * np.array(inp.da_pct_revenue)
    capex = rev * np.array(inp.capex_pct_revenue)
    nwc = rev * np.array(inp.nwc_pct_revenue)
    d_nwc = np.diff(np.concatenate([[inp.base_nwc], nwc]))
    fee_amort = np.array([meta["fin_fees"] / inp.financing_fee_amort_years
                          if i < inp.financing_fee_amort_years else 0.0 for i in range(n)])

    # ---- debt waterfall with interest circularity
    names = [t.name for t in inp.tranches]
    orig = meta["debt"]
    interest_guess = np.zeros(n)
    iterations = 0
    for iterations in range(1, max_iter + 1):
        bal_open = {k: np.zeros(n) for k in names}
        bal_close = {k: np.zeros(n) for k in names}
        mand = {k: np.zeros(n) for k in names}
        opt = {k: np.zeros(n) for k in names}
        cash_int = {k: np.zeros(n) for k in names}
        pik_int = {k: np.zeros(n) for k in names}
        rcf_open, rcf_close, rcf_draw, rcf_int = (np.zeros(n) for _ in range(4))
        cash_open, cash_close = np.zeros(n), np.zeros(n)
        ebt, taxes, lfcf = np.zeros(n), np.zeros(n), np.zeros(n)

        prev = dict(orig)
        prev_rcf, prev_cash = 0.0, inp.cash_to_balance_sheet
        total_interest = np.zeros(n)
        for i in range(n):
            # Interest uses this iteration's guess of the average balance for the current year.
            ebt[i] = ebitda[i] - da[i] - fee_amort[i] - interest_guess[i]
            taxes[i] = max(ebt[i], 0.0) * inp.tax_rate
            for t in inp.tranches:
                bal_open[t.name][i] = prev[t.name]
            rcf_open[i], cash_open[i] = prev_rcf, prev_cash

            # PIK interest accrues before repayments
            for t in inp.tranches:
                if t.pik:
                    pik_int[t.name][i] = prev[t.name] * t.rate
            cash_interest_guess = interest_guess[i] - sum(pik_int[k][i] for k in names)

            lfcf[i] = ebitda[i] - cash_interest_guess - taxes[i] - capex[i] - d_nwc[i]

            # mandatory amortisation (and bullet at maturity)
            available = prev_cash - inp.minimum_cash + lfcf[i]
            bal = {k: prev[k] + pik_int[k][i] for k in names}
            for t in inp.tranches:
                due = orig[t.name] * t.amortization_pct
                if i + 1 == t.maturity_years:
                    due = bal[t.name]
                due = min(due, bal[t.name])
                mand[t.name][i] = due
                bal[t.name] -= due
                available -= due

            # revolver: draw if short, repay if long
            if available < 0:
                draw = min(-available, inp.revolver.commitment - prev_rcf)
                rcf_draw[i] = draw
                available += draw
            else:
                repay = min(available, prev_rcf)
                rcf_draw[i] = -repay
                available -= repay
            rcf_close[i] = prev_rcf + rcf_draw[i]

            # excess cash sweep into prepayable tranches, in order of seniority
            sweep_cash = max(available, 0.0) * inp.sweep_pct
            for t in inp.tranches:
                if t.sweep and sweep_cash > 0:
                    pay = min(sweep_cash, bal[t.name])
                    opt[t.name][i] = pay
                    bal[t.name] -= pay
                    sweep_cash -= pay
                    available -= pay
            cash_close[i] = inp.minimum_cash + available

            for t in inp.tranches:
                bal_close[t.name][i] = bal[t.name]
                if not t.pik:   # PIK interest was accrued on the opening balance above
                    basis = (bal_open[t.name][i] + bal_close[t.name][i]) / 2 if inp.average_balance_interest \
                        else bal_open[t.name][i]
                    cash_int[t.name][i] = basis * t.rate
            rcf_basis = (rcf_open[i] + rcf_close[i]) / 2 if inp.average_balance_interest else rcf_open[i]
            rcf_int[i] = rcf_basis * inp.revolver.rate + \
                (inp.revolver.commitment - rcf_basis) * inp.revolver.undrawn_fee
            total_interest[i] = rcf_int[i] + sum(cash_int[k][i] + pik_int[k][i] for k in names)

            prev = {k: bal_close[k][i] for k in names}
            prev_rcf, prev_cash = rcf_close[i], cash_close[i]

        if np.max(np.abs(total_interest - interest_guess)) < tol:
            break
        interest_guess = total_interest
    else:
        raise RuntimeError("interest circularity did not converge")

    interest = total_interest
    net_income = (ebitda - da - fee_amort - interest) - taxes
    operating = pd.DataFrame({
        "Revenue": rev, "EBITDA": ebitda, "EBITDA margin": inp.ebitda_margin, "D&A": da,
        "EBIT": ebitda - da, "Financing fee amortisation": fee_amort, "Interest expense": interest,
        "Pre-tax income": ebitda - da - fee_amort - interest, "Taxes": taxes, "Net income": net_income,
        "CapEx": capex, "Change in NWC": d_nwc, "Levered free cash flow": lfcf,
    }, index=pd.Index(years, name="Year"))

    debt_cols = {"Revolver – opening": rcf_open, "Revolver – draw / (repay)": rcf_draw,
                 "Revolver – closing": rcf_close, "Revolver – interest & fees": rcf_int}
    for k in names:
        debt_cols[f"{k} – opening"] = bal_open[k]
        if any(pik_int[k]):
            debt_cols[f"{k} – PIK accrual"] = pik_int[k]
        debt_cols[f"{k} – mandatory repayment"] = -mand[k]
        debt_cols[f"{k} – optional prepayment"] = -opt[k]
        debt_cols[f"{k} – closing"] = bal_close[k]
        debt_cols[f"{k} – cash interest"] = cash_int[k]
    debt_cols["Cash – closing"] = cash_close
    debt = pd.DataFrame(debt_cols, index=pd.Index(years, name="Year"))

    total_debt = rcf_close + sum(bal_close[k] for k in names)
    net_debt = total_debt - cash_close
    cash_interest_paid = interest - sum(pik_int[k] for k in names)
    credit = pd.DataFrame({
        "Total debt": total_debt,
        "Net debt": net_debt,
        "Total debt / EBITDA": total_debt / ebitda,
        "Net debt / EBITDA": net_debt / ebitda,
        "EBITDA / cash interest": ebitda / np.where(cash_interest_paid == 0, np.nan, cash_interest_paid),
        "(EBITDA − CapEx) / cash interest": (ebitda - capex) / np.where(cash_interest_paid == 0, np.nan,
                                                                        cash_interest_paid),
        "Cumulative debt paydown %": 1 - total_debt / sum(orig.values()),
    }, index=pd.Index(years, name="Year"))

    # ---- exit and returns
    h = hold - 1
    exit_ev = ebitda[h] * inp.exit_multiple
    exit_net_debt = net_debt[h]
    gross_equity = exit_ev - exit_net_debt
    exit_equity = max(gross_equity, 0.0) * (1 - inp.management_option_pool)   # limited liability
    equity_in = meta["equity"]
    moic = exit_equity / equity_in
    flows = [-equity_in] + [0.0] * (hold - 1) + [exit_equity]
    rate = irr(flows)

    # value-creation bridge (from entry equity to exit equity)
    entry_net_debt = sum(orig.values()) - inp.cash_to_balance_sheet
    ebitda_growth = (ebitda[h] - inp.ltm_ebitda) * inp.entry_multiple
    multiple_exp = (inp.exit_multiple - inp.entry_multiple) * ebitda[h]
    deleveraging = entry_net_debt - exit_net_debt
    leakage = meta["ev"] - entry_net_debt - equity_in          # = -(transaction + financing fees)
    mgmt = -(gross_equity * inp.management_option_pool)
    attribution = pd.Series({
        "Sponsor equity invested": equity_in,
        "EBITDA growth": ebitda_growth,
        "Multiple expansion / (contraction)": multiple_exp,
        "Debt paydown & cash build": deleveraging,
        "Transaction & financing fees": leakage,
        "Management option pool": mgmt,
        "Sponsor exit equity": exit_equity,
    })

    return LBOResult(su, operating, debt, credit, equity_in, exit_equity, moic, rate, attribution, iterations)


def irr_sensitivity(inp: LBOInputs, entry_multiples: List[float], exit_multiples: List[float]) -> pd.DataFrame:
    data = [[run_lbo(inp, entry_multiple=en, exit_multiple=ex).irr for ex in exit_multiples] for en in entry_multiples]
    return pd.DataFrame(data, index=pd.Index(entry_multiples, name="Entry multiple"),
                        columns=pd.Index(exit_multiples, name="Exit multiple"))


def irr_by_exit_year(inp: LBOInputs, exit_multiples: List[float]) -> pd.DataFrame:
    yrs = list(range(3, inp.years + 1))
    data = [[run_lbo(inp, exit_multiple=ex, exit_year=y).irr for ex in exit_multiples] for y in yrs]
    return pd.DataFrame(data, index=pd.Index(yrs, name="Exit year"),
                        columns=pd.Index(exit_multiples, name="Exit multiple"))


def max_entry_multiple(inp: LBOInputs, target_irr: float = 0.20, lo: float = 4.0, hi: float = 25.0) -> float:
    """Highest entry EV/EBITDA a sponsor can pay and still hit the target IRR (ability-to-pay analysis)."""
    for _ in range(80):
        mid = (lo + hi) / 2
        try:
            ok = run_lbo(inp, entry_multiple=mid).irr >= target_irr
        except ValueError:
            ok = True
        lo, hi = (mid, hi) if ok else (lo, mid)
    return (lo + hi) / 2
