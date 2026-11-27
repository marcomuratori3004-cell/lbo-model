"""CLI: python -m lbo examples/atlas_packaging.json --out output/"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .excel import build_workbook
from .model import LBOInputs, irr_by_exit_year, irr_sensitivity, max_entry_multiple, run_lbo


def _charts(inp, res, out: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    a = res.attribution
    labels = ["Equity in", "EBITDA\ngrowth", "Multiple\nexp.", "Debt\npaydown", "Fees", "Mgmt\npool", "Equity out"]
    running = 0.0
    for i, (label, val) in enumerate(zip(labels, a.values)):
        if i in (0, len(a) - 1):
            ax1.bar(i, val, color="#1F3864")
            running = val if i == 0 else running
            top = val
        else:
            ax1.bar(i, abs(val), bottom=running if val >= 0 else running + val,
                    color="#548235" if val >= 0 else "#C00000")
            top = max(running, running + val)
            running += val
        ax1.text(i, top + a.iloc[-1] * 0.015, f"{val:,.0f}", ha="center", fontsize=8)
    ax1.set_xticks(range(len(labels)), labels, fontsize=8)
    ax1.set_title(f"Value creation bridge – IRR {res.irr:.1%}, MOIC {res.moic:.2f}x", fontsize=10)
    ax1.spines[["top", "right"]].set_visible(False)

    cs = res.credit_stats
    ax2.bar(cs.index.astype(str), cs["Total debt"], color="#8EA9DB", label="Total debt")
    ax2.set_ylabel(f"Total debt ({inp.currency} m)")
    ax3 = ax2.twinx()
    ax3.plot(cs.index.astype(str), cs["Total debt / EBITDA"], color="#C00000", marker="o", label="Debt / EBITDA")
    ax3.set_ylabel("Total debt / EBITDA (x)")
    ax2.set_title("Deleveraging profile", fontsize=10)
    ax2.spines[["top"]].set_visible(False)
    fig.suptitle(inp.company, fontsize=12, weight="bold")
    fig.tight_layout()
    fig.savefig(out / "lbo_returns.png", dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description="Run a leveraged buyout model")
    p.add_argument("inputs")
    p.add_argument("--out", default="output")
    p.add_argument("--target-irr", type=float, default=0.20)
    args = p.parse_args()

    inp = LBOInputs.from_json(args.inputs)
    res = run_lbo(inp)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f1 = lambda x: f"{x:,.1f}"

    print(f"\n{inp.company} – LBO ({inp.currency} m)\n")
    print(res.sources_uses.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print()
    print(res.operating[["Revenue", "EBITDA", "Interest expense", "Net income", "Levered free cash flow"]]
          .T.to_string(float_format=f1))
    print()
    print(res.credit_stats[["Total debt", "Total debt / EBITDA", "EBITDA / cash interest"]].T.to_string(float_format=f1))
    print(f"\nExit year {inp.entry_year + inp.hold_period} at {inp.exit_multiple:.1f}x  |  "
          f"equity in {res.sponsor_equity:,.1f} -> out {res.exit_equity:,.1f}  |  "
          f"MOIC {res.moic:.2f}x  IRR {res.irr:.1%}  (circularity converged in {res.iterations} iterations)")
    print("\nReturns attribution")
    print(res.attribution.to_string(float_format=f1))

    m = inp.entry_multiple
    sens = irr_sensitivity(inp, [m - 1, m - 0.5, m, m + 0.5, m + 1], [m - 1, m - 0.5, m, m + 0.5, m + 1])
    print("\nIRR – entry multiple (rows) x exit multiple (columns)")
    print(sens.to_string(float_format=lambda x: f"{x:.1%}"))
    by_year = irr_by_exit_year(inp, [inp.exit_multiple - 1, inp.exit_multiple, inp.exit_multiple + 1])
    print(f"\nMaximum entry multiple for a {args.target_irr:.0%} IRR: {max_entry_multiple(inp, args.target_irr):.2f}x")

    xlsx = build_workbook(inp, res, sens, by_year, out / "lbo_model.xlsx")
    _charts(inp, res, out)
    print(f"\nWrote {xlsx} and {out / 'lbo_returns.png'}")


if __name__ == "__main__":
    main()
