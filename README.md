# LBO Model

A leveraged buyout model in Python covering the full private-equity workflow – sources & uses,
a multi-tranche debt waterfall with cash sweep, PIK debt, credit statistics, sponsor returns and
value-creation attribution – exported to a banker-formatted Excel workbook.

![Returns bridge and deleveraging](output/lbo_returns.png)

## Features

| Area | Details |
|---|---|
| Sources & uses | Purchase EV, cash to balance sheet, M&A and financing fees; sponsor equity as the plug |
| Capital structure | Revolver (with undrawn commitment fee), amortising **Term Loan B** with excess **cash sweep**, bullet **Senior Notes**, **HoldCo PIK** notes |
| Debt waterfall | Mandatory amortisation → revolver draw / repay → sweep, with a minimum cash balance |
| Interest | On average balances; the interest ↔ cash-flow **circularity** is solved by fixed-point iteration (no Excel iterative calc needed) |
| Tax | Tax shield on cash interest, PIK interest and amortised financing fees |
| Credit stats | Total / net leverage, EBITDA / cash interest, (EBITDA − CapEx) / cash interest, cumulative paydown |
| Returns | Sponsor **IRR** and **MOIC**, net of a management option pool |
| Attribution | EBITDA growth vs multiple expansion vs debt paydown vs fee leakage – reconciles exactly to exit equity |
| Sensitivities | IRR by entry × exit multiple and by exit year × exit multiple |
| Ability to pay | Solves for the **maximum entry multiple** that still hits a target IRR |

## Quick start

```bash
pip install -r requirements.txt
python -m lbo examples/atlas_packaging.json --out output --target-irr 0.20
python -m pytest -q
```

Sample output (illustrative company, EUR m – 10.0x entry, 6.0x leverage, 5-year hold):

```
Exit year 2030 at 10.0x  |  equity in 808.0 -> out 1,884.0  |  MOIC 2.33x  IRR 18.4%

Returns attribution
Sponsor equity invested                808.0
EBITDA growth                          931.4
Multiple expansion / (contraction)       0.0
Debt paydown & cash build              371.4
Transaction & financing fees           -63.0
Management option pool                -163.8
Sponsor exit equity                  1,884.0

IRR – entry multiple (rows) x exit multiple (columns)
Exit multiple   9.0   9.5   10.0  10.5  11.0
9.0            21.2% 23.0% 24.7% 26.3% 27.9%
10.0           15.1% 16.8% 18.4% 20.0% 21.5%
11.0           10.5% 12.1% 13.7% 15.2% 16.6%

Maximum entry multiple for a 20% IRR: 9.72x
```

## Excel output

`output/lbo_model.xlsx` – *Summary* (returns, sources & uses, attribution), *Operating model*,
*Debt schedule*, *Credit stats* and *Sensitivity* sheets.

## Tests

The suite checks the accounting identities a reviewer would check by hand: sources = uses,
every debt tranche rolls forward, cash never breaches the minimum, the interest circularity has
converged, IRR is consistent with MOIC, the attribution bridge sums to exit equity, the revolver
draws under a downside case and over-levered structures are rejected.

## Layout

```
lbo/model.py      engine: sources & uses, waterfall, returns, sensitivities
lbo/excel.py      workbook writer
lbo/__main__.py   CLI and charts
examples/         deal assumptions (JSON)
tests/            pytest suite
```

All companies and figures are fictitious.
