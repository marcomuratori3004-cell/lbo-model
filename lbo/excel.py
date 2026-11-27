"""Write the LBO output to a banker-formatted Excel workbook."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

TITLE = Font(size=13, bold=True, color="FFFFFF")
HEADER_FILL = PatternFill("solid", fgColor="1F3864")
SUB_FILL = PatternFill("solid", fgColor="D9E1F2")
BOLD = Font(bold=True)
NUM = '#,##0.0_);(#,##0.0);"–"_)'
PCT = '0.0%_);(0.0%);"–"_)'
MULT = '0.00"x"'

PCT_HINTS = ("margin", "%", "IRR", "paydown")
MULT_HINTS = ("/ EBITDA", "/ cash interest", "x EBITDA", "MOIC", "multiple")
BOLD_HINTS = ("EBITDA", "Levered free cash flow", "closing", "Net income", "Total debt", "Sponsor")


def _fmt_for(label: str) -> str:
    if any(h in label for h in MULT_HINTS):
        return MULT
    if any(h in label for h in PCT_HINTS):
        return PCT
    return NUM


def write_frame(ws, df: pd.DataFrame, title: str, start_row: int = 1, transpose: bool = True) -> int:
    data = df.T if transpose else df
    ncols = len(data.columns) + 1
    ws.cell(row=start_row, column=1, value=title).font = TITLE
    for c in range(1, ncols + 1):
        ws.cell(row=start_row, column=c).fill = HEADER_FILL
    hdr = start_row + 1
    ws.cell(row=hdr, column=1, value=data.columns.name or "").font = BOLD
    for j, col in enumerate(data.columns, 2):
        cell = ws.cell(row=hdr, column=j, value=col)
        cell.font, cell.fill, cell.alignment = BOLD, SUB_FILL, Alignment(horizontal="right")
    ws.cell(row=hdr, column=1).fill = SUB_FILL
    r = hdr + 1
    for label, row in data.iterrows():
        label = str(label)
        bold = any(h in label for h in BOLD_HINTS) and "margin" not in label
        ws.cell(row=r, column=1, value=label).font = Font(bold=bold)
        for j, v in enumerate(row, 2):
            cell = ws.cell(row=r, column=j, value=None if pd.isna(v) else float(v))
            cell.number_format = _fmt_for(label)
            cell.font = Font(bold=bold)
        r += 1
    ws.column_dimensions["A"].width = max(ws.column_dimensions["A"].width or 0, 38)
    for j in range(2, ncols + 1):
        ws.column_dimensions[get_column_letter(j)].width = 12
    return r + 1


def build_workbook(inp, res, sens_entry_exit: pd.DataFrame, sens_year: pd.DataFrame, path: str | Path) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "Summary"
    ws["A1"] = f"{inp.company} – LBO summary ({inp.currency} m)"
    ws["A1"].font = Font(size=14, bold=True)
    rows = [
        ("Entry EV / LTM EBITDA", inp.entry_multiple, MULT),
        ("Exit EV / EBITDA", inp.exit_multiple, MULT),
        ("Holding period (years)", inp.hold_period, "0"),
        ("Sponsor equity invested", res.sponsor_equity, NUM),
        ("Sponsor equity at exit", res.exit_equity, NUM),
        ("MOIC", res.moic, MULT),
        ("IRR", res.irr, PCT),
    ]
    for i, (label, val, fmt) in enumerate(rows, 3):
        ws.cell(row=i, column=1, value=label).font = BOLD
        c = ws.cell(row=i, column=2, value=float(val))
        c.number_format = fmt
    ws.column_dimensions["A"].width = 34
    ws.column_dimensions["B"].width = 14

    su = res.sources_uses.set_index("Item")[["Amount", "% of total", "x EBITDA"]]
    su.columns.name = "Sources & uses"
    nxt = write_frame(ws, su, "Sources & uses", start_row=12, transpose=False)
    attr = res.attribution.to_frame("Amount")
    attr.columns.name = "Value creation"
    write_frame(ws, attr, "Returns attribution", start_row=nxt, transpose=False)

    write_frame(wb.create_sheet("Operating model"), res.operating, "Operating model & levered FCF")
    write_frame(wb.create_sheet("Debt schedule"), res.debt, "Debt schedule")
    write_frame(wb.create_sheet("Credit stats"), res.credit_stats, "Credit statistics")

    s = wb.create_sheet("Sensitivity")
    for top, df, title in ((1, sens_entry_exit, "IRR – entry multiple (rows) x exit multiple (columns)"),
                           (len(sens_entry_exit) + 5, sens_year, "IRR – exit year (rows) x exit multiple (columns)")):
        s.cell(row=top, column=1, value=title).font = TITLE
        for c in range(1, len(df.columns) + 2):
            s.cell(row=top, column=c).fill = HEADER_FILL
        for j, col in enumerate(df.columns, 2):
            cell = s.cell(row=top + 1, column=j, value=float(col))
            cell.number_format, cell.font, cell.fill = '0.0"x"', BOLD, SUB_FILL
        for i, (idx, row) in enumerate(df.iterrows(), top + 2):
            cell = s.cell(row=i, column=1, value=float(idx))
            cell.number_format = '0.0"x"' if "multiple" in (df.index.name or "") else "0"
            cell.font, cell.fill = BOLD, SUB_FILL
            for j, v in enumerate(row, 2):
                s.cell(row=i, column=j, value=float(v)).number_format = PCT
    s.column_dimensions["A"].width = 16

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path
