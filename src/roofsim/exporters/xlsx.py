"""Excel ``.xlsx`` exporter written with stdlib :mod:`zipfile` + hand-built OOXML.

Sheets: ``Summary`` (one row per result / sweep point), ``Ops`` (one row per op
per result) and ``Sweep`` (only for sweeps: point index, params and the key
metrics).  Numbers (``int`` / finite ``float``) are numeric cells, booleans are
``t="b"`` cells, everything else is an inline string (no shared-strings part).
Row 1 is a bold, frozen header row with an auto-filter.
"""

from __future__ import annotations

import math
import zipfile
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from roofsim.engine.dag_scheduler import StepSimulationResult
from roofsim.engine.sweep import SimulationRecord
from roofsim.exporters._rows import (
    OP_COLUMNS,
    PARAM_PREFIX,
    as_records,
    is_sweep,
    op_rows,
    param_keys,
    result_to_rows,
    summary_columns,
)

SWEEP_METRICS = (
    "status",
    "error",
    "step_ms",
    "dominant_bottleneck",
    "hbm_peak_gb",
    "oom",
    "ttft_ms",
    "tpot_ms",
    "tokens_per_s_per_gpu",
    "cny_per_m_tokens",
    "slo_pass",
)

_NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_NS_PKG_REL = "http://schemas.openxmlformats.org/package/2006/relationships"
_NS_CT = "http://schemas.openxmlformats.org/package/2006/content-types"
_REL_DOC = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument"
_REL_WS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"
_REL_STYLES = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles"
_CT_SHEET = "application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"
_CT_WB = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"
_CT_STYLES = "application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"
_DECL = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'

# XML 1.0 forbids most C0 control characters even when escaped.
_CTRL = {c: None for c in range(32) if c not in (9, 10, 13)}


def col_letter(index: int) -> str:
    """0-based column index -> Excel letters (0 -> A, 26 -> AA)."""
    s = ""
    n = index + 1
    while n:
        n, r = divmod(n - 1, 26)
        s = chr(65 + r) + s
    return s


def _cell_xml(ref: str, value: Any, style: int = 0) -> str:
    st = f' s="{style}"' if style else ""
    if value is None:
        return ""
    if isinstance(value, bool):
        return f'<c r="{ref}" t="b"{st}><v>{int(value)}</v></c>'
    if isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
        return f'<c r="{ref}"{st}><v>{value!r}</v></c>'
    text = escape(str(value).translate(_CTRL))
    return f'<c r="{ref}" t="inlineStr"{st}><is><t xml:space="preserve">{text}</t></is></c>'


def sheet_xml(columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    n_rows = len(rows) + 1
    last = f"{col_letter(max(len(columns) - 1, 0))}{n_rows}"
    out = [
        _DECL,
        f'<worksheet xmlns="{_NS_MAIN}" xmlns:r="{_NS_REL}">',
        f'<dimension ref="A1:{last}"/>',
        '<sheetViews><sheetView workbookViewId="0">'
        '<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>'
        "</sheetView></sheetViews>",
        "<sheetData>",
        '<row r="1">' + "".join(_cell_xml(f"{col_letter(i)}1", c, 1) for i, c in enumerate(columns)) + "</row>",
    ]
    for r, row in enumerate(rows, start=2):
        cells = "".join(_cell_xml(f"{col_letter(i)}{r}", v) for i, v in enumerate(row))
        out.append(f'<row r="{r}">{cells}</row>')
    out.append("</sheetData>")
    if columns:
        out.append(f'<autoFilter ref="A1:{last}"/>')
    out.append("</worksheet>")
    return "".join(out)


def _workbook_xml(names: Sequence[str]) -> str:
    sheets = "".join(
        f'<sheet name="{escape(n)}" sheetId="{i}" r:id="rId{i}"/>' for i, n in enumerate(names, start=1)
    )
    return f'{_DECL}<workbook xmlns="{_NS_MAIN}" xmlns:r="{_NS_REL}"><sheets>{sheets}</sheets></workbook>'


def _workbook_rels(n: int) -> str:
    rels = "".join(
        f'<Relationship Id="rId{i}" Type="{_REL_WS}" Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, n + 1)
    )
    rels += f'<Relationship Id="rId{n + 1}" Type="{_REL_STYLES}" Target="styles.xml"/>'
    return f'{_DECL}<Relationships xmlns="{_NS_PKG_REL}">{rels}</Relationships>'


def _content_types(n: int) -> str:
    over = "".join(
        f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="{_CT_SHEET}"/>'
        for i in range(1, n + 1)
    )
    return (
        f'{_DECL}<Types xmlns="{_NS_CT}">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        f'<Override PartName="/xl/workbook.xml" ContentType="{_CT_WB}"/>'
        f'<Override PartName="/xl/styles.xml" ContentType="{_CT_STYLES}"/>'
        f"{over}</Types>"
    )


_ROOT_RELS = (
    f'{_DECL}<Relationships xmlns="{_NS_PKG_REL}">'
    f'<Relationship Id="rId1" Type="{_REL_DOC}" Target="xl/workbook.xml"/></Relationships>'
)

_STYLES = (
    f'{_DECL}<styleSheet xmlns="{_NS_MAIN}">'
    '<fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
    '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
    '<fills count="2"><fill><patternFill patternType="none"/></fill>'
    '<fill><patternFill patternType="gray125"/></fill></fills>'
    '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
    '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
    '<cellXfs count="2"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
    '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"/></cellXfs>'
    '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
    "</styleSheet>"
)


def write_workbook(sheets: Sequence[tuple[str, Sequence[str], Sequence[Sequence[Any]]]], path: str | Path) -> Path:
    """Write ``[(name, columns, rows), ...]`` as an ``.xlsx`` workbook (deterministic bytes)."""
    p = Path(path)
    names = [s[0] for s in sheets]
    parts: list[tuple[str, str]] = [
        ("[Content_Types].xml", _content_types(len(sheets))),
        ("_rels/.rels", _ROOT_RELS),
        ("xl/workbook.xml", _workbook_xml(names)),
        ("xl/_rels/workbook.xml.rels", _workbook_rels(len(sheets))),
        ("xl/styles.xml", _STYLES),
    ]
    for i, (_, cols, rows) in enumerate(sheets, start=1):
        parts.append((f"xl/worksheets/sheet{i}.xml", sheet_xml(cols, rows)))
    with zipfile.ZipFile(p, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in parts:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, data.encode("utf-8"))
    return p


def workbook_sheets(
    results: Iterable[SimulationRecord | StepSimulationResult],
) -> list[tuple[str, list[str], list[list[Any]]]]:
    records = as_records(results)
    s_cols = summary_columns(records)
    s_rows = [[row.get(c) for c in s_cols] for row in result_to_rows(records)]
    o_rows = [[row.get(c) for c in OP_COLUMNS] for row in op_rows(records)]
    sheets: list[tuple[str, list[str], list[list[Any]]]] = [
        ("Summary", s_cols, s_rows),
        ("Ops", list(OP_COLUMNS), o_rows),
    ]
    if is_sweep(records):
        keys = param_keys(records)
        cols = ["point_index", "scenario", "role", *keys, *SWEEP_METRICS]
        rows = []
        for row in result_to_rows(records):
            rows.append(
                [row.get("point_index"), row.get("scenario"), row.get("role")]
                + [row.get(PARAM_PREFIX + k) for k in keys]
                + [row.get(m) for m in SWEEP_METRICS]
            )
        sheets.append(("Sweep", cols, rows))
    return sheets


def export_xlsx(results: Iterable[SimulationRecord | StepSimulationResult], path: str | Path) -> Path:
    return write_workbook(workbook_sheets(results), path)


__all__ = ["SWEEP_METRICS", "col_letter", "export_xlsx", "sheet_xml", "workbook_sheets", "write_workbook"]
