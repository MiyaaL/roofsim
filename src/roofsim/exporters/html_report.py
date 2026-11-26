"""Standalone HTML report (one file, inline CSS/JS/SVG, no external resources).

Sections: summary cards per result, per-result time-by-bound stacked bar,
per-op stacked bound breakdown (the four per-resource bounds ``t_compute``,
``t_hbm``, ``t_comm``, ``t_launch`` × ``repeat`` stacked; a tick marks the op
time = the largest bound), a log-log roofline scatter (arithmetic intensity vs
achieved FLOP/s, with the chip's per-dtype compute ceilings and the HBM
bandwidth ceiling ``AI * BW``) and a sweep table.  All charts are generated as
SVG on the Python side so the report renders without JavaScript; a small inline
script only adds hover tooltips.  The raw data is embedded as JSON in
``<script type="application/json" id="roofsim-data">``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from html import escape
from pathlib import Path
from typing import Any

from roofsim.cost.roofline import BOUND_TYPES, OpCostResult
from roofsim.engine.dag_scheduler import StepSimulationResult
from roofsim.engine.sweep import SimulationRecord
from roofsim.exporters._rows import (
    PARAM_PREFIX,
    as_records,
    is_sweep,
    ok_records,
    op_metrics,
    op_rows,
    param_keys,
    result_to_rows,
    top_ops,
)
from roofsim.exporters.table import fmt

#: Reference categorical slots 1-4 (light, dark) for the four bound types.
BOUND_COLORS: dict[str, tuple[str, str]] = {
    "compute": ("#2a78d6", "#3987e5"),
    "hbm": ("#eb6834", "#d95926"),
    "comm": ("#1baf7a", "#199e70"),
    "launch": ("#eda100", "#c98500"),
}
MAX_OP_CHARTS = 6
TOP_N_OPS = 20

_CSS = """
.viz-root{color-scheme:light;--surface-1:#fcfcfb;--surface-2:#f3f2ef;--text-primary:#0b0b0b;
--text-secondary:#52514e;--text-muted:#7a7974;--grid:#e4e3df;--axis:#b9b8b2;--bad:#c62828;--good:#2e7d32;
%(light)s}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#1a1a19;--surface-2:#242422;--text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#8f8e86;
--grid:#33332f;--axis:#55544f;--bad:#ef6b6b;--good:#0ca30c;%(dark)s}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#1a1a19;--surface-2:#242422;
--text-primary:#f0efec;--text-secondary:#c3c2b7;--text-muted:#8f8e86;--grid:#33332f;--axis:#55544f;
--bad:#ef6b6b;--good:#0ca30c;%(dark)s}
body{margin:0}
.viz-root{background:var(--surface-1);color:var(--text-primary);font:14px/1.45 system-ui,-apple-system,
"Segoe UI",sans-serif;padding:24px 32px;min-height:100vh}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 8px}h3{font-size:14px;margin:18px 0 6px;
color:var(--text-secondary)}
.sub{color:var(--text-secondary);margin:0 0 16px}
.cards{display:flex;flex-wrap:wrap;gap:12px}
.card{background:var(--surface-2);border-radius:8px;padding:12px 16px;min-width:230px}
.card .t{font-weight:600;margin-bottom:6px}.card .big{font-size:26px;font-weight:600}
.card .k{color:var(--text-secondary)}
.bad{color:var(--bad);font-weight:600}.good{color:var(--good);font-weight:600}
.legend{display:flex;gap:16px;margin:6px 0;color:var(--text-secondary)}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;margin:6px 0}
th,td{padding:4px 10px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th{color:var(--text-secondary);font-weight:600}td:first-child,th:first-child{text-align:left}
.scroll{overflow-x:auto}
svg text{fill:var(--text-secondary);font-size:11px}svg .grid{stroke:var(--grid)}svg .axis{stroke:var(--axis)}
svg .ceil{stroke:var(--text-muted);stroke-dasharray:4 3;fill:none;stroke-width:1.5}
svg [data-tip]:hover{opacity:.8}
#tip{position:fixed;pointer-events:none;background:var(--surface-2);color:var(--text-primary);
border:1px solid var(--axis);border-radius:6px;padding:6px 8px;font-size:12px;white-space:pre;display:none;z-index:9}
details summary{cursor:pointer;color:var(--text-secondary)}
"""

_JS = """
(function(){var tip=document.getElementById('tip');
document.addEventListener('mousemove',function(e){var t=e.target.closest&&e.target.closest('[data-tip]');
if(!t){tip.style.display='none';return;}tip.textContent=t.getAttribute('data-tip');tip.style.display='block';
tip.style.left=(e.clientX+14)+'px';tip.style.top=(e.clientY+14)+'px';});})();
"""


def _css() -> str:
    light = "".join(f"--b-{b}:{c[0]};" for b, c in BOUND_COLORS.items())
    dark = "".join(f"--b-{b}:{c[1]};" for b, c in BOUND_COLORS.items())
    return _CSS % {"light": light, "dark": dark}


def _legend() -> str:
    items = "".join(f'<span><i style="background:var(--b-{b})"></i>{b}</span>' for b in BOUND_TYPES)
    return f'<div class="legend">{items}</div>'


def _a(s: Any) -> str:
    return escape(str(s), quote=True)


def _nice_log_ticks(lo: float, hi: float) -> list[float]:
    a, b = math.floor(math.log10(lo)), math.ceil(math.log10(hi))
    return [10.0**k for k in range(a, b + 1)]


# --------------------------------------------------------------------------- #
# Charts                                                                      #
# --------------------------------------------------------------------------- #
def time_by_bound_svg(res: StepSimulationResult, width: int = 640) -> str:
    totals = {
        "compute": res.compute_bound_ms,
        "hbm": res.hbm_bound_ms,
        "comm": res.comm_bound_ms,
        "launch": res.launch_bound_ms,
    }
    total = sum(totals.values())
    h, pad = 30, 4
    out = [f'<svg width="{width}" height="{h + 22}" role="img" aria-label="Op time by dominant bound">']
    x = 0.0
    for b in BOUND_TYPES:
        v = totals[b]
        if v <= 0 or total <= 0:
            continue
        w = v / total * width
        tip = f"{b}: {fmt(v)} ms ({v / total:.1%} of Σ op time)"
        out.append(
            f'<rect x="{x:.2f}" y="{pad}" width="{max(w - 2, 0.5):.2f}" height="{h - pad}" rx="4" '
            f'fill="var(--b-{b})" data-tip="{_a(tip)}"><title>{_a(tip)}</title></rect>'
        )
        if w > 70:
            out.append(f'<text x="{x + 6:.2f}" y="{h + 16}">{b} {v / total:.0%}</text>')
        x += w
    out.append("</svg>")
    return "".join(out)


def op_breakdown_svg(ops: Sequence[OpCostResult], width: int = 760) -> str:
    """Stacked per-resource bound bars (×repeat) per op; a tick marks the op time."""
    if not ops:
        return "<p class=sub>No ops.</p>"
    label_w, row_h, bar_h = 220, 22, 14
    plot_w = width - label_w - 90
    stacks = [
        [(b, getattr(o, f"t_{b}_ms") * o.repeat) for b in BOUND_TYPES]
        for o in ops
    ]
    vmax = max((sum(v for _, v in s) for s in stacks), default=0.0) or 1.0
    height = row_h * len(ops) + 24
    out = [f'<svg width="{width}" height="{height}" role="img" aria-label="Per-op bound breakdown">']
    for i, (o, stack) in enumerate(zip(ops, stacks, strict=True)):
        y = i * row_h + 4
        name = o.name or o.node_id
        if len(name) > 32:
            name = name[:31] + "…"
        out.append(f'<text x="{label_w - 8}" y="{y + bar_h - 3}" text-anchor="end">{_a(name)}</text>')
        x = float(label_w)
        for b, v in stack:
            if v <= 0:
                continue
            w = v / vmax * plot_w
            tip = (
                f"{o.node_id} ({o.op_type}) ×{o.repeat}\n{b}: {fmt(v)} ms\n"
                f"op time: {fmt(o.t_total_ms)} ms ({o.bound_type}-bound)"
            )
            out.append(
                f'<rect x="{x:.2f}" y="{y}" width="{max(w - 2, 0.5):.2f}" height="{bar_h}" rx="3" '
                f'fill="var(--b-{b})" data-tip="{_a(tip)}"><title>{_a(tip)}</title></rect>'
            )
            x += w
        tick = label_w + o.t_total_ms / vmax * plot_w
        out.append(
            f'<line x1="{tick:.2f}" x2="{tick:.2f}" y1="{y - 2}" y2="{y + bar_h + 2}" '
            'stroke="var(--text-primary)" stroke-width="2"/>'
        )
        out.append(f'<text x="{x + 6:.2f}" y="{y + bar_h - 3}">{fmt(o.t_total_ms)} ms</text>')
    out.append(
        f'<text x="{label_w}" y="{height - 6}">Bar = Σ per-resource bounds × repeat (ms); '
        "tick = op time (max bound × repeat)</text>"
    )
    out.append("</svg>")
    return "".join(out)


def roofline_svg(rec: SimulationRecord, width: int = 640, height: int = 380) -> str:
    """Log-log roofline: x = FLOP/byte, y = achieved TFLOP/s per rank."""
    res = rec.result
    assert res is not None
    pts = []
    for o in res.op_results:
        m = op_metrics(o)
        if m["arithmetic_intensity"] and m["achieved_tflops"]:
            pts.append((m["arithmetic_intensity"], m["achieved_tflops"], o))
    if not pts:
        return "<p class=sub>No FLOP-carrying ops to plot.</p>"
    hw = rec.hardware or {}
    bw_tbps = float(hw.get("hbm_bandwidth_tbps", 0.0) or 0.0)
    used = {o.effective_compute_dtype or o.compute_dtype for _, _, o in pts}
    peaks = {
        d: float(v) * 1e3
        for d, v in (hw.get("compute_pflops") or {}).items()
        if d in used and v and float(v) > 0
    }
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts] + list(peaks.values())
    x_lo, x_hi = min(xs) / 3, max(xs) * 3
    if peaks and bw_tbps > 0:
        x_hi = max(x_hi, max(peaks.values()) / bw_tbps * 3)  # show the ridge point
    y_lo, y_hi = min(ys) / 3, max(ys) * 2
    ml, mr, mt, mb = 60, 16, 12, 40
    pw, ph = width - ml - mr, height - mt - mb

    def sx(v: float) -> float:
        return ml + (math.log10(v) - math.log10(x_lo)) / (math.log10(x_hi) - math.log10(x_lo)) * pw

    def sy(v: float) -> float:
        return mt + ph - (math.log10(v) - math.log10(y_lo)) / (math.log10(y_hi) - math.log10(y_lo)) * ph

    out = [f'<svg width="{width}" height="{height}" role="img" aria-label="Roofline scatter">']
    for t in _nice_log_ticks(x_lo, x_hi):
        if x_lo <= t <= x_hi:
            out.append(f'<line class="grid" x1="{sx(t):.1f}" x2="{sx(t):.1f}" y1="{mt}" y2="{mt + ph}"/>')
            out.append(f'<text x="{sx(t):.1f}" y="{mt + ph + 14}" text-anchor="middle">{t:g}</text>')
    for t in _nice_log_ticks(y_lo, y_hi):
        if y_lo <= t <= y_hi:
            out.append(f'<line class="grid" x1="{ml}" x2="{ml + pw}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>')
            out.append(f'<text x="{ml - 6}" y="{sy(t) + 4:.1f}" text-anchor="end">{t:g}</text>')
    out.append(f'<line class="axis" x1="{ml}" x2="{ml + pw}" y1="{mt + ph}" y2="{mt + ph}"/>')
    out.append(f'<line class="axis" x1="{ml}" x2="{ml}" y1="{mt}" y2="{mt + ph}"/>')
    out.append(
        f'<text x="{ml + pw / 2}" y="{height - 6}" text-anchor="middle">'
        "Arithmetic intensity (FLOP / HBM byte)</text>"
    )
    out.append(
        f'<text transform="translate(14 {mt + ph / 2}) rotate(-90)" text-anchor="middle">'
        "Achieved TFLOP/s (per rank)</text>"
    )
    out.append(f'<clipPath id="clip-{id(rec)}"><rect x="{ml}" y="{mt}" width="{pw}" height="{ph}"/></clipPath>')
    out.append(f'<g clip-path="url(#clip-{id(rec)})">')
    if bw_tbps > 0:
        # HBM ceiling y = AI * BW (TB/s * FLOP/B = TFLOP/s), capped at the top compute peak.
        top = max(peaks.values()) if peaks else y_hi
        x_ridge = min(top / bw_tbps, x_hi)
        x_start = min(max(x_lo, y_lo / bw_tbps), x_ridge)  # where AI * BW enters the plot
        out.append(
            f'<polyline class="ceil" points="{sx(x_start):.1f},{sy(x_start * bw_tbps):.1f} '
            f'{sx(x_ridge):.1f},{sy(x_ridge * bw_tbps):.1f}"/>'
        )
    for dtype, peak in sorted(peaks.items(), key=lambda kv: kv[1]):
        x0 = max(peak / bw_tbps, x_lo) if bw_tbps > 0 else x_lo
        out.append(
            f'<line class="ceil" x1="{sx(x0):.1f}" x2="{ml + pw}" y1="{sy(peak):.1f}" y2="{sy(peak):.1f}"/>'
        )
        out.append(f'<text x="{ml + pw - 4}" y="{sy(peak) - 4:.1f}" text-anchor="end">{dtype} peak {peak:g} TFLOP/s</text>')
    if bw_tbps > 0:
        x_lab = min(max(x_lo, y_lo / bw_tbps) * 1.5, x_hi)
        out.append(f'<text x="{sx(x_lab) + 6:.1f}" y="{sy(x_lab * bw_tbps) - 6:.1f}">HBM {bw_tbps:g} TB/s</text>')
    for ai, tf, o in pts:
        tip = (
            f"{o.node_id} ({o.op_type})\nAI: {fmt(ai)} FLOP/B\nachieved: {fmt(tf)} TFLOP/s\n"
            f"bound: {o.bound_type}, t_layer {fmt(o.t_layer_ms)} ms"
        )
        out.append(
            f'<circle cx="{sx(ai):.1f}" cy="{sy(tf):.1f}" r="5" fill="var(--b-{o.bound_type})" '
            f'stroke="var(--surface-1)" stroke-width="2" data-tip="{_a(tip)}"><title>{_a(tip)}</title></circle>'
        )
    out.append("</g></svg>")
    return "".join(out)


# --------------------------------------------------------------------------- #
# Sections                                                                    #
# --------------------------------------------------------------------------- #
def _card(rec: SimulationRecord) -> str:
    m = rec.metrics
    title = f"{_a(rec.scenario)} · {_a(rec.role)} ({_a(rec.phase)})"
    if not rec.ok:
        return f'<div class="card"><div class="t">{title}</div><div class="bad">error</div>{_a(rec.error)}</div>'
    oom = '<span class="bad">OOM</span>' if m.get("oom") else '<span class="good">fits</span>'
    slo = {True: '<span class="good">pass</span>', False: '<span class="bad">FAIL</span>'}.get(m.get("slo_pass"), "–")
    lines = [
        ("bottleneck", _a(m.get("dominant_bottleneck"))),
        ("HBM", f"{fmt(m.get('hbm_peak_gb'))} / {fmt(m.get('hbm_capacity_gb'))} GB {oom}"),
        ("tokens/s/GPU", fmt(m.get("tokens_per_s_per_gpu"))),
        ("CNY / M tokens", fmt(m.get("cny_per_m_tokens"))),
        ("SLO", slo),
    ]
    body = "".join(f'<div><span class="k">{k}:</span> {v}</div>' for k, v in lines)
    return (
        f'<div class="card"><div class="t">{title}</div>'
        f'<div class="big">{fmt(m.get("step_ms"))} <span class="k" style="font-size:14px">ms / step</span></div>'
        f"{body}</div>"
    )


def _html_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    head = "".join(f"<th>{_a(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{_a(fmt(c))}</td>" for c in r) + "</tr>" for r in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _ops_table(rec: SimulationRecord) -> str:
    ops = top_ops(rec, TOP_N_OPS)
    rows = [
        [o.node_id, o.op_type, o.bound_type, o.repeat, o.t_total_ms, o.t_compute_ms, o.t_hbm_ms, o.t_comm_ms,
         o.t_launch_ms, op_metrics(o)["arithmetic_intensity"], op_metrics(o)["achieved_tflops"]]
        for o in ops
    ]
    return _html_table(
        ["node_id", "op_type", "bound", "repeat", "t_total_ms", "t_compute_ms", "t_hbm_ms", "t_comm_ms",
         "t_launch_ms", "FLOP/B", "TFLOP/s"],
        rows,
    )


def _sweep_table(records: Sequence[SimulationRecord]) -> str:
    keys = param_keys(records)
    cols = ["#", "scenario", "role", *keys, "status", "step_ms", "bottleneck", "hbm_peak_gb", "oom",
            "tokens_per_s_per_gpu", "cny_per_m_tokens", "slo_pass", "error"]
    rows = []
    for row in result_to_rows(records):
        rows.append(
            [row["point_index"], row["scenario"], row["role"]]
            + [row.get(PARAM_PREFIX + k) for k in keys]
            + [row["status"], row["step_ms"], row["dominant_bottleneck"], row["hbm_peak_gb"], row["oom"],
               row["tokens_per_s_per_gpu"], row["cny_per_m_tokens"], row["slo_pass"], row["error"]]
        )
    return _html_table(cols, rows)


def embedded_data(records: Sequence[SimulationRecord]) -> dict[str, Any]:
    return {
        "format": "roofsim.report.v0.1",
        "summary": result_to_rows(records),
        "ops": op_rows(records),
        "hardware": [r.hardware for r in records],
    }


def _safe_json(data: Any) -> str:
    text = json.dumps(data, allow_nan=False, default=str)
    return text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")


def render_html(
    results: Iterable[SimulationRecord | StepSimulationResult], title: str = "RoofSim report"
) -> str:
    records = as_records(results)
    ok = ok_records(records)
    parts = [
        "<!DOCTYPE html>",
        '<html lang="en"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width,initial-scale=1">',
        f"<title>{_a(title)}</title><style>{_css()}</style></head>",
        '<body><div class="viz-root">',
        f"<h1>{_a(title)}</h1>",
        f'<p class="sub">{len(records)} result(s), {len(records) - len(ok)} error(s). '
        "Roofline mode: " + _a(", ".join(sorted({r.mode for r in records})) or "-") + "</p>",
        "<h2>Summary</h2>",
        '<div class="cards">' + "".join(_card(r) for r in records) + "</div>",
    ]
    if is_sweep(records):
        parts += ["<h2>Sweep</h2>", _sweep_table(records)]
    if ok:
        parts.append("<h2>Breakdown</h2>")
        parts.append(_legend())
    for i, rec in enumerate(ok):
        res = rec.result
        assert res is not None
        label = f"{rec.scenario} · {rec.role} ({rec.phase})"
        if rec.point_index is not None:
            label = f"#{rec.point_index} " + label + " " + ", ".join(f"{k}={v}" for k, v in rec.params.items())
        inner = [
            "<h3>Σ op time by dominant bound</h3>",
            time_by_bound_svg(res),
            f"<h3>Per-op bound breakdown (top {min(TOP_N_OPS, len(res.op_results))} by t_total_ms)</h3>",
            op_breakdown_svg(top_ops(rec, TOP_N_OPS)),
            "<h3>Roofline</h3>",
            roofline_svg(rec),
            "<h3>Top ops (table view)</h3>",
            _ops_table(rec),
        ]
        open_attr = " open" if i < MAX_OP_CHARTS else ""
        parts.append(f"<details{open_attr}><summary>{_a(label)}</summary>{''.join(inner)}</details>")
    parts += [
        '<div id="tip"></div>',
        f'<script type="application/json" id="roofsim-data">{_safe_json(embedded_data(records))}</script>',
        f"<script>{_JS}</script>",
        "</div></body></html>",
    ]
    return "\n".join(parts) + "\n"


def export_html(results: Iterable[SimulationRecord | StepSimulationResult], path: str | Path) -> Path:
    p = Path(path)
    p.write_text(render_html(results), encoding="utf-8")
    return p


__all__ = ["BOUND_COLORS", "embedded_data", "export_html", "render_html"]
