"""Unit tests for ``roofsim.exporters`` (table / json / csv / perfetto / xlsx / html) (M1-05)."""

from __future__ import annotations

import csv
import dataclasses
import json
import math
import re
import sys
import tempfile
import unittest
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cli_support import DEPLOYMENT, HARDWARE, WORKLOAD, graph_path, load_json  # noqa: E402
from roofsim.engine.sweep import build_sweep_params, run_sweep, select_scenarios, simulate_scenario  # noqa: E402
from roofsim.exporters import (  # noqa: E402
    EXPORTERS,
    export_csv,
    export_html,
    export_json,
    export_perfetto,
    export_table,
    export_xlsx,
    op_rows,
    result_to_rows,
)
from roofsim.exporters import (
    load_json as load_results,
)
from roofsim.exporters._rows import OP_COLUMNS, summary_columns  # noqa: E402
from roofsim.exporters.csv_export import SUMMARY_FILENAME  # noqa: E402
from roofsim.exporters.html_report import render_html  # noqa: E402
from roofsim.exporters.perfetto import build_trace  # noqa: E402
from roofsim.exporters.table import fmt, render  # noqa: E402
from roofsim.exporters.xlsx import col_letter, workbook_sheets  # noqa: E402
from roofsim.hardware.topology import ClusterTopology  # noqa: E402
from roofsim.ir.simgraph import SimGraph  # noqa: E402

try:
    import openpyxl  # type: ignore[import-not-found]
except ImportError:  # optional
    openpyxl = None

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


def _inputs(name="mini_sparse_moe"):
    return (
        SimGraph.load(graph_path(name)),
        ClusterTopology.load(HARDWARE),
        load_json(DEPLOYMENT),
        load_json(WORKLOAD),
    )


def _simulate(name="mini_sparse_moe"):
    g, t, d, w = _inputs(name)
    return [simulate_scenario(g, t, d, sc, pricing=w["pricing"]) for sc in w["scenarios"]]


def _sweep():
    g, t, d, w = _inputs()
    params = build_sweep_params(["batch_size_per_gpu=8,32", "roles.decode.tp=1,2"], g, d)
    return run_sweep(g, t, d, select_scenarios(w, "decode_32k_bs16"), params, pricing=w["pricing"])


class _Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = _simulate("mini_sparse_moe") + _simulate("mini_mla_sparse")
        cls.sweep = _sweep()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class TestRows(_Base):
    def test_summary_rows(self):
        rows = result_to_rows(self.records)
        self.assertEqual(len(rows), len(self.records))
        self.assertEqual(list(rows[0]), summary_columns(self.records))
        self.assertEqual(rows[0]["step_ms"], self.records[0].result.total_step_ms)
        self.assertEqual(rows[1]["n_ops"], len(self.records[1].result.op_results))

    def test_op_rows_and_bare_results(self):
        rows = op_rows(self.records)
        self.assertEqual(len(rows), sum(len(r.result.op_results) for r in self.records))
        self.assertEqual(list(rows[0]), list(OP_COLUMNS))
        bare = [r.result for r in self.records]
        self.assertEqual(len(op_rows(bare)), len(rows))
        self.assertEqual(result_to_rows(bare)[0]["step_ms"], rows and self.records[0].result.total_step_ms)
        with self.assertRaises(TypeError):
            result_to_rows([object()])

    def test_sweep_rows_include_params_and_errors(self):
        rows = result_to_rows(self.sweep)
        self.assertEqual([r["param:roles.decode.tp"] for r in rows], [1, 2, 1, 2])
        self.assertEqual([r["status"] for r in rows], ["ok", "error", "ok", "error"])
        self.assertIsNone(rows[1]["step_ms"])
        self.assertTrue(rows[1]["error"])


class TestTable(_Base):
    def test_render(self):
        text = render(self.records, top_n=3)
        self.assertIn("prefill_32k_cold", text)
        self.assertEqual(text.count("Top 3 ops"), len(self.records))
        lines = text.splitlines()
        self.assertTrue(set(lines[1]) <= {"-", " "})
        p = export_table(self.sweep, self.dir / "t.txt")
        self.assertIn("error", p.read_text())

    def test_fmt(self):
        self.assertEqual(fmt(None), "-")
        self.assertEqual(fmt(True), "yes")
        self.assertEqual(fmt(1.5), "1.5000")
        self.assertEqual(fmt(0.0), "0")
        self.assertIn("e", fmt(1e9))


class TestJson(_Base):
    def test_round_trip_lossless(self):
        for recs in (self.records, self.sweep):
            p = export_json(recs, self.dir / "r.json")
            back = load_results(p)
            self.assertEqual([dataclasses.asdict(r) for r in back], [dataclasses.asdict(r) for r in recs])
            self.assertEqual(back[0].result.op_results[0], recs[0].result.op_results[0])

    def test_bad_format(self):
        p = self.dir / "x.json"
        p.write_text('{"format": "other"}')
        with self.assertRaises(ValueError):
            load_results(p)


class TestCsv(_Base):
    def test_row_counts(self):
        p = export_csv(self.records, self.dir / "ops.csv")
        with p.open() as fh:
            ops = list(csv.DictReader(fh))
        self.assertEqual(len(ops), sum(len(r.result.op_results) for r in self.records))
        with (self.dir / SUMMARY_FILENAME).open() as fh:
            summary = list(csv.DictReader(fh))
        self.assertEqual(len(summary), len(self.records))
        self.assertEqual(float(summary[0]["step_ms"]), self.records[0].result.total_step_ms)
        self.assertEqual(float(ops[0]["t_total_ms"]), self.records[0].result.op_results[0].t_total_ms)

    def test_sweep_summary(self):
        export_csv(self.sweep, self.dir / "ops.csv")
        with (self.dir / SUMMARY_FILENAME).open() as fh:
            summary = list(csv.DictReader(fh))
        self.assertEqual(len(summary), 4)
        self.assertIn("param:batch_size_per_gpu", summary[0])
        self.assertEqual(summary[1]["step_ms"], "")


class TestPerfetto(_Base):
    def _check(self, recs):
        p = export_perfetto(recs, self.dir / "trace.json")
        doc = json.loads(p.read_text())  # valid JSON (no NaN)
        self.assertEqual(doc["displayTimeUnit"], "ms")
        events = doc["traceEvents"]
        xs = [e for e in events if e["ph"] == "X"]
        ms = [e for e in events if e["ph"] == "M"]
        ok = [r for r in recs if r.ok]
        self.assertEqual({e["pid"] for e in xs}, set(range(1, len(ok) + 1)))
        names = {(e["pid"], e["tid"]) for e in ms if e["name"] == "thread_name"}
        self.assertEqual({(e["pid"], e["tid"]) for e in xs}, names)
        self.assertEqual(sum(e["name"] == "process_name" for e in ms), len(ok))
        lanes: dict = {}
        for e in xs:
            self.assertIsInstance(e["ts"], (int, float))
            self.assertIsInstance(e["dur"], (int, float))
            self.assertIsInstance(e["tid"], int)
            self.assertGreaterEqual(e["dur"], 0)
            lanes.setdefault((e["pid"], e["tid"]), []).append(e)
        for lane in lanes.values():
            lane.sort(key=lambda e: e["ts"])
            for a, b in zip(lane, lane[1:], strict=False):
                self.assertGreaterEqual(b["ts"], a["ts"] + a["dur"])  # no per-tid overlap
        for pid, rec in enumerate(ok, start=1):
            res = rec.result
            per_pid = [e for e in xs if e["pid"] == pid]
            self.assertEqual(len(per_pid), len(res.trace_events))
            total_us = sum(e["dur"] for e in per_pid)
            # Σ dur over physical layers == Σ op t_total (µs).
            self.assertTrue(math.isclose(total_us, sum(o.t_total_ms for o in res.op_results) * 1e3, rel_tol=1e-9))
            # The critical path is bounded by the step makespan.
            end = max(e["ts"] + e["dur"] for e in per_pid)
            self.assertTrue(math.isclose(end, res.total_step_ms * 1e3, rel_tol=1e-9))
            self.assertEqual({e["args"]["role"] for e in per_pid}, {rec.role})

    def test_trace_simulate(self):
        self._check(self.records)

    def test_trace_sweep_skips_errors(self):
        self._check(self.sweep)

    def test_trace_dense_folded(self):
        self._check(_simulate("mini_dense_gqa"))

    def test_input_not_mutated(self):
        before = json.dumps(self.records[0].result.trace_events)
        build_trace(self.records)
        self.assertEqual(json.dumps(self.records[0].result.trace_events), before)


class TestXlsx(_Base):
    REQUIRED = ("[Content_Types].xml", "_rels/.rels", "xl/workbook.xml", "xl/_rels/workbook.xml.rels",
                "xl/styles.xml", "xl/worksheets/sheet1.xml", "xl/worksheets/sheet2.xml")

    def _open(self, recs):
        p = export_xlsx(recs, self.dir / "r.xlsx")
        with zipfile.ZipFile(p) as zf:
            self.assertIsNone(zf.testzip())
            names = set(zf.namelist())
            for part in self.REQUIRED:
                self.assertIn(part, names)
            xml = {n: ET.fromstring(zf.read(n)) for n in names if n.endswith((".xml", ".rels"))}
        return p, xml

    def _sheet_values(self, root):
        rows = []
        for row in root.find("m:sheetData", NS):
            vals = []
            for c in row:
                t = c.get("t")
                if t == "inlineStr":
                    vals.append((c.get("r"), c.find("m:is/m:t", NS).text))
                elif t == "b":
                    vals.append((c.get("r"), c.find("m:v", NS).text == "1"))
                else:
                    vals.append((c.get("r"), float(c.find("m:v", NS).text)))
            rows.append(vals)
        return rows

    def test_structure_and_numeric_cells(self):
        _, xml = self._open(self.records)
        wb = xml["xl/workbook.xml"]
        self.assertEqual([s.get("name") for s in wb.find("m:sheets", NS)], ["Summary", "Ops"])
        rows = self._sheet_values(xml["xl/worksheets/sheet1.xml"])
        header = [v for _, v in rows[0]]
        self.assertEqual(header, summary_columns(self.records))
        row = dict(zip([r for r, _ in rows[0]], rows[1], strict=False))
        step_col = col_letter(header.index("step_ms"))
        cell = {ref: v for ref, v in rows[1]}[f"{step_col}2"]
        self.assertIsInstance(cell, float)
        self.assertEqual(cell, self.records[0].result.total_step_ms)
        self.assertTrue(row)
        ops = self._sheet_values(xml["xl/worksheets/sheet2.xml"])
        self.assertEqual(len(ops) - 1, sum(len(r.result.op_results) for r in self.records))

    def test_sweep_sheet(self):
        _, xml = self._open(self.sweep)
        names = [s.get("name") for s in xml["xl/workbook.xml"].find("m:sheets", NS)]
        self.assertEqual(names, ["Summary", "Ops", "Sweep"])
        rows = self._sheet_values(xml["xl/worksheets/sheet3.xml"])
        self.assertEqual(len(rows), 5)

    def test_col_letter_and_escaping(self):
        self.assertEqual([col_letter(i) for i in (0, 25, 26, 701, 702)], ["A", "Z", "AA", "ZZ", "AAA"])
        from roofsim.exporters.xlsx import write_workbook

        p = write_workbook([("S", ["a", "b"], [["<&>\x01\"", float("nan")], [True, 3]])], self.dir / "e.xlsx")
        with zipfile.ZipFile(p) as zf:
            root = ET.fromstring(zf.read("xl/worksheets/sheet1.xml"))
        self.assertEqual(root.find("m:sheetData/m:row[2]/m:c/m:is/m:t", NS).text, '<&>"')

    @unittest.skipIf(openpyxl is None, "openpyxl not installed (optional)")
    def test_openpyxl_values(self):  # pragma: no cover - optional dependency
        p, _ = self._open(self.sweep)
        wb = openpyxl.load_workbook(p)
        self.assertEqual(wb.sheetnames, ["Summary", "Ops", "Sweep"])
        for sheet_name, cols, rows in workbook_sheets(self.sweep):
            ws = wb[sheet_name]
            self.assertEqual([c.value for c in ws[1]], cols)
            for r, row in enumerate(rows, start=2):
                for c, v in enumerate(row, start=1):
                    self.assertEqual(ws.cell(r, c).value, v)


class _Collect(HTMLParser):
    def __init__(self):
        super().__init__()
        self.stack: list[str] = []
        self.data_json = None
        self._in_data = False
        self.tags: dict[str, int] = {}
        self.attrs: list[tuple[str, str | None]] = []

    VOID = {"meta", "br", "img", "input", "link", "hr"}

    def handle_starttag(self, tag, attrs):
        self.tags[tag] = self.tags.get(tag, 0) + 1
        self.attrs.extend(attrs)
        if tag == "script" and dict(attrs).get("id") == "roofsim-data":
            self._in_data = True
            self.data_json = ""
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags[tag] = self.tags.get(tag, 0) + 1
        self.attrs.extend(attrs)

    def handle_endtag(self, tag):
        if self.stack and self.stack[-1] == tag:
            self.stack.pop()
        else:
            raise AssertionError(f"mismatched </{tag}>, open: {self.stack[-3:]}")
        if tag == "script":
            self._in_data = False

    def handle_data(self, data):
        if self._in_data:
            self.data_json += data


class TestHtml(_Base):
    def _parse(self, recs):
        p = export_html(recs, self.dir / "r.html")
        text = p.read_text()
        parser = _Collect()
        parser.feed(text)
        parser.close()
        self.assertEqual(parser.stack, [])
        return text, parser

    def test_well_formed_offline_and_embedded_json(self):
        for recs in (self.records, self.sweep):
            text, parser = self._parse(recs)
            self.assertIsNone(re.search(r"https?://", text))
            for k, v in parser.attrs:
                if k in ("src", "href"):
                    self.fail(f"external resource reference {k}={v}")
            data = json.loads(parser.data_json)
            self.assertEqual(len(data["summary"]), len(recs))
            self.assertEqual(len(data["ops"]), sum(len(r.result.op_results) for r in recs if r.ok))
            self.assertGreater(parser.tags.get("svg", 0), 0)
            self.assertGreater(parser.tags.get("circle", 0), 0)  # roofline points

    def test_sections(self):
        text, _ = self._parse(self.sweep)
        for needle in ("Summary", "Sweep", "Roofline", "Per-op bound breakdown", "HBM 8 TB/s", "peak"):
            self.assertIn(needle, text)
        text = render_html(self.records)
        self.assertNotIn("<h2>Sweep</h2>", text)

    def test_script_injection_escaped(self):
        recs = _simulate()
        recs[0].scenario = "</script><script>alert(1)</script>"
        text = render_html(recs)
        self.assertEqual(text.count("<script>alert"), 0)
        parser = _Collect()
        parser.feed(text)
        self.assertEqual(json.loads(parser.data_json)["summary"][0]["scenario"], recs[0].scenario)


class TestRegistry(unittest.TestCase):
    def test_exporters_registry(self):
        self.assertEqual(set(EXPORTERS), {"table", "json", "csv", "perfetto", "xlsx", "html"})


if __name__ == "__main__":
    unittest.main()
