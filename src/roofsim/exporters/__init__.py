"""Exporters: Terminal, JSON, CSV, Perfetto Trace JSON, Excel (.xlsx), HTML (Milestone M1-05).

Every exporter is a pure function ``export_<fmt>(results, path) -> Path`` over a
sequence of :class:`~roofsim.engine.sweep.SimulationRecord` (or bare
:class:`~roofsim.engine.dag_scheduler.StepSimulationResult`).  All of them are
pure standard library (no openpyxl / pandas / jinja2 / CDN assets).
"""

from roofsim.exporters._rows import op_rows, result_to_rows
from roofsim.exporters.csv_export import export_csv
from roofsim.exporters.html_report import export_html
from roofsim.exporters.json_export import export_json, load_json
from roofsim.exporters.perfetto import export_perfetto
from roofsim.exporters.table import export_table
from roofsim.exporters.xlsx import export_xlsx

#: ``format name -> (exporter, default file name)``
EXPORTERS = {
    "table": (export_table, "summary.txt"),
    "json": (export_json, "results.json"),
    "csv": (export_csv, "ops.csv"),
    "perfetto": (export_perfetto, "trace.perfetto.json"),
    "xlsx": (export_xlsx, "report.xlsx"),
    "html": (export_html, "report.html"),
}

__all__ = [
    "EXPORTERS",
    "export_csv",
    "export_html",
    "export_json",
    "export_perfetto",
    "export_table",
    "export_xlsx",
    "load_json",
    "op_rows",
    "result_to_rows",
]
