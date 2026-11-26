#!/usr/bin/env python3
"""Regenerate ``configs/graphs/*.simgraph.json`` from the structural mini fixtures.

Usage: ``python3 scripts/gen_sample_graphs.py [--check]`` (``--check`` exits 1 on drift).
``mini_vlm`` is intentionally excluded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "tests"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fixtures.models import get_fixture  # noqa: E402

SAMPLE_FIXTURES = ("mini_dense_gqa", "mini_sparse_moe", "mini_mla_sparse")
OUT_DIR = ROOT / "configs" / "graphs"


def expected() -> dict[Path, str]:
    return {
        OUT_DIR / f"{name}.simgraph.json": get_fixture(name).build_simgraph().to_json() + "\n"
        for name in SAMPLE_FIXTURES
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="Fail if committed graphs drift")
    args = ap.parse_args(argv)
    drift = []
    for path, text in expected().items():
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != text:
                drift.append(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            print(f"wrote {path.relative_to(ROOT)}")
    for p in drift:
        print(f"drift: {p.relative_to(ROOT)}", file=sys.stderr)
    return 1 if drift else 0


if __name__ == "__main__":
    sys.exit(main())
