"""The recorded web API fixtures (``web/src/api/__fixtures__``) must match the live API.

The Studio's Vitest suite types and replays these recorded responses; this test
re-records them through ``create_app()`` and fails on drift, so an API change
cannot silently desynchronise the GUI. Regenerate with
``PYTHONPATH=src python3 web/scripts/record_fixtures.py``.
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from api_support import HAS_SERVER, ROOT, SKIP_REASON  # noqa: E402

SCRIPT = ROOT / "web" / "scripts" / "record_fixtures.py"


def _load_recorder():
    spec = importlib.util.spec_from_file_location("roofsim_web_record_fixtures", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless(HAS_SERVER, SKIP_REASON)
@unittest.skipUnless(SCRIPT.is_file(), "web/scripts/record_fixtures.py missing")
class WebApiFixturesTest(unittest.TestCase):
    def test_fixtures_up_to_date(self) -> None:
        rec = _load_recorder()
        self.assertEqual(rec.main(["--check"]), 0, "regenerate: PYTHONPATH=src python3 web/scripts/record_fixtures.py")

    def test_fixture_statuses(self) -> None:
        rec = _load_recorder()
        got = {k: v["status"] for k, v in rec.record().items()}
        self.assertEqual(got.pop("error_404"), 404)
        self.assertEqual(got.pop("error_422"), 422)
        for k in ("routes_error", "fuse_error", "error_400_unbound", "apply_deployment_required"):
            self.assertEqual(got.pop(k), 400, k)
        self.assertTrue(all(s == 200 for s in got.values()), got)


if __name__ == "__main__":
    unittest.main()
