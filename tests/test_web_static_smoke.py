"""Integration smoke for the M3-02 Studio bundle served by the M3-01 API.

Skipped unless ``web/dist/index.html`` exists (``cd web && npm ci && npm run build``)
and fastapi/httpx are installed. Checks that ``create_app(static_dir=web/dist)``
serves ``index.html`` at ``/``, every JS/CSS asset it references resolves, the API
still answers under ``/api/v1``, unknown SPA paths fall back to ``index.html`` and
the bundle references no external URLs (offline rule).
"""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from api_support import API, HAS_SERVER, ROOT, SKIP_REASON, client  # noqa: E402

DIST = ROOT / "web" / "dist"
HAS_DIST = (DIST / "index.html").is_file()
DIST_SKIP = "web/dist not built (cd web && npm ci && npm run build)"
ASSET_RE = re.compile(r'(?:src|href)="(/[^"]+\.(?:js|css))"')
URL_RE = re.compile(rb"https?://[^\s\"'`)<>]+")
# XML namespaces are identifiers, not fetched resources.
ALLOWED_URL_PREFIXES = (b"http://www.w3.org/", b"http://localhost", b"http://127.0.0.1")


@unittest.skipUnless(HAS_SERVER, SKIP_REASON)
@unittest.skipUnless(HAS_DIST, DIST_SKIP)
class WebStaticSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.c = client(static_dir=DIST)
        cls.index = (DIST / "index.html").read_text(encoding="utf-8")

    def test_index_served_at_root(self) -> None:
        res = self.c.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn("text/html", res.headers["content-type"])
        self.assertEqual(res.text, self.index)
        self.assertIn('<div id="root">', res.text)

    def test_referenced_assets_resolve(self) -> None:
        assets = ASSET_RE.findall(self.index)
        self.assertTrue(any(a.endswith(".js") for a in assets), assets)
        self.assertTrue(any(a.endswith(".css") for a in assets), assets)
        for a in assets:
            res = self.c.get(a)
            self.assertEqual(res.status_code, 200, a)
            self.assertEqual(res.content, (DIST / a.lstrip("/")).read_bytes(), a)
            ctype = res.headers["content-type"]
            self.assertIn("javascript" if a.endswith(".js") else "css", ctype, a)

    def test_api_still_served(self) -> None:
        res = self.c.get(f"{API}/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "ok")
        self.assertEqual(self.c.get(f"{API}/nope").json()["error"]["type"], "not_found")

    def test_spa_fallback(self) -> None:
        for path in ("/studio/graph", "/some/deep/link?x=1"):
            res = self.c.get(path)
            self.assertEqual(res.status_code, 200, path)
            self.assertEqual(res.text, self.index, path)

    def test_bundle_is_offline(self) -> None:
        offenders = []
        for f in DIST.rglob("*"):
            if f.is_file() and f.suffix in {".js", ".css", ".html"}:
                for m in URL_RE.findall(f.read_bytes()):
                    if not m.startswith(ALLOWED_URL_PREFIXES):
                        offenders.append(f"{f.relative_to(DIST)}: {m.decode(errors='replace')}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
