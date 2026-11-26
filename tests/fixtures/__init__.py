"""Test fixtures package (owned by Agent B / QA)."""

import sys
from pathlib import Path

# ``unittest discover -s tests`` imports this package before any test module has
# bootstrapped ``src`` onto ``sys.path``; make the fixtures importable standalone.
_SRC = str(Path(__file__).resolve().parents[2] / "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
