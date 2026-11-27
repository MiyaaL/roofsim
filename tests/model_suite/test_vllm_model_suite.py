"""vLLM production model compatibility suite (Milestone M4-01 Phase B, Issues #34, #58).

Same assertions as the SGLang suite (:class:`ModelSuiteMixin`) over
``configs/model_suite/vllm.json``, driven by ``vllm_harness``, plus the
cross-framework comparison against the committed SGLang reference summary.
Import-gated: skips unless both ``torch`` and ``vllm`` are importable.  It
runs in the isolated ``roofsim-vllm`` environment (vLLM 0.34.0); it skips in
``roofsim-dev`` and on CI (see ``docs/MODEL_SUITE.md``).
"""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from test_sglang_model_suite import ModelSuiteMixin  # noqa: E402

HAS_VLLM = all(importlib.util.find_spec(m) is not None for m in ("torch", "vllm"))


@unittest.skipUnless(HAS_VLLM, "torch + vllm not installed (vLLM model suite runs only where both are importable)")
class VLLMModelSuiteTest(ModelSuiteMixin, unittest.TestCase):
    FRAMEWORK = "vllm"


if __name__ == "__main__":
    unittest.main()
