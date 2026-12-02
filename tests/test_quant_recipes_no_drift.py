"""No numeric drift from the quant recipe registry (Issue #64).

``tests/fixtures/simulation_matrix_sha256.json`` holds, per cell, the SHA-256
of every simulated number (step totals, HBM breakdown, per-op costs incl.
fused members) captured on ``main`` (e1d162b) while recipe bytes were still a
hand-typed Python table.  Cells: the full invariant matrix (model x chip x
strategy x phase x preset x mode) plus every model x chip x phase with all
weights carrying each block-scaled / sub-16-bit recipe.  Floats are hashed via
``float.hex``, i.e. bit-exact.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fixtures import invariant_matrix as im  # noqa: E402

GOLDEN = ROOT / "tests" / "fixtures" / "simulation_matrix_sha256.json"
STEP_FIELDS = ("total_step_ms", "compute_bound_ms", "hbm_bound_ms", "comm_bound_ms",
               "launch_bound_ms", "dominant_bottleneck", "hbm_peak_gb", "hbm_capacity_gb", "oom")
OP_FIELDS = ("node_id", "repeat", "flops", "hbm_weight_bytes", "hbm_act_kv_bytes", "comm_bytes",
             "t_compute_ms", "t_hbm_ms", "t_comm_ms", "t_launch_ms", "t_layer_ms", "t_total_ms",
             "bound_type", "effective_compute_dtype", "requires_dequant")
RECIPES = ("mxfp4", "fp4_e2m1_g16", "fp8_e4m3", "int8")


def _v(x):
    return float.hex(x) if isinstance(x, float) else x


def _op(o):
    return [_v(getattr(o, f)) for f in OP_FIELDS] + [[_op(m) for m in o.members]]


def digest(result) -> str:
    payload = [
        [_v(getattr(result, f)) for f in STEP_FIELDS],
        sorted(result.hbm_breakdown_gb.items()),
        [_op(o) for o in result.op_results],
    ]
    return hashlib.sha256(json.dumps(payload, default=_v).encode()).hexdigest()


def with_recipe(graph, recipe: str):
    graph = copy.deepcopy(graph)
    for node in graph.nodes:
        for tensor in node.weights:
            tensor.quant_recipe = recipe
    return graph


class SimulationMatrixNoDriftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.golden = json.loads(GOLDEN.read_text(encoding="utf-8"))

    def test_invariant_matrix_bit_identical_to_main(self) -> None:
        seen = set()
        for cell in im.full_cross_product():
            model, chip, strategy, phase, preset, mode = cell
            key = "|".join(cell)
            result = im.simulate_cell(model, chip, strategy, phase, preset=preset, mode=mode)
            self.assertEqual(digest(result), self.golden[key], key)
            seen.add(key)
        self.assertEqual(seen, {k for k in self.golden if not k.startswith("recipe=")})
        self.assertGreaterEqual(len({k.split("|")[0] for k in seen}), 4)

    def test_recipe_weights_bit_identical_to_main(self) -> None:
        seen = set()
        for recipe in RECIPES:
            for model in im.MODELS:
                g = with_recipe(im.graph(model), recipe)
                for chip in im.CHIPS:
                    for phase in im.PHASES:
                        key = f"recipe={recipe}|{model}|{chip}|{phase}"
                        result = im.simulate_cell(model, chip, "colocated_tp1", phase, g=g)
                        self.assertEqual(digest(result), self.golden[key], key)
                        seen.add(key)
        self.assertEqual(seen, {k for k in self.golden if k.startswith("recipe=")})

    def test_recipe_bytes_reach_the_simulation(self) -> None:
        """Sanity: the recipe cells are not vacuous - recipes change weight traffic."""
        model, chip = im.MODELS[0], im.CHIPS[0]
        keys = [f"recipe={r}|{model}|{chip}|decode" for r in RECIPES]
        self.assertEqual(len({self.golden[k] for k in keys}), len(RECIPES) - 1)  # fp8_e4m3 == int8


if __name__ == "__main__":
    unittest.main()
