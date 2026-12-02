"""Quant / storage recipe registry: bytes derived from data, no hard-coded table (#64)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from passes_support import ROOT  # noqa: E402
from roofsim.api import service  # noqa: E402
from roofsim.cost.roofline import RooflineCostModel  # noqa: E402
from roofsim.hardware.topology import ClusterTopology  # noqa: E402
from roofsim.ir import recipes  # noqa: E402
from roofsim.ir.recipes import (  # noqa: E402
    QuantRecipe,
    bundled_quant_recipes_dir,
    get_quant_recipe,
    list_quant_recipes,
    load_quant_recipe_file,
    load_quant_recipes,
    quant_recipe_bytes,
    register_quant_recipe,
    unregister_quant_recipe,
)
from roofsim.ir.simgraph import (  # noqa: E402
    DTYPE_DEFAULT_BYTES,
    OpType,
    SimGraph,
    SimNode,
    TensorMeta,
)

BUNDLED_DIR = ROOT / "configs" / "quant_recipes"
B300_CLUSTER = ROOT / "configs" / "hardware" / "cluster_b300_single_node.json"

#: The pre-#64 hand-typed ``DTYPE_DEFAULT_BYTES`` table: the registry must
#: reproduce it exactly (same keys, same values).
LEGACY_TABLE: dict[str, float] = {
    "fp4": 0.5,
    "mxfp4": 0.53125,
    "fp4_e2m1_g16": 0.5625,
    "fp8": 1.0,
    "fp8_e4m3": 1.0,
    "int8": 1.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "fp32": 4.0,
    "int32": 4.0,
    "int64": 8.0,
}

#: A recipe no core code knows: 3-bit ints, one fp16 scale + one 4-bit
#: zero-point per 64 elements -> 3/8 + (16 + 4) / (8 * 64) = 0.4140625 B.
SYNTHETIC_NAME = "synthetic_int3_g64_zp4"
SYNTHETIC_RECIPE = {
    "name": SYNTHETIC_NAME,
    "description": "test-only recipe",
    "element": {"dtype": "int3", "bits": 3},
    "block_size": 64,
    "scale": {"dtype": "fp16", "bits": 16},
    "zero_point": {"dtype": "uint4", "bits": 4},
    "compute_dtype": "bf16",
}
SYNTHETIC_BYTES = 3 / 8 + 20 / (8 * 64)


class _TempRecipes(unittest.TestCase):
    """Unregisters every recipe a test registers, so the registry stays pristine."""

    def setUp(self) -> None:
        self._before = set(list_quant_recipes())
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        for name in set(list_quant_recipes()) - self._before:
            unregister_quant_recipe(name)
        self._tmp.cleanup()
        self.assertEqual(set(list_quant_recipes()), self._before)

    def write(self, name: str, data: object) -> Path:
        path = self.tmp / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path


class TestBundledRecipes(unittest.TestCase):
    def test_registry_reproduces_legacy_table_exactly(self) -> None:
        self.assertEqual(list_quant_recipes(), sorted(LEGACY_TABLE))
        self.assertEqual(dict(DTYPE_DEFAULT_BYTES), LEGACY_TABLE)
        for name, value in LEGACY_TABLE.items():
            with self.subTest(name=name):
                self.assertIn(name, DTYPE_DEFAULT_BYTES)
                self.assertEqual(DTYPE_DEFAULT_BYTES[name], value)
                self.assertEqual(DTYPE_DEFAULT_BYTES.get(name), value)
                self.assertEqual(quant_recipe_bytes(name), value)

    def test_bytes_are_derived_from_declared_bits(self) -> None:
        for path in sorted(BUNDLED_DIR.glob("*.json")):
            raw = json.loads(path.read_text(encoding="utf-8"))
            for item in raw["recipes"]:
                with self.subTest(file=path.name, recipe=item["name"]):
                    self.assertNotIn("bytes_per_elem", item, "bytes must be derived, not declared")
                    side = item.get("scale", {}).get("bits", 0) + item.get("zero_point", {}).get(
                        "bits", 0
                    )
                    expected = Fraction(item["element"]["bits"], 8)
                    if side:
                        expected += Fraction(side, 8 * item["block_size"])
                    recipe = get_quant_recipe(item["name"])
                    self.assertEqual(recipe.bytes_per_elem_exact, expected)
                    self.assertEqual(recipe.bytes_per_elem, float(expected))

    def test_block_scaled_derivations(self) -> None:
        mx = get_quant_recipe("mxfp4")
        self.assertEqual((mx.element_bits, mx.block_size, mx.scale_bits), (4, 32, 8))
        self.assertEqual(mx.bytes_per_elem_exact, Fraction(4, 8) + Fraction(8, 8 * 32))
        self.assertEqual(mx.bytes_per_elem, 0.53125)
        self.assertTrue(mx.is_block_scaled)
        g16 = get_quant_recipe("fp4_e2m1_g16")
        self.assertEqual((g16.element_bits, g16.block_size, g16.scale_bits), (4, 16, 8))
        self.assertEqual(g16.bytes_per_elem, 0.5625)
        self.assertFalse(get_quant_recipe("bf16").is_block_scaled)

    def test_compute_dtype_family(self) -> None:
        expected = {
            "fp4": "fp4", "mxfp4": "fp4", "fp4_e2m1_g16": "fp4", "fp8": "fp8",
            "fp8_e4m3": "fp8", "int8": "int8", "bf16": "bf16", "fp16": "fp16",
            "fp32": "fp32", "int32": None, "int64": None,
        }
        self.assertEqual({n: get_quant_recipe(n).compute_dtype for n in expected}, expected)

    def test_compute_dtype_resolves_on_bundled_chips(self) -> None:
        """Every recipe's compute family the chips list resolves via topology (native/dequant)."""
        topo = ClusterTopology.load(B300_CLUSTER)
        for chip, profile in topo.chip_profiles.items():
            for name in list_quant_recipes():
                family = get_quant_recipe(name).compute_dtype
                if family is None or family not in profile["compute_pflops"]:
                    continue
                with self.subTest(chip=chip, recipe=name):
                    res = topo.resolve_precision(chip, family)
                    self.assertGreater(res.compute_pflops, 0.0)
        res = topo.resolve_precision("H200", get_quant_recipe("mxfp4").compute_dtype)
        self.assertTrue(res.requires_dequant)
        self.assertEqual(res.effective_compute_dtype, "fp8")

    def test_round_trip_to_dict(self) -> None:
        for name in list_quant_recipes():
            with self.subTest(name=name):
                recipe = get_quant_recipe(name)
                data = recipe.to_dict()
                self.assertEqual(data["bytes_per_elem"], recipe.bytes_per_elem)
                data.pop("bytes_per_elem")
                self.assertEqual(QuantRecipe.from_dict(data), recipe)

    def test_mapping_is_read_only(self) -> None:
        with self.assertRaises(TypeError):
            DTYPE_DEFAULT_BYTES["x"] = 1.0  # type: ignore[index]
        with self.assertRaises(KeyError):
            DTYPE_DEFAULT_BYTES["no_such_dtype"]
        self.assertIsNone(DTYPE_DEFAULT_BYTES.get("no_such_dtype"))
        self.assertNotIn(3, DTYPE_DEFAULT_BYTES)


class TestTensorMeta(unittest.TestCase):
    def test_precedence(self) -> None:
        self.assertEqual(TensorMeta("t", [8], "bf16", "mxfp4", 3.0).effective_bytes_per_elem(), 3.0)
        self.assertEqual(TensorMeta("t", [8], "bf16", "mxfp4").effective_bytes_per_elem(), 0.53125)
        self.assertEqual(TensorMeta("t", [8], "fp8_e4m3").effective_bytes_per_elem(), 1.0)
        self.assertEqual(TensorMeta("t", [8], "not_a_dtype").effective_bytes_per_elem(), 2.0)

    def test_unknown_quant_recipe_raises_listing_known(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            TensorMeta("t", [8], "bf16", quant_recipe="no_such_recipe").nbytes()
        msg = str(ctx.exception)
        self.assertIn("no_such_recipe", msg)
        for name in ("mxfp4", "bf16", "int64"):
            self.assertIn(name, msg)

    def test_get_unknown_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, r"known recipes: .*fp4_e2m1_g16"):
            get_quant_recipe("nope")
        with self.assertRaises(ValueError):
            quant_recipe_bytes("nope")

    def test_graph_validate_reports_unknown_recipe(self) -> None:
        node = SimNode(
            "g", OpType.GEMM,
            inputs=[TensorMeta("x", [4, 8], "bf16")],
            weights=[TensorMeta("w", [8, 8], "fp4", quant_recipe="no_such_recipe")],
            outputs=[TensorMeta("y", [4, 8], "bf16")],
        )
        graph = SimGraph(graph_id="g", model_name="m", layer_groups=[], nodes=[node], edges=[])
        errors = graph.validate()
        self.assertEqual(len(errors), 1)
        self.assertIn("unknown quant_recipe 'no_such_recipe'", errors[0])
        # An explicit byte width makes the label informational only.
        node.weights[0].bytes_per_elem = 0.5
        self.assertEqual(graph.validate(), [])


class TestRuntimeRecipes(_TempRecipes):
    def test_new_recipe_via_json_only_reaches_tensor_cost_and_meta(self) -> None:
        self.assertNotIn(SYNTHETIC_NAME, list_quant_recipes())
        self.assertNotIn(SYNTHETIC_NAME, service.meta()["dtypes"])
        path = self.write("extra.json", {"schema_version": "0.1", "recipes": [SYNTHETIC_RECIPE]})

        loaded = load_quant_recipes(self.tmp)
        self.assertEqual([r.name for r in loaded], [SYNTHETIC_NAME])
        self.assertEqual(path.parent, self.tmp)

        # Registry / legacy mapping / TensorMeta
        self.assertEqual(quant_recipe_bytes(SYNTHETIC_NAME), SYNTHETIC_BYTES)
        self.assertEqual(DTYPE_DEFAULT_BYTES[SYNTHETIC_NAME], SYNTHETIC_BYTES)
        k, n = 4096, 4096
        weight = TensorMeta("w", [k, n], "int8", quant_recipe=SYNTHETIC_NAME)
        self.assertEqual(weight.nbytes(), k * n * SYNTHETIC_BYTES)
        self.assertEqual(TensorMeta("w", [k], SYNTHETIC_NAME).effective_bytes_per_elem(),
                         SYNTHETIC_BYTES)

        # Cost model: weight HBM traffic follows the derived bytes.
        def gemm(w: TensorMeta) -> SimNode:
            return SimNode(
                "g", OpType.GEMM,
                inputs=[TensorMeta("x", [16, k], "bf16")],
                weights=[w],
                outputs=[TensorMeta("y", [16, n], "bf16")],
                compute_dtype="bf16",
            )

        model = RooflineCostModel(ClusterTopology.load(B300_CLUSTER), "B300")
        quant = model.cost_node(gemm(weight))
        dense = model.cost_node(gemm(TensorMeta("w", [k, n], "bf16")))
        self.assertEqual(quant.hbm_weight_bytes, k * n * SYNTHETIC_BYTES)
        self.assertAlmostEqual(quant.hbm_weight_bytes / dense.hbm_weight_bytes,
                               SYNTHETIC_BYTES / 2.0, places=12)
        self.assertLess(quant.t_hbm_ms, dense.t_hbm_ms)

        # /meta
        self.assertIn(SYNTHETIC_NAME, service.meta()["dtypes"])
        self.assertEqual(service.meta()["dtypes"], sorted(service.meta()["dtypes"]))

    def test_single_recipe_file_and_overwrite(self) -> None:
        path = self.write("one.json", SYNTHETIC_RECIPE)
        load_quant_recipes(path)
        with self.assertRaisesRegex(ValueError, "already registered"):
            load_quant_recipes(path)
        changed = dict(SYNTHETIC_RECIPE, block_size=128)
        load_quant_recipes(self.write("one.json", changed), overwrite=True)
        self.assertEqual(quant_recipe_bytes(SYNTHETIC_NAME), 3 / 8 + 20 / (8 * 128))

    def test_register_false_parses_only(self) -> None:
        recipes_ = load_quant_recipes(self.write("one.json", SYNTHETIC_RECIPE), register=False)
        self.assertEqual(recipes_[0].bytes_per_elem, SYNTHETIC_BYTES)
        self.assertNotIn(SYNTHETIC_NAME, list_quant_recipes())

    def test_bundled_name_clash_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "already registered"):
            load_quant_recipes(self.write("x.json", {"name": "bf16", "element": {"bits": 16}}))
        with self.assertRaisesRegex(ValueError, "already registered"):
            register_quant_recipe(QuantRecipe("bf16", 16))
        self.assertEqual(quant_recipe_bytes("bf16"), 2.0)

    def test_bad_file_leaves_registry_untouched(self) -> None:
        self.write("a_good.json", SYNTHETIC_RECIPE)
        self.write("b_bad.json", {"name": "bad", "element": {"bits": 0}})
        with self.assertRaisesRegex(ValueError, r"b_bad\.json: .*element\.bits"):
            load_quant_recipes(self.tmp)
        self.assertNotIn(SYNTHETIC_NAME, list_quant_recipes())

    def test_duplicate_names_in_one_load(self) -> None:
        self.write("a.json", SYNTHETIC_RECIPE)
        self.write("b.json", SYNTHETIC_RECIPE)
        with self.assertRaisesRegex(ValueError, "duplicate quant recipe names"):
            load_quant_recipes(self.tmp)

    def test_missing_path(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_quant_recipes(self.tmp / "absent")


class TestRecipeValidation(_TempRecipes):
    def _bad(self, data: object, pattern: str) -> None:
        with self.subTest(pattern=pattern):
            path = self.write("bad.json", data)
            with self.assertRaisesRegex(ValueError, pattern):
                load_quant_recipe_file(path)

    def test_invalid_recipes(self) -> None:
        base = {"name": "r", "element": {"bits": 4}}
        self._bad({"element": {"bits": 4}}, "name must be a non-empty string")
        self._bad({"name": "r"}, "missing 'element'")
        self._bad({**base, "element": {"dtype": "x"}}, "missing 'bits'")
        self._bad({**base, "element": {"bits": 4.5}}, "positive integer")
        self._bad({**base, "element": {"bits": True}}, "positive integer")
        self._bad({**base, "element": {"bits": 4, "signed": True}}, "unknown keys")
        self._bad({**base, "bytes_per_elem": 0.5}, r"unknown keys \['bytes_per_elem'\]")
        self._bad({**base, "scale": {"bits": 8}}, "needs a block_size")
        self._bad({**base, "block_size": 32}, "block_size without a scale")
        self._bad({**base, "block_size": 0, "scale": {"bits": 8}}, "block_size must be a positive")
        self._bad({**base, "compute_dtype": ""}, "compute_dtype must be a non-empty")
        self._bad({"schema_version": "9.9", "recipes": []}, "unsupported schema_version")
        self._bad({"recipes": {}}, "'recipes' must be a list")
        self._bad({"recipes": [], "extra": 1}, "unknown top-level keys")
        self._bad([base], "must be an object")
        path = self.tmp / "broken.json"
        path.write_text("{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid JSON"):
            load_quant_recipe_file(path)

    def test_register_type_check(self) -> None:
        with self.assertRaises(TypeError):
            register_quant_recipe({"name": "x"})  # type: ignore[arg-type]


class TestBundledLocation(unittest.TestCase):
    def test_source_checkout_dir(self) -> None:
        self.assertEqual(bundled_quant_recipes_dir(), BUNDLED_DIR)

    def test_installed_prefix_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            share = Path(tmp) / "prefix" / "share" / "roofsim" / "configs" / "quant_recipes"
            share.mkdir(parents=True)
            found = bundled_quant_recipes_dir(
                source_root=Path(tmp) / "nosrc", prefixes=[Path(tmp) / "prefix"]
            )
            self.assertEqual(found, share)
            self.assertIsNone(
                bundled_quant_recipes_dir(source_root=Path(tmp) / "nosrc", prefixes=[])
            )

    def test_pyproject_ships_recipes(self) -> None:
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn(
            '"share/roofsim/configs/quant_recipes" = ["configs/quant_recipes/*.json"]', text
        )

    def test_core_has_no_recipe_table(self) -> None:
        """No bundled recipe name appears as a string literal in recipes.py / simgraph.py code."""
        import io
        import tokenize

        # (``bf16`` stays legal: it is SimNode's default compute dtype, not a byte table.)
        names = {q + n + q for n in LEGACY_TABLE if n != "bf16" for q in "\"'"}
        for mod in (recipes, sys.modules["roofsim.ir.simgraph"]):
            source = Path(mod.__file__).read_text(encoding="utf-8")
            strings = {
                tok.string for tok in tokenize.generate_tokens(io.StringIO(source).readline)
                if tok.type == tokenize.STRING
            }
            with self.subTest(module=mod.__name__):
                self.assertFalse(strings & names, strings & names)


if __name__ == "__main__":
    unittest.main()
