"""Fusion recipes as data: neutral rule registry + JSON recipes (Issue #63)."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from passes_support import (  # noqa: E402
    DENSE_FIXTURE,
    PRESETS,
    ROOT,
    deployments,
    fixture_graphs,
    with_preset,
)
from roofsim.ir.simgraph import OpType  # noqa: E402
from roofsim.passes import fusion  # noqa: E402
from roofsim.passes.fusion import (  # noqa: E402
    EPILOGUE_RULE,
    FUSION_RECIPES_DIRNAME,
    MOE_COMM_COMPUTE_RULE,
    QKV_RULE,
    ChainRule,
    FusionPass,
    FusionPreset,
    NeighborPattern,
    NodePattern,
    SiblingRule,
    StarRule,
    apply_preset,
    build_fusion_rule,
    bundled_fusion_recipes_dir,
    get_fusion_preset,
    list_fusion_presets,
    list_fusion_rules,
    load_fusion_recipe,
    load_fusion_recipes,
    register_fusion_rule,
    rule_from_dict,
    unregister_fusion_preset,
    unregister_fusion_rule,
)
from roofsim.passes.pipeline import lower_graph  # noqa: E402

RECIPES_DIR = ROOT / "configs" / FUSION_RECIPES_DIRNAME

# The presets exactly as `main` hard-coded them in Python before Issue #63.
_ALL_TO_ALL = NodePattern.of(OpType.COLLECTIVE, collective_kind="all_to_all")
_LEGACY_GENERIC = (
    SiblingRule(
        name="qkv", member=NodePattern.of(OpType.GEMM), consumer=NodePattern.of(OpType.ATTENTION)
    ),
    ChainRule(
        name="epilogue",
        anchor=NodePattern.of(OpType.GEMM, OpType.GROUPED_GEMM),
        absorb=NodePattern.of(OpType.NORM, OpType.ACTIVATION, OpType.ELEMENTWISE),
    ),
)
_LEGACY_MOE = StarRule(
    name="megamoe",
    anchor=NodePattern.of(OpType.GROUPED_GEMM, OpType.MOE_FUSED),
    neighbors=(
        NeighborPattern("pred", NodePattern.of(OpType.MOE_ROUTER), required=True),
        NeighborPattern("pred", _ALL_TO_ALL, required=False, exclusive=True),
        NeighborPattern("succ", _ALL_TO_ALL, required=False, exclusive=True),
    ),
    fusion_kind="comm_compute",
)
LEGACY_PRESETS = {
    "none": FusionPreset("none", (), "Identity: no fusion."),
    "vllm_default": FusionPreset(
        "vllm_default", _LEGACY_GENERIC, "Generic QKV + gemm epilogue fusion."
    ),
    "deepep_unfused": FusionPreset(
        "deepep_unfused",
        _LEGACY_GENERIC,
        "Generic rules; MoE dispatch/combine collectives remain separate nodes.",
    ),
    "sglang_megamoe": FusionPreset(
        "sglang_megamoe",
        (_LEGACY_MOE, *_LEGACY_GENERIC),
        "Generic rules plus router/dispatch/expert/combine comm-compute supernode.",
    ),
}


def _write(directory: Path, name: str, data: object) -> Path:
    path = directory / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class RuleRegistryTests(unittest.TestCase):
    def test_neutral_rules_registered(self) -> None:
        rules = set(list_fusion_rules())
        for name in ("qkv_sibling", "gemm_epilogue", "moe_comm_compute_block"):
            self.assertIn(name, rules)
        self.assertTrue({"chain", "siblings", "star"} <= rules)

    def test_default_params_reproduce_generic_rules(self) -> None:
        self.assertEqual(build_fusion_rule("qkv_sibling"), QKV_RULE)
        self.assertEqual(build_fusion_rule("gemm_epilogue"), EPILOGUE_RULE)
        moe = build_fusion_rule("moe_comm_compute_block", {"name": "megamoe"})
        self.assertEqual(moe, _LEGACY_MOE)
        self.assertEqual(MOE_COMM_COMPUTE_RULE.fusion_kind, "comm_compute")

    def test_moe_block_collectives_are_params(self) -> None:
        none_absorbed = build_fusion_rule(
            "moe_comm_compute_block", {"absorb_dispatch": None, "absorb_combine": None}
        )
        self.assertEqual(len(none_absorbed.neighbors), 1)  # router only
        custom = build_fusion_rule("moe_comm_compute_block", {"absorb_combine": "reduce_scatter"})
        self.assertEqual(custom.neighbors[2].direction, "succ")
        self.assertEqual(dict(custom.neighbors[2].pattern.attrs), {"collective_kind": "reduce_scatter"})
        with self.assertRaises(ValueError):
            build_fusion_rule("moe_comm_compute_block", {"absorb_dispatch": 3})

    def test_rule_param_validation(self) -> None:
        with self.assertRaises(ValueError):
            build_fusion_rule("no_such_rule")
        with self.assertRaises(ValueError):
            build_fusion_rule("gemm_epilogue", {"bogus": 1})
        with self.assertRaises(ValueError):
            build_fusion_rule("gemm_epilogue", {"fusion_kind": "bogus"})
        with self.assertRaises(ValueError):
            build_fusion_rule("gemm_epilogue", {"anchor_op_types": "gemm"})
        with self.assertRaises(ValueError):
            build_fusion_rule("gemm_epilogue", {"anchor_op_types": ["not_an_op"]})
        with self.assertRaises(ValueError):
            build_fusion_rule("qkv_sibling", ["not", "a", "mapping"])  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_fusion_rule("moe_comm_compute_block", {"comm_sm_fraction": 0.99})
        with self.assertRaises(ValueError):
            build_fusion_rule("moe_comm_compute_block", {"comm_sm_fraction": True})
        with self.assertRaises(ValueError):
            build_fusion_rule("chain", {"anchor": {"op_types": ["gemm"]}})  # missing fields

    def test_explicit_kind_rules(self) -> None:
        spec = EPILOGUE_RULE.to_dict()
        spec.pop("kind")
        self.assertEqual(build_fusion_rule("chain", spec), EPILOGUE_RULE)

    def test_register_custom_rule(self) -> None:
        def factory(params):
            return ChainRule(
                name=str(params.get("name", "norm_act")),
                anchor=NodePattern.of(OpType.NORM),
                absorb=NodePattern.of(OpType.ACTIVATION),
            )

        register_fusion_rule("unit_norm_act", factory)
        try:
            with self.assertRaises(ValueError):
                register_fusion_rule("unit_norm_act", factory)
            register_fusion_rule("unit_norm_act", factory, overwrite=True)
            self.assertEqual(build_fusion_rule("unit_norm_act").name, "norm_act")
        finally:
            unregister_fusion_rule("unit_norm_act")
        self.assertNotIn("unit_norm_act", list_fusion_rules())
        with self.assertRaises(TypeError):
            register_fusion_rule("x", "not callable")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            register_fusion_rule("", factory)

    def test_comm_sm_fraction_roundtrip_and_applied(self) -> None:
        rule = build_fusion_rule("gemm_epilogue", {"comm_sm_fraction": 0.25})
        self.assertEqual(rule.to_dict()["comm_sm_fraction"], 0.25)
        self.assertEqual(rule_from_dict(rule.to_dict()), rule)
        self.assertNotIn("comm_sm_fraction", EPILOGUE_RULE.to_dict())
        out = apply_preset(fixture_graphs()[DENSE_FIXTURE], FusionPreset("unit", (rule,)))
        fused = [n for n in out.nodes if n.op_type is OpType.FUSED_SUPERNODE]
        self.assertTrue(fused)
        self.assertTrue(all(n.execution.get("comm_sm_fraction") == 0.25 for n in fused))


class BundledRecipeTests(unittest.TestCase):
    def test_list_presets_unchanged(self) -> None:
        self.assertEqual(list_fusion_presets(), sorted(PRESETS))

    def test_bundled_files_reproduce_legacy_presets_exactly(self) -> None:
        for name, legacy in LEGACY_PRESETS.items():
            self.assertEqual(get_fusion_preset(name), legacy, name)

    def test_none_is_builtin_not_a_file(self) -> None:
        names = {json.loads(p.read_text())["name"] for p in RECIPES_DIR.glob("*.json")}
        self.assertNotIn("none", names)
        self.assertEqual(names, set(PRESETS) - {"none"})

    def test_bundled_files_use_neutral_rule_entries(self) -> None:
        neutral = set(list_fusion_rules())
        for path in sorted(RECIPES_DIR.glob("*.json")):
            data = json.loads(path.read_text())
            self.assertEqual(path.stem, data["name"])
            self.assertTrue(data["description"])
            for entry in data["rules"]:
                self.assertEqual(set(entry) - {"rule", "params"}, set(), path.name)
                self.assertIn(entry["rule"], neutral)

    def test_bundled_dir_discovery(self) -> None:
        self.assertEqual(bundled_fusion_recipes_dir(), RECIPES_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            empty, prefix = Path(tmp) / "src", Path(tmp) / "venv"
            empty.mkdir()
            self.assertIsNone(bundled_fusion_recipes_dir(source_root=empty, prefixes=[prefix]))
            wheel_dir = prefix / "share" / "roofsim" / "configs" / FUSION_RECIPES_DIRNAME
            wheel_dir.mkdir(parents=True)
            self.assertEqual(
                bundled_fusion_recipes_dir(source_root=empty, prefixes=["", prefix]), wheel_dir
            )

    def test_wheel_ships_recipes(self) -> None:
        text = (ROOT / "pyproject.toml").read_text()
        self.assertIn('"share/roofsim/configs/fusion_recipes" = ["configs/fusion_recipes/*.json"]', text)

    def test_recipe_json_roundtrip(self) -> None:
        for name in PRESETS:
            preset = get_fusion_preset(name)
            self.assertEqual(FusionPreset.from_dict(json.loads(json.dumps(preset.to_dict()))), preset)


class LoaderTests(unittest.TestCase):
    def test_load_directory_registers_and_applies(self) -> None:
        recipe = {
            "name": "unit_epilogue_recipe",
            "description": "epilogue only",
            "rules": [{"rule": "gemm_epilogue", "params": {"name": "epi"}}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            _write(Path(tmp), "a.json", recipe)
            (Path(tmp) / "notes.txt").write_text("ignored")
            loaded = load_fusion_recipes(tmp)
        try:
            self.assertEqual([r.name for r in loaded], ["unit_epilogue_recipe"])
            self.assertIn("unit_epilogue_recipe", list_fusion_presets())
            ctx = {"deployment": {"fusions": {"preset": "unit_epilogue_recipe"}}, "role": None}
            out = FusionPass().run(fixture_graphs()[DENSE_FIXTURE], ctx)
            ids = [n.node_id for n in out.nodes if n.op_type is OpType.FUSED_SUPERNODE]
            self.assertTrue(ids)
            self.assertTrue(all(i.endswith("__epi") for i in ids))
        finally:
            unregister_fusion_preset("unit_epilogue_recipe")

    def test_load_single_file_without_registering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp), "r.json", {"name": "unit_file", "rules": []})
            (preset,) = load_fusion_recipes(path, register=False)
            self.assertEqual(load_fusion_recipe(path), preset)
        self.assertNotIn("unit_file", list_fusion_presets())

    def test_clash_with_bundled_requires_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write(Path(tmp), "x.json", {"name": "sglang_megamoe", "rules": []})
            with self.assertRaises(ValueError):
                load_fusion_recipes(tmp)
            original = get_fusion_preset("sglang_megamoe")
            try:
                load_fusion_recipes(tmp, overwrite=True)
                self.assertEqual(get_fusion_preset("sglang_megamoe").rules, ())
            finally:
                fusion.register_fusion_preset(original, overwrite=True)

    def test_bad_files_leave_registry_untouched(self) -> None:
        before = list_fusion_presets()
        bad_payloads = [
            {"rules": []},  # no name
            {"name": "unit_bad", "rules": {}},  # rules not a list
            {"name": "unit_bad", "rules": [{"rule": "nope"}]},
            {"name": "unit_bad", "rules": [{"rule": "qkv_sibling", "extra": 1}]},
            {"name": "unit_bad", "rules": ["qkv_sibling"]},
        ]
        for payload in bad_payloads:
            with tempfile.TemporaryDirectory() as tmp:
                _write(Path(tmp), "a_good.json", {"name": "unit_good", "rules": []})
                _write(Path(tmp), "b_bad.json", payload)
                with self.assertRaises(ValueError, msg=payload):
                    load_fusion_recipes(tmp)
            self.assertEqual(list_fusion_presets(), before)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "broken.json").write_text("{not json")
            with self.assertRaises(ValueError):
                load_fusion_recipes(tmp)
            _write(Path(tmp), "broken.json", {"name": "dup", "rules": []})
            _write(Path(tmp), "dup2.json", {"name": "dup", "rules": []})
            with self.assertRaises(ValueError):
                load_fusion_recipes(tmp)
            with self.assertRaises(FileNotFoundError):
                load_fusion_recipes(Path(tmp) / "missing")
        self.assertEqual(list_fusion_presets(), before)

    def test_explicit_rule_dicts_still_accepted(self) -> None:
        preset = FusionPreset.from_dict({"name": "unit_explicit", "rules": [EPILOGUE_RULE.to_dict()]})
        self.assertEqual(preset.rules, (EPILOGUE_RULE,))


# SHA-256 of ``lower_graph(...).to_json()`` per fixture x deployment x role x
# preset, captured on ``main`` before Issue #63 (Python-registered presets).
_GOLDEN = ROOT / "tests" / "fixtures" / "fusion_recipes_lowered_sha256.json"


class LoweringIdentityTests(unittest.TestCase):
    def test_lowered_graphs_byte_identical_to_legacy_presets(self) -> None:
        golden = json.loads(_GOLDEN.read_text())
        graphs, deps = fixture_graphs(), deployments()
        seen = set()
        for g, graph in sorted(graphs.items()):
            for d, dep in sorted(deps.items()):
                for role in sorted(dep.get("roles", {})):
                    for preset in PRESETS:
                        key = f"{g}|{d}|{role}|{preset}"
                        text = lower_graph(graph, with_preset(dep, preset), role).to_json()
                        digest = hashlib.sha256(text.encode()).hexdigest()
                        self.assertEqual(digest, golden[key], key)
                        seen.add(key)
        self.assertEqual(seen, set(golden))
        self.assertGreaterEqual(len({k.split("|")[0] for k in seen}), 4)

    def test_registry_presets_match_legacy_on_every_graph(self) -> None:
        for g, graph in fixture_graphs().items():
            for name, legacy in LEGACY_PRESETS.items():
                self.assertEqual(
                    apply_preset(graph, name).to_json(),
                    apply_preset(graph, legacy).to_json(),
                    f"{g}/{name}",
                )


if __name__ == "__main__":
    unittest.main()
