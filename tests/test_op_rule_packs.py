"""JSON op-rule packs and the named attribute-extractor registry (Issue #57).

Torch-free.  The golden rule table ``tests/fixtures/op_rules/default_registry_rule_table.json``
was dumped from the Python rule tables that the packs replaced (pattern, match
kind, canonical op, framework, extractor name, defaults, prologue, skip -- in
registration order); the bundled packs must resolve to exactly that table.
"""

from __future__ import annotations

import importlib.util
import inspect
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import unittest
import venv
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT / "src"), str(ROOT / "tests")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from roofsim.frontends import attribute_extractors as ax  # noqa: E402
from roofsim.frontends.op_registry import (  # noqa: E402
    OP_RULES_DIRNAME,
    CanonicalOpRegistry,
    OpMappingRule,
    bundled_op_rules_dir,
    bundled_rule_packs,
    default_registry,
)
from roofsim.frontends.runtime_hook import RoofSimCaptureBackend, make_roofsim_compile_backend  # noqa: E402
from roofsim.ir.simgraph import OpType  # noqa: E402
from test_framework_neutrality import FORBIDDEN_WORDS, token_words  # noqa: E402

RULES_DIR = ROOT / "configs" / OP_RULES_DIRNAME
GOLDEN = ROOT / "tests" / "fixtures" / "op_rules" / "default_registry_rule_table.json"
BUNDLED_PACKS = ["aten", "vllm", "sglang", "roofsim"]


def _table(registry: CanonicalOpRegistry) -> list[dict]:
    return [rule.to_dict() for rule in registry.rules]


def _write(path: Path, doc: object) -> Path:
    path.write_text(json.dumps(doc), encoding="utf-8")
    return path


class ResolvedRuleTableTest(unittest.TestCase):
    """The packs reproduce the former Python rule tables exactly."""

    def test_default_registry_equals_golden_table(self) -> None:
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        self.assertEqual(len(golden), 482)
        self.assertEqual(_table(default_registry()), golden)

    def test_named_extractors_resolve_to_registered_callables(self) -> None:
        for rule in default_registry().rules:
            if rule.extractor_name is not None:
                self.assertIs(rule.attribute_extractor, ax.get_attribute_extractor(rule.extractor_name))
            else:
                self.assertIsNone(rule.attribute_extractor)

    def test_pack_order_and_selection(self) -> None:
        self.assertEqual(list(bundled_rule_packs()), BUNDLED_PACKS)
        golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
        explicit = default_registry(packs=BUNDLED_PACKS)
        self.assertEqual(_table(explicit), golden)
        aten = default_registry(["aten"])
        self.assertEqual({r.framework for r in aten.rules}, {"aten"})
        self.assertEqual(_table(aten), [row for row in golden if row["framework"] == "aten"])

    def test_resolution_spot_checks(self) -> None:
        reg = default_registry()
        self.assertEqual(reg.resolve("aten::linear").canonical_op, OpType.GEMM)
        self.assertTrue(reg.resolve("aten::view").skip)
        self.assertEqual(reg.resolve("deep_gemm::m_grouped_gemm_fp8").canonical_op, OpType.GROUPED_GEMM)
        self.assertEqual(reg.resolve(["aten::rms_norm.default", "aten::rms_norm"]).extractor_name, "norm_kind")
        rule = reg.resolve("module::sglang.srt.layers.layernorm.Gemma3RMSNorm")
        self.assertEqual((rule.canonical_op, rule.prologue_op), (OpType.NORM, OpType.ELEMENTWISE))


class BundledPackFilesTest(unittest.TestCase):
    def test_pack_documents_are_well_formed(self) -> None:
        extractors = set(ax.list_attribute_extractors())
        for name, path in bundled_rule_packs().items():
            with self.subTest(pack=name):
                doc = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(doc["pack"], path.stem)
                self.assertEqual(set(doc) - {"pack", "framework", "load_order", "description", "rules"}, set())
                self.assertTrue(doc["framework"] and doc["description"])
                for entry in doc["rules"]:
                    self.assertNotIn("framework", entry)  # one framework per pack
                    if "attribute_extractor" in entry:
                        self.assertIn(entry["attribute_extractor"], extractors)

    def test_plain_rule_files_are_not_packs(self) -> None:
        self.assertTrue((RULES_DIR / "example_custom_ops.json").is_file())
        self.assertNotIn("example_custom_ops", bundled_rule_packs())

    def test_bundled_dir_discovery(self) -> None:
        self.assertEqual(bundled_op_rules_dir(), RULES_DIR)
        with tempfile.TemporaryDirectory() as tmp:
            empty, prefix = Path(tmp) / "src", Path(tmp) / "venv"
            empty.mkdir()
            self.assertIsNone(bundled_op_rules_dir(source_root=empty, prefixes=[prefix]))
            wheel_dir = prefix / "share" / "roofsim" / "configs" / OP_RULES_DIRNAME
            wheel_dir.mkdir(parents=True)
            self.assertEqual(bundled_op_rules_dir(source_root=empty, prefixes=["", prefix]), wheel_dir)

    def test_wheel_ships_rule_packs(self) -> None:
        text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('"share/roofsim/configs/op_rules" = ["configs/op_rules/*.json"]', text)


def _clean_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    return env


def _prefix_python(prefix: Path) -> Path:
    return prefix / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def _prefix_console_script(prefix: Path) -> Path:
    return prefix / ("Scripts/roofsim.exe" if os.name == "nt" else "bin/roofsim")


def _ambient_console_scripts() -> list[Path]:
    """Console scripts the *running* environment installed for this project."""
    scripts = sysconfig.get_path("scripts")
    if not scripts:
        return []
    path = Path(scripts) / ("roofsim.exe" if os.name == "nt" else "roofsim")
    return [path] if path.is_file() else []


def _install_into_temp_prefix(tmp_path: Path, env: dict[str, str]) -> Path:
    """Build the project from a copy and install that wheel into ``tmp_path/venv``.

    The install is deliberately isolated: ``--ignore-installed`` stops pip from
    treating the running environment's copy of this very project as a
    reinstall target and uninstalling it (which would delete its console
    script, see :class:`TempPrefixInstallIsolationTest`).
    """
    # Build from a copy: an in-tree build would leave build/ and *.egg-info behind.
    project = tmp_path / "project"
    ignore = shutil.ignore_patterns("__pycache__", "*.egg-info", "*.pyc")
    for sub in ("src", "configs"):
        shutil.copytree(ROOT / sub, project / sub, ignore=ignore)
    for name in ("pyproject.toml", "README.md"):
        shutil.copy2(ROOT / name, project / name)
    build = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
         "--no-index", "-q", "-w", str(tmp_path / "dist"), str(project)],
        capture_output=True, text=True, env=env, timeout=300,
    )
    if build.returncode != 0:
        raise unittest.SkipTest(f"cannot build a wheel here: {build.stderr.strip()[-300:]}")
    (wheel,) = (tmp_path / "dist").glob("roofsim-*.whl")
    prefix = tmp_path / "venv"
    venv.EnvBuilder(with_pip=False).create(prefix)
    install = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--no-index", "--ignore-installed",
         "--no-warn-script-location", "-q", "--prefix", str(prefix), str(wheel)],
        capture_output=True, text=True, env=env, timeout=300,
    )
    if install.returncode != 0:
        raise AssertionError(f"installing the built wheel failed: {install.stderr}")
    return prefix


@unittest.skipUnless(
    importlib.util.find_spec("setuptools") and importlib.util.find_spec("pip"),
    "building a wheel needs setuptools and pip",
)
class InstalledWheelTest(unittest.TestCase):
    """Packs are found through the installed-package path (``<prefix>/share/roofsim``)."""

    def test_installed_wheel_loads_bundled_packs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            env = _clean_env()
            prefix = _install_into_temp_prefix(tmp_path, env)
            python = _prefix_python(prefix)
            probe = (
                "import json; from roofsim.frontends.op_registry import bundled_op_rules_dir, "
                "default_registry; print(json.dumps({'dir': str(bundled_op_rules_dir()), "
                "'table': [r.to_dict() for r in default_registry().rules]}))"
            )
            run = subprocess.run(
                [str(python), "-I", "-c", probe], capture_output=True, text=True, env=env,
                cwd=tmp, timeout=120,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            out = json.loads(run.stdout)
            self.assertEqual(
                Path(out["dir"]).resolve(),
                (prefix / "share" / "roofsim" / "configs" / OP_RULES_DIRNAME).resolve(),
            )
            self.assertEqual(out["table"], json.loads(GOLDEN.read_text(encoding="utf-8")))

    def test_installed_console_script_runs(self) -> None:
        """The wheel installs a working ``roofsim`` console script, not just an importable module."""
        with tempfile.TemporaryDirectory() as tmp:
            env = _clean_env()
            prefix = _install_into_temp_prefix(Path(tmp), env)
            script = _prefix_console_script(prefix)
            self.assertTrue(script.is_file(), f"console script missing from the wheel install: {script}")
            run = subprocess.run(
                [str(_prefix_python(prefix)), str(script), "info"],
                capture_output=True, text=True, env=env, cwd=tmp, timeout=120,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("RoofSim", run.stdout)


class AmbientConsoleScriptTest(unittest.TestCase):
    """Whatever installed this package must leave a runnable ``roofsim`` script.

    Regression for Issue #57 CI on Python 3.10: the test suite deleted the
    console script installed by ``pip install -e .`` and the next CI step died
    with ``roofsim: command not found`` (exit 127).  Runs in CI on every Python
    version that has the package installed; skips in a bare source checkout.
    """

    def test_ambient_console_script_runs(self) -> None:
        scripts = _ambient_console_scripts()
        if not scripts:
            self.skipTest("roofsim is not installed as a console script in this environment")
        run = subprocess.run([str(scripts[0]), "info"], capture_output=True, text=True,
                             env=_clean_env(), timeout=120)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertIn("RoofSim", run.stdout)


@unittest.skipUnless(
    importlib.util.find_spec("setuptools") and importlib.util.find_spec("pip"),
    "building a wheel needs setuptools and pip",
)
class TempPrefixInstallIsolationTest(unittest.TestCase):
    """Installing into a temporary prefix must leave the running environment alone.

    Regression for Issue #57: ``pip install --prefix <tmp>`` of the project the
    CI job had just installed editable made pip uninstall that ambient copy,
    deleting its ``roofsim`` console script.  A later CI step then died with
    ``roofsim: command not found`` (exit 127) on Python 3.10.
    """

    def test_temp_prefix_install_keeps_the_ambient_distribution(self) -> None:
        try:
            before = metadata.distribution("roofsim")
        except metadata.PackageNotFoundError:
            self.skipTest("roofsim is not installed in this environment")
        scripts = _ambient_console_scripts()
        with tempfile.TemporaryDirectory() as tmp:
            _install_into_temp_prefix(Path(tmp), _clean_env())
        after = metadata.distribution("roofsim")  # raises if the temp install uninstalled it
        self.assertEqual(after.version, before.version)
        self.assertEqual(str(after.locate_file("")), str(before.locate_file("")))
        self.assertEqual([str(p) for p in scripts if not p.exists()], [],
                         "temporary wheel install removed the ambient console script(s)")


class RulePackFormatTest(unittest.TestCase):
    def test_patterns_expand_in_order_with_shared_fields(self) -> None:
        reg = CanonicalOpRegistry()
        n = reg.load_rules({"framework": "x", "rules": [
            {"patterns": ["x::a", "x::b"], "canonical_op": "norm", "attribute_extractor": "norm_kind",
             "default_attributes": {"k": 1}},
            {"pattern": "x::c", "skip": True},
        ]})
        self.assertEqual(n, 3)
        self.assertEqual([r.target_pattern for r in reg.rules], ["x::a", "x::b", "x::c"])
        a = reg.resolve("x::a")
        self.assertEqual((a.framework, a.extractor_name, a.default_attributes), ("x", "norm_kind", {"k": 1}))
        self.assertIsNot(a.default_attributes, reg.resolve("x::b").default_attributes)

    def test_invalid_entries_leave_registry_untouched(self) -> None:
        bad_docs = [
            [{"pattern": "x::a", "patterns": ["x::b"], "canonical_op": "gemm"}],
            [{"patterns": [], "canonical_op": "gemm"}],
            [{"patterns": "x::a", "canonical_op": "gemm"}],
            [{"pattern": "x::a", "canonical_op": "gemm", "attribute_extractor": "no_such_extractor"}],
            [{"pattern": "x::a", "canonical_op": "gemm", "attribute_extractor": 3}],
        ]
        for doc in bad_docs:
            with self.subTest(doc=doc):
                reg = CanonicalOpRegistry()
                with self.assertRaises(ValueError):
                    reg.load_rules(doc)
                self.assertEqual(len(reg), 0)

    def test_extractor_name_roundtrip(self) -> None:
        rule = OpMappingRule("x::conv", OpType.GEMM, attribute_extractor="conv_implicit_gemm")
        self.assertIs(rule.attribute_extractor, ax.get_attribute_extractor("conv_implicit_gemm"))
        data = rule.to_dict()
        self.assertEqual(data["attribute_extractor"], "conv_implicit_gemm")
        self.assertEqual(OpMappingRule.from_dict(data).attribute_extractor, rule.attribute_extractor)
        # A registered callable gets its name; an ad-hoc callable is not serialised.
        self.assertEqual(OpMappingRule("x::y", attribute_extractor=ax._conv_attrs).extractor_name,
                         "conv_implicit_gemm")
        adhoc = OpMappingRule("x::z", attribute_extractor=lambda ctx: {})
        self.assertIsNone(adhoc.extractor_name)
        self.assertNotIn("attribute_extractor", adhoc.to_dict())
        with self.assertRaises(ValueError):
            OpMappingRule("x::w", attribute_extractor=42)

    def test_extra_packs_from_any_path_and_custom_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pack = _write(Path(tmp) / "mylib.json", {
                "pack": "mylib", "framework": "mylib", "load_order": 5, "description": "test",
                "rules": [{"pattern": "aten::linear", "canonical_op": "custom"},
                          {"pattern": "mylib::*_mm", "match": "glob", "canonical_op": "gemm"}],
            })
            reg = default_registry(packs=["aten", pack])
            self.assertEqual(reg.resolve("aten::linear").framework, "mylib")  # later pack wins
            self.assertEqual(reg.resolve("mylib::fp8_mm").canonical_op, OpType.GEMM)
            reg2 = CanonicalOpRegistry().load_pack(str(pack))
            self.assertEqual(len(reg2), 2)
            # A custom rules_dir: its packs only, in (load_order, name) order.
            _write(Path(tmp) / "early.json", {"pack": "early", "framework": "e", "load_order": 1,
                                             "description": "d", "rules": []})
            _write(Path(tmp) / "notes.json", {"rules": []})  # plain rule file, not a pack
            self.assertEqual(list(bundled_rule_packs(tmp)), ["early", "mylib"])
            self.assertEqual(len(default_registry(rules_dir=tmp)), 2)
            self.assertEqual(len(default_registry(["mylib"], rules_dir=tmp)), 2)

    def test_pack_errors(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown rule pack"):
            default_registry(["no_such_pack"])
        with self.assertRaisesRegex(ValueError, "Unknown rule pack"):
            CanonicalOpRegistry().load_builtin("tensorflow")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "No op-rule packs"):
                default_registry(rules_dir=tmp)
            bad = _write(Path(tmp) / "a.json", {"pack": "b", "rules": []})
            with self.assertRaisesRegex(ValueError, "file stem"):
                bundled_rule_packs(tmp)
            _write(bad, {"pack": "a", "rules": [], "colour": "red"})
            with self.assertRaisesRegex(ValueError, "unknown rule-pack keys"):
                bundled_rule_packs(tmp)
            _write(bad, {"pack": "a", "load_order": "1", "rules": []})
            with self.assertRaisesRegex(ValueError, "load_order"):
                bundled_rule_packs(tmp)


class AttributeExtractorRegistryTest(unittest.TestCase):
    def test_registered_names_are_neutral(self) -> None:
        words = frozenset(FORBIDDEN_WORDS)
        names = ax.list_attribute_extractors()
        self.assertIn("attention_bhsd", names)
        for name in names:
            self.assertEqual(token_words(name, words), set(), name)

    def test_register_custom_extractor(self) -> None:
        def fn(ctx: object) -> dict:
            return {"x": 1}

        ax.register_attribute_extractor("test_issue57_custom", fn)
        try:
            self.assertIs(ax.get_attribute_extractor("test_issue57_custom"), fn)
            ax.register_attribute_extractor("test_issue57_custom", fn)  # idempotent
            with self.assertRaises(ValueError):
                ax.register_attribute_extractor("test_issue57_custom", lambda ctx: {})
            rule = OpMappingRule.from_dict({"pattern": "x::y", "canonical_op": "gemm",
                                            "attribute_extractor": "test_issue57_custom"})
            self.assertIs(rule.attribute_extractor, fn)
        finally:
            ax._EXTRACTORS.pop("test_issue57_custom", None)
        for bad_name, bad_fn in (("", fn), ("ok", 3)):
            with self.assertRaises((ValueError, TypeError)):
                ax.register_attribute_extractor(bad_name, bad_fn)


class RuntimeHookFrameworkTest(unittest.TestCase):
    def test_no_framework_default(self) -> None:
        for fn in (make_roofsim_compile_backend, RoofSimCaptureBackend.__init__):
            with self.subTest(fn=fn.__qualname__):
                self.assertEqual(inspect.signature(fn).parameters["framework"].default, "generic")

    def test_framework_is_free_string(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            backend = make_roofsim_compile_backend(tmp, framework="my-runtime.v2")
            self.assertEqual(backend.framework, "my-runtime.v2")
            self.assertEqual(make_roofsim_compile_backend(tmp).framework, "generic")


if __name__ == "__main__":
    unittest.main()
