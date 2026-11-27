"""Framework- and recipe-neutrality guard for ``src/roofsim`` (Issue #62).

RoofSim's core must stay framework- and recipe-neutral (see ``AGENTS.md`` §7):
knowledge about a specific serving framework, kernel library or model family
belongs in data under ``configs/`` or in a pluggable adapter registered by name,
never in a Python code path.

This test scans every ``src/roofsim/**/*.py`` file with :mod:`tokenize` (code
identifiers and string literals; comments and docstrings are ignored) for the
identifiers in :data:`FORBIDDEN_WORDS`.  Matching is case-insensitive and
whole-token: each token is split into sub-words on ``_``, ``.``, ``:``, digits
and camelCase boundaries, and a hit is a run of 1..3 adjacent sub-words whose
concatenation equals a forbidden word (so ``deep_gemm``, ``DeepGEMM`` and
``deepgemm`` all match ``deepgemm``; ``Llama3RotaryEmbedding`` matches
``llama``; ``fallama`` does not).

Every current hit is listed in :data:`ALLOWLIST`, keyed by ``(file, word)``
with the issue that will remove it.  The test fails on any *new* hit and also
when an allow-listed hit disappears, so the list can only shrink.
``configs/**`` data files are out of scope.

Pure stdlib; runs under ``python -m unittest`` and ``pytest``.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = ROOT / "src" / "roofsim"

# --------------------------------------------------------------------------- #
# Maintained word list.  Spell each entry without separators; matching ignores
# ``_``/``-``/case.  Deliberately excluded: generic PyTorch/aten names
# (``flash_attention`` in ``aten::_scaled_dot_product_flash_attention``) and
# bare short words that collide with maths identifiers (``phi``).
# --------------------------------------------------------------------------- #
FORBIDDEN_WORDS: dict[str, str] = {
    # Serving frameworks / runtimes
    "vllm": "framework",
    "sglang": "framework",
    "trtllm": "framework",
    "tensorrt": "framework",
    "lmdeploy": "framework",
    "mooncake": "framework",
    "nixl": "framework",
    # Kernel / communication libraries and fused-kernel recipes
    "deepgemm": "kernel-library",
    "deepep": "kernel-library",
    "flashinfer": "kernel-library",
    "flashattn": "kernel-library",
    "flashmla": "kernel-library",
    "megamoe": "kernel-library",
    "cutlass": "kernel-library",
    "marlin": "kernel-library",
    "machete": "kernel-library",
    "triton": "kernel-library",
    "aiter": "kernel-library",
    # Model families
    "llama": "model-family",
    "qwen": "model-family",
    "mixtral": "model-family",
    "mistral": "model-family",
    "deepseek": "model-family",
    "gemma": "model-family",
    "llava": "model-family",
    "internvl": "model-family",
    "glm": "model-family",
    "kimi": "model-family",
    "phi3": "model-family",  # not bare "phi": collides with maths identifiers
}

# --------------------------------------------------------------------------- #
# Shrink-only allow-list: (path relative to repo root, word) -> removing issue.
# When you remove the last occurrence of a word from a file, delete its entry.
# Never add an entry without an open issue that removes it.
# --------------------------------------------------------------------------- #
_RULES = "src/roofsim/frontends/_builtin_rules.py"
_HOOK = "src/roofsim/frontends/runtime_hook.py"
_FUSION = "src/roofsim/passes/fusion.py"

ALLOWLIST: dict[tuple[str, str], str] = {
    # Framework / kernel / model op rules as Python data -> JSON rule packs.
    (_RULES, "vllm"): "#57",
    (_RULES, "sglang"): "#57",
    (_RULES, "deepgemm"): "#57",
    (_RULES, "flashattn"): "#57",
    (_RULES, "cutlass"): "#57",
    (_RULES, "marlin"): "#57",
    (_RULES, "machete"): "#57",
    (_RULES, "triton"): "#57",
    (_RULES, "deepseek"): "#57",
    (_RULES, "gemma"): "#57",
    (_RULES, "llama"): "#57",
    (_RULES, "phi3"): "#57",
    # framework="sglang" default and the _SOURCE_FRONTENDS table.
    (_HOOK, "vllm"): "#57",
    (_HOOK, "sglang"): "#57",
    # Fusion presets hard-registered under framework names.
    (_FUSION, "vllm"): "#63",
    (_FUSION, "sglang"): "#63",
    (_FUSION, "deepep"): "#63",
    (_FUSION, "megamoe"): "#63",
}

_SUBWORD = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_MAX_RUN = 3
_SCANNED_TOKEN_TYPES = frozenset(
    t
    for t in (
        tokenize.NAME,
        tokenize.STRING,
        getattr(tokenize, "FSTRING_MIDDLE", None),  # Python >= 3.12
        getattr(tokenize, "TSTRING_MIDDLE", None),  # Python >= 3.14
    )
    if t is not None
)


def _normalise(word: str) -> str:
    return re.sub(r"[^0-9a-z]", "", word.lower())


def token_words(text: str, words: frozenset[str]) -> set[str]:
    """Forbidden words found in one token, whole-token / case-insensitive."""
    parts = [m.group(0).lower() for m in _SUBWORD.finditer(text)]
    found: set[str] = set()
    for i in range(len(parts)):
        joined = ""
        for j in range(i, min(i + _MAX_RUN, len(parts))):
            joined += parts[j]
            if joined in words:
                found.add(joined)
    return found


def _docstring_positions(source: str) -> set[tuple[int, int]]:
    positions: set[tuple[int, int]] = set()
    nodes = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, nodes) and node.body:
            first = node.body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                positions.add((first.lineno, first.col_offset))
    return positions


def scan_source(source: str, words: frozenset[str]) -> dict[str, list[tuple[int, str]]]:
    """Map forbidden word -> [(line, token)] for code tokens of ``source``."""
    docstrings = _docstring_positions(source)
    hits: dict[str, list[tuple[int, str]]] = {}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type not in _SCANNED_TOKEN_TYPES:
            continue  # comments, operators, f-string delimiters, ...
        if tok.type == tokenize.STRING and tok.start in docstrings:
            continue
        for word in token_words(tok.string, words):
            hits.setdefault(word, []).append((tok.start[0], tok.string))
    return hits


def scan_tree(root: Path = SRC_ROOT) -> dict[tuple[str, str], list[tuple[int, str]]]:
    words = frozenset(FORBIDDEN_WORDS)
    result: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        for word, locs in scan_source(path.read_text(encoding="utf-8"), words).items():
            result[(rel, word)] = locs
    return result


class TestScanner(unittest.TestCase):
    """The scanner itself: what counts as a hit and what does not."""

    WORDS = frozenset({"vllm", "sglang", "deepgemm", "llama", "flashattn"})

    def _hits(self, source: str) -> set[str]:
        return set(scan_source(source, self.WORDS))

    def test_word_list_is_normalised_and_non_empty(self) -> None:
        self.assertTrue(FORBIDDEN_WORDS)
        for word in FORBIDDEN_WORDS:
            self.assertEqual(word, _normalise(word), word)

    def test_identifiers_and_strings_are_hits(self) -> None:
        self.assertEqual(self._hits("vllm_rules = 1\n"), {"vllm"})
        self.assertEqual(self._hits("x = {'k': 'sglang'}\n"), {"sglang"})
        self.assertEqual(self._hits("p = 'deep_gemm::*grouped*'\n"), {"deepgemm"})
        self.assertEqual(self._hits("class DeepGEMMRunner: pass\n"), {"deepgemm"})
        self.assertEqual(self._hits("n = 'Llama3RotaryEmbedding'\n"), {"llama"})
        self.assertEqual(self._hits("f = 'flash_attn_varlen_func'\n"), {"flashattn"})
        self.assertEqual(self._hits("m = 'pkg.layers.SGLangThing'\n"), {"sglang"})

    def test_fstring_contents_are_hits(self) -> None:
        self.assertEqual(self._hits("x = 1\ns = f'{x}-vllm'\n"), {"vllm"})

    def test_comments_and_docstrings_are_ignored(self) -> None:
        source = (
            '"""Module docstring mentioning vLLM and SGLang."""\n'
            "# comment: deep_gemm\n"
            "def f():\n"
            '    """Llama docstring."""\n'
            "    return 1  # sglang\n"
            "class C:\n"
            "    '''flash_attn'''\n"
        )
        self.assertEqual(self._hits(source), set())

    def test_non_docstring_string_in_body_is_a_hit(self) -> None:
        source = 'def f():\n    """Doc."""\n    return "vllm"\n'
        self.assertEqual(self._hits(source), {"vllm"})

    def test_substrings_inside_a_subword_are_not_hits(self) -> None:
        self.assertEqual(self._hits("fallama = 'xvllmx'\nllamas = 2\n"), set())


class TestFrameworkNeutrality(unittest.TestCase):
    """The guard: current hits must equal the shrink-only allow-list."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hits = scan_tree()

    def test_allowlist_entries_point_to_issues_and_known_words(self) -> None:
        for (rel, word), issue in ALLOWLIST.items():
            self.assertIn(word, FORBIDDEN_WORDS, (rel, word))
            self.assertRegex(issue, r"^#\d+$", (rel, word))
            self.assertTrue(rel.startswith("src/roofsim/") and rel.endswith(".py"), rel)

    def test_no_new_framework_or_recipe_identifiers_in_core(self) -> None:
        new = sorted(set(self.hits) - set(ALLOWLIST))
        if new:
            lines = []
            for rel, word in new:
                locs = ", ".join(f"L{ln} {tok!r}" for ln, tok in self.hits[(rel, word)][:5])
                lines.append(f"  {rel}: {word!r} ({FORBIDDEN_WORDS[word]}) at {locs}")
            self.fail(
                "Framework/recipe-specific identifiers in src/roofsim (AGENTS.md §7). Move "
                "this knowledge to configs/ data or a pluggable adapter registered by name; "
                "do not extend the allow-list:\n" + "\n".join(lines)
            )

    def test_allowlist_only_shrinks(self) -> None:
        stale = sorted(set(ALLOWLIST) - set(self.hits))
        if stale:
            self.fail(
                "Allow-listed hits no longer present - delete these ALLOWLIST entries "
                "in tests/test_framework_neutrality.py:\n"
                + "\n".join(f"  {rel}: {word!r} ({ALLOWLIST[(rel, word)]})" for rel, word in stale)
            )


class TestNeutralityRuleIsDocumented(unittest.TestCase):
    """AGENTS.md and the C/D prompts carry the rule this guard enforces."""

    def test_agents_md_has_neutral_core_section(self) -> None:
        text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        self.assertIn("Framework- and recipe-neutral core", text)
        self.assertIn("tests/test_framework_neutrality.py", text)

    def test_dev_and_verifier_prompts_carry_the_rule(self) -> None:
        prompts = ROOT / "configs" / "agents" / "prompts"
        for name in ("agent_c.md", "agent_d.md"):
            text = (prompts / name).read_text(encoding="utf-8")
            self.assertIn("recipe-neutral", text, name)


if __name__ == "__main__":
    unittest.main()
