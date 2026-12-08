"""Quantisation / storage-format recipe registry (Issue #64).

A *recipe* describes how a tensor is stored: the bit width of one element, an
optional block (group) of elements that shares a scale and/or zero-point, the
bit widths of those, and the compute dtype family the recipe needs.  Plain
dtypes (``bf16``, ``int64``, ...) are recipes too: one element, no scale.

Effective bytes per element are **derived**, never typed in::

    bytes_per_elem = element_bits / 8 + (scale_bits + zero_point_bits) / (8 * block_size)

e.g. 4-bit elements with one 8-bit scale per 32 elements -> 0.53125 B.  The
arithmetic is exact (:class:`fractions.Fraction`) and converted to ``float``
once.

Recipes are data: versioned JSON under ``configs/quant_recipes/`` (bundled),
loaded lazily into a name-keyed registry on first use.  Extra recipe files can
be added at runtime with :func:`load_quant_recipes`; nothing in the core knows
any recipe by name.  Pure standard library.
"""

from __future__ import annotations

import json
import site
import sys
import sysconfig
import threading
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

__all__ = [
    "QUANT_RECIPES_DIRNAME",
    "QUANT_RECIPE_SCHEMA_VERSION",
    "QuantRecipe",
    "RecipeBytesView",
    "bundled_quant_recipes_dir",
    "find_quant_recipe",
    "get_quant_recipe",
    "list_quant_recipes",
    "load_quant_recipe_file",
    "load_quant_recipes",
    "quant_recipe_bytes",
    "register_quant_recipe",
    "unregister_quant_recipe",
]

#: Directory name of the bundled recipes, under ``configs/`` in a source checkout
#: and under ``<prefix>/share/roofsim/configs/`` in an installed wheel.
QUANT_RECIPES_DIRNAME = "quant_recipes"
QUANT_RECIPE_SCHEMA_VERSION = "0.1"

_RECIPE_KEYS = frozenset(
    {"name", "description", "element", "block_size", "scale", "zero_point", "compute_dtype"}
)
_PART_KEYS = frozenset({"dtype", "bits"})


def _positive_int(value: Any, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{what} must be a positive integer, got {value!r}")
    return value


def _optional_str(value: Any, what: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError(f"{what} must be a non-empty string or null, got {value!r}")
    return value


def _part(data: Any, what: str) -> tuple[str | None, int]:
    """Parse an ``{"dtype": ..., "bits": ...}`` part -> ``(dtype, bits)``."""
    if not isinstance(data, Mapping):
        raise ValueError(f"{what} must be an object with 'bits' (and optional 'dtype')")
    extra = sorted(set(data) - _PART_KEYS)
    if extra:
        raise ValueError(f"{what} has unknown keys {extra}")
    if "bits" not in data:
        raise ValueError(f"{what} is missing 'bits'")
    return _optional_str(data.get("dtype"), f"{what}.dtype"), _positive_int(
        data["bits"], f"{what}.bits"
    )


@dataclass(frozen=True)
class QuantRecipe:
    """One storage format.  ``bytes_per_elem`` is derived from the bit widths."""

    name: str
    element_bits: int
    element_dtype: str | None = None
    block_size: int | None = None
    scale_dtype: str | None = None
    scale_bits: int = 0
    zero_point_dtype: str | None = None
    zero_point_bits: int = 0
    compute_dtype: str | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"Quant recipe name must be a non-empty string, got {self.name!r}")
        _positive_int(self.element_bits, f"recipe {self.name!r}: element bits")
        for label, bits in (("scale", self.scale_bits), ("zero_point", self.zero_point_bits)):
            if isinstance(bits, bool) or not isinstance(bits, int) or bits < 0:
                raise ValueError(f"recipe {self.name!r}: {label} bits must be >= 0, got {bits!r}")
        side_bits = self.scale_bits + self.zero_point_bits
        if self.block_size is None:
            if side_bits:
                raise ValueError(
                    f"recipe {self.name!r}: a scale / zero-point needs a block_size "
                    "(number of elements sharing it)"
                )
        else:
            _positive_int(self.block_size, f"recipe {self.name!r}: block_size")
            if not side_bits:
                raise ValueError(
                    f"recipe {self.name!r}: block_size without a scale or zero_point is meaningless"
                )

    @property
    def bytes_per_elem_exact(self) -> Fraction:
        """Exact effective storage bytes per element (scale / zero-point amortised)."""
        value = Fraction(self.element_bits, 8)
        if self.block_size is not None:
            value += Fraction(self.scale_bits + self.zero_point_bits, 8 * self.block_size)
        return value

    @property
    def bytes_per_elem(self) -> float:
        return float(self.bytes_per_elem_exact)

    @property
    def is_block_scaled(self) -> bool:
        return self.block_size is not None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QuantRecipe:
        if not isinstance(data, Mapping):
            raise ValueError(f"A quant recipe must be an object, got {type(data).__name__}")
        name = data.get("name")
        label = f"recipe {name!r}"
        extra = sorted(set(data) - _RECIPE_KEYS)
        if extra:
            raise ValueError(f"{label}: unknown keys {extra}")
        if "element" not in data:
            raise ValueError(f"{label}: missing 'element'")
        element_dtype, element_bits = _part(data["element"], f"{label}: element")
        scale_dtype, scale_bits = (None, 0)
        if data.get("scale") is not None:
            scale_dtype, scale_bits = _part(data["scale"], f"{label}: scale")
        zp_dtype, zp_bits = (None, 0)
        if data.get("zero_point") is not None:
            zp_dtype, zp_bits = _part(data["zero_point"], f"{label}: zero_point")
        description = data.get("description", "")
        if not isinstance(description, str):
            raise ValueError(f"{label}: description must be a string")
        return cls(
            name=name,  # validated in __post_init__
            element_bits=element_bits,
            element_dtype=element_dtype,
            block_size=data.get("block_size"),
            scale_dtype=scale_dtype,
            scale_bits=scale_bits,
            zero_point_dtype=zp_dtype,
            zero_point_bits=zp_bits,
            compute_dtype=_optional_str(data.get("compute_dtype"), f"{label}: compute_dtype"),
            description=description,
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name}
        if self.description:
            out["description"] = self.description
        out["element"] = _part_dict(self.element_dtype, self.element_bits)
        if self.block_size is not None:
            out["block_size"] = self.block_size
        if self.scale_bits:
            out["scale"] = _part_dict(self.scale_dtype, self.scale_bits)
        if self.zero_point_bits:
            out["zero_point"] = _part_dict(self.zero_point_dtype, self.zero_point_bits)
        out["compute_dtype"] = self.compute_dtype
        out["bytes_per_elem"] = self.bytes_per_elem
        return out


def _part_dict(dtype: str | None, bits: int) -> dict[str, Any]:
    return {"dtype": dtype, "bits": bits} if dtype is not None else {"bits": bits}


# --------------------------------------------------------------------------- #
# Registry                                                                    #
# --------------------------------------------------------------------------- #
_REGISTRY: dict[str, QuantRecipe] = {}
_LOCK = threading.RLock()
_bundled_loaded = False


def bundled_quant_recipes_dir(
    *, source_root: str | Path | None = None, prefixes: Iterable[str | Path] | None = None
) -> Path | None:
    """Bundled recipe directory: source checkout first, then an installed wheel."""
    root = Path(source_root) if source_root is not None else Path(__file__).resolve().parents[3]
    candidates = [root / "configs" / QUANT_RECIPES_DIRNAME]
    if prefixes is None:
        prefixes = (sysconfig.get_path("data"), sys.prefix, sys.base_prefix, site.USER_BASE)
    share = Path("share") / "roofsim" / "configs" / QUANT_RECIPES_DIRNAME
    for prefix in dict.fromkeys(str(p) for p in prefixes if p):
        candidates.append(Path(prefix) / share)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _ensure_bundled() -> None:
    global _bundled_loaded
    if _bundled_loaded:
        return
    with _LOCK:
        if _bundled_loaded:
            return
        directory = bundled_quant_recipes_dir()
        if directory is None:
            raise FileNotFoundError(
                f"Bundled quant recipes not found: expected configs/{QUANT_RECIPES_DIRNAME}/ in "
                f"the source tree or share/roofsim/configs/{QUANT_RECIPES_DIRNAME}/ under the "
                "install prefix"
            )
        recipes = _parse_path(directory)
        for recipe in recipes:
            _REGISTRY.setdefault(recipe.name, recipe)
        _bundled_loaded = True


def register_quant_recipe(recipe: QuantRecipe, *, overwrite: bool = False) -> None:
    if not isinstance(recipe, QuantRecipe):
        raise TypeError(f"Expected QuantRecipe, got {type(recipe).__name__}")
    _ensure_bundled()
    with _LOCK:
        if recipe.name in _REGISTRY and not overwrite:
            raise ValueError(f"Quant recipe {recipe.name!r} is already registered")
        _REGISTRY[recipe.name] = recipe


def unregister_quant_recipe(name: str) -> None:
    """Remove a recipe (``KeyError`` if absent).  Mainly for tests."""
    _ensure_bundled()
    with _LOCK:
        del _REGISTRY[name]


def list_quant_recipes() -> list[str]:
    _ensure_bundled()
    return sorted(_REGISTRY)


def find_quant_recipe(name: str) -> QuantRecipe | None:
    """Recipe called ``name``, or ``None``."""
    _ensure_bundled()
    return _REGISTRY.get(name)


def get_quant_recipe(name: str) -> QuantRecipe:
    """Recipe called ``name``; ``ValueError`` listing the known recipes otherwise."""
    recipe = find_quant_recipe(name)
    if recipe is None:
        raise ValueError(
            f"Unknown quant recipe / dtype {name!r}; known recipes: {', '.join(list_quant_recipes())}"
        )
    return recipe


def quant_recipe_bytes(name: str) -> float:
    """Derived effective bytes per element of recipe ``name`` (``ValueError`` if unknown)."""
    return get_quant_recipe(name).bytes_per_elem


# --------------------------------------------------------------------------- #
# Loading                                                                     #
# --------------------------------------------------------------------------- #
def load_quant_recipe_file(path: str | Path) -> list[QuantRecipe]:
    """Parse one recipe file (not registered).

    The file holds either a single recipe object or
    ``{"schema_version": "0.1", "recipes": [<recipe>, ...]}``.
    """
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc}") from exc
    try:
        if isinstance(data, Mapping) and "recipes" in data:
            version = str(data.get("schema_version", QUANT_RECIPE_SCHEMA_VERSION))
            if version != QUANT_RECIPE_SCHEMA_VERSION:
                raise ValueError(f"unsupported schema_version {version!r}")
            extra = sorted(set(data) - {"schema_version", "recipes", "description"})
            if extra:
                raise ValueError(f"unknown top-level keys {extra}")
            items = data["recipes"]
            if not isinstance(items, list):
                raise ValueError("'recipes' must be a list")
            return [QuantRecipe.from_dict(item) for item in items]
        return [QuantRecipe.from_dict(data)]
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _parse_path(path: Path) -> list[QuantRecipe]:
    if path.is_dir():
        files = sorted(p for p in path.glob("*.json") if p.is_file())
    elif path.is_file():
        files = [path]
    else:
        raise FileNotFoundError(f"Quant recipe path not found: {path}")
    recipes = [r for f in files for r in load_quant_recipe_file(f)]
    names = [r.name for r in recipes]
    dupes = sorted({n for n in names if names.count(n) > 1})
    if dupes:
        raise ValueError(f"{path}: duplicate quant recipe names {dupes}")
    return recipes


def load_quant_recipes(
    path: str | Path, *, register: bool = True, overwrite: bool = False
) -> list[QuantRecipe]:
    """Load a recipe file, or every ``*.json`` in a directory (sorted by file name).

    With ``register`` (default) each recipe is added to the registry
    (``ValueError`` on a name clash unless ``overwrite``).  All files are parsed
    before any is registered, so a bad file leaves the registry untouched.
    """
    recipes = _parse_path(Path(path))
    if register:
        _ensure_bundled()
        with _LOCK:
            if not overwrite:
                clash = sorted(r.name for r in recipes if r.name in _REGISTRY)
                if clash:
                    raise ValueError(f"Quant recipes already registered: {clash}")
            for recipe in recipes:
                _REGISTRY[recipe.name] = recipe
    return recipes


class RecipeBytesView(Mapping[str, float]):
    """Read-only, live ``name -> derived bytes per element`` view of the registry.

    Backs the backward-compatible :data:`roofsim.ir.simgraph.DTYPE_DEFAULT_BYTES`.
    """

    def __getitem__(self, name: str) -> float:
        recipe = find_quant_recipe(name) if isinstance(name, str) else None
        if recipe is None:
            raise KeyError(name)
        return recipe.bytes_per_elem

    def __iter__(self) -> Iterator[str]:
        return iter(list_quant_recipes())

    def __len__(self) -> int:
        _ensure_bundled()
        return len(_REGISTRY)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and find_quant_recipe(name) is not None

    def __repr__(self) -> str:
        return f"RecipeBytesView({dict(self)!r})"
