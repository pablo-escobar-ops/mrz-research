"""YAML configuration loading into validated pydantic models.

Config files may inherit from other files with a top-level ``extends`` key (a path or list of
paths, relative to the file). Later sources override earlier ones with a recursive dict merge.
Notebooks can override any value with dotted keys::

    cfg = load_config("configs/ocr/stage1.yaml", OcrTrainConfig, {"optim.lr": 1e-4})
"""

import copy
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict

_EXTENDS_KEY = "extends"


class StrictModel(BaseModel):
    """Base for all config models: unknown keys are errors, instances are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


ModelT = TypeVar("ModelT", bound=BaseModel)


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``override`` into a copy of ``base`` (mappings merge, rest replaces)."""
    merged = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_yaml(path: str | Path, _seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    """Load a YAML mapping, resolving ``extends`` chains.

    Raises:
        ValueError: on a non-mapping document or an ``extends`` cycle.
    """
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"cyclic 'extends' involving {path}")
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping")

    parents = data.pop(_EXTENDS_KEY, [])
    if isinstance(parents, str):
        parents = [parents]
    merged: dict[str, Any] = {}
    for parent in parents:
        merged = deep_merge(merged, load_yaml(path.parent / parent, _seen | {path}))
    return deep_merge(merged, data)


def apply_overrides(data: Mapping[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of ``data`` with dotted-key overrides applied (``{"optim.lr": 1e-4}``)."""
    result = copy.deepcopy(dict(data))
    for dotted, value in overrides.items():
        node = result
        *parents, leaf = dotted.split(".")
        for key in parents:
            child = node.setdefault(key, {})
            if not isinstance(child, dict):
                raise ValueError(f"cannot override '{dotted}': '{key}' is not a mapping")
            node = child
        node[leaf] = value
    return result


def load_config(
    path: str | Path, model: type[ModelT], overrides: Mapping[str, Any] | None = None
) -> ModelT:
    """Load, merge, override and validate a config file into ``model``."""
    data = apply_overrides(load_yaml(path), overrides or {})
    return model.model_validate(data)


def dump_config(config: BaseModel, path: Path) -> None:
    """Write a config model as YAML (used to store the resolved config of a run)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config.model_dump(mode="json"), fh, sort_keys=False)
