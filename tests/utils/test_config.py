from pathlib import Path

import pytest
from pydantic import ValidationError

from mrz.utils.config import (
    StrictModel,
    apply_overrides,
    deep_merge,
    dump_config,
    load_config,
    load_yaml,
)


class Optim(StrictModel):
    lr: float
    weight_decay: float = 0.0


class TrainConfig(StrictModel):
    name: str
    epochs: int
    optim: Optim


def test_deep_merge_does_not_mutate_inputs() -> None:
    base = {"a": {"b": 1, "c": 2}, "d": 1}
    merged = deep_merge(base, {"a": {"c": 3}, "e": 4})
    assert merged == {"a": {"b": 1, "c": 3}, "d": 1, "e": 4}
    assert base == {"a": {"b": 1, "c": 2}, "d": 1}


def test_extends_chain_and_overrides(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text("epochs: 30\noptim:\n  lr: 0.0003\n  weight_decay: 0.01\n")
    (tmp_path / "child.yaml").write_text("extends: base.yaml\nname: child\noptim:\n  lr: 0.001\n")
    cfg = load_config(tmp_path / "child.yaml", TrainConfig, {"epochs": 5})
    assert cfg == TrainConfig(name="child", epochs=5, optim=Optim(lr=0.001, weight_decay=0.01))


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    (tmp_path / "c.yaml").write_text("name: x\nepochs: 1\noptim: {lr: 0.1}\ntypo: 1\n")
    with pytest.raises(ValidationError):
        load_config(tmp_path / "c.yaml", TrainConfig)


def test_extends_cycle_detected(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("extends: b.yaml\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\n")
    with pytest.raises(ValueError, match="cyclic"):
        load_yaml(tmp_path / "a.yaml")


def test_apply_overrides_rejects_non_mapping_parent() -> None:
    with pytest.raises(ValueError):
        apply_overrides({"a": 1}, {"a.b": 2})


def test_dump_roundtrip(tmp_path: Path) -> None:
    cfg = TrainConfig(name="x", epochs=2, optim=Optim(lr=0.1))
    dump_config(cfg, tmp_path / "out.yaml")
    assert load_config(tmp_path / "out.yaml", TrainConfig) == cfg
