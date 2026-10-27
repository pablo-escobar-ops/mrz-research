"""Notebook hygiene, as required by CLAUDE.md (enforced here so CI catches violations).

* outputs are never committed (they may contain data samples);
* every Colab notebook carries the bootstrap cell from ``notebooks/_bootstrap.md`` verbatim,
  and the on-prem notebook (``ONPREM``) carries none: it must never clone from GitHub;
* every code cell is valid Python (IPython ``%`` / ``!`` lines aside);
* notebooks call ``mrz`` code and never define functions or classes of their own.
"""

import ast
import json
import re
from pathlib import Path

import pytest

NOTEBOOKS_DIR = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOKS = sorted(NOTEBOOKS_DIR.glob("*.ipynb"))
# Run on the company machine from the unpacked bundle (installed there, no Drive, no git).
ONPREM = {"09_onprem_finetune.ipynb"}
_MAGIC = re.compile(r"^\s*[%!]")


def _cells(path: Path) -> list[dict[str, object]]:
    return list(json.loads(path.read_text(encoding="utf-8"))["cells"])


def _source(cell: dict[str, object]) -> str:
    source = cell["source"]
    return "".join(source) if isinstance(source, list) else str(source)


def _bootstrap() -> str:
    text = (NOTEBOOKS_DIR / "_bootstrap.md").read_text(encoding="utf-8")
    match = re.search(r"```python\n(# --- mrz bootstrap.*?)```", text, re.S)
    assert match, "_bootstrap.md lost its bootstrap block"
    return match.group(1).strip()


def test_there_are_notebooks() -> None:
    assert len(NOTEBOOKS) >= 7


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_no_outputs_committed(path: Path) -> None:
    for i, cell in enumerate(_cells(path)):
        if cell["cell_type"] == "code":
            assert not cell.get("outputs"), f"cell {i} has outputs: strip them (nbstripout)"
            assert cell.get("execution_count") is None, f"cell {i} has an execution count"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_bootstrap_cell_is_verbatim(path: Path) -> None:
    sources = [_source(c).strip() for c in _cells(path) if c["cell_type"] == "code"]
    marked = [s for s in sources if s.startswith("# --- mrz bootstrap")]
    if path.name in ONPREM:
        assert marked == [], "on-prem notebooks run from the bundle: no Colab/GitHub bootstrap"
    else:
        assert marked == [_bootstrap()], "copy the cell from notebooks/_bootstrap.md unchanged"


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_code_cells_parse_and_define_nothing(path: Path) -> None:
    for i, cell in enumerate(_cells(path)):
        if cell["cell_type"] != "code":
            continue
        source = _source(cell)
        code = "\n".join("" if _MAGIC.match(line) else line for line in source.splitlines())
        tree = ast.parse(code, filename=f"{path.name}[cell {i}]")
        if source.lstrip().startswith("# --- mrz bootstrap"):
            continue  # the bootstrap's helpers are the one sanctioned exception
        defined = [
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        ]
        assert not defined, f"cell {i} defines {defined}: move the logic into src/mrz/"
