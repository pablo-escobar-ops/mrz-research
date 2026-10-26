import json
from pathlib import Path

import pytest

from mrz.utils.config import StrictModel
from mrz.utils.run import find_resumable_run, git_info, start_run


class Cfg(StrictModel):
    lr: float = 0.1


def test_start_run_creates_reproducibility_files(tmp_path: Path) -> None:
    run, resumed = start_run(tmp_path, "ocr_stage1", Cfg())
    assert not resumed
    for name in ("config.resolved.yaml", "env.json", "git.json", "train.log"):
        assert (run.root / name).is_file(), name
    assert "packages" in json.loads((run.root / "env.json").read_text())


def test_git_info_uses_the_package_checkout_not_the_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On Colab notebooks run in /content, outside the repository: runs were named "_nogit".
    if git_info(Path(__file__).resolve().parents[2])["sha"] is None:
        pytest.skip("tests are not running from a git checkout")
    monkeypatch.chdir(tmp_path)
    info = git_info()
    assert info["sha"] is not None and len(info["sha"]) == 40
    run, _ = start_run(tmp_path / "runs", "probe", Cfg())
    assert not run.run_id.endswith("_nogit")
    assert run.run_id.endswith(info["sha"][:7])


def test_resume_picks_latest_run_with_checkpoint(tmp_path: Path) -> None:
    assert find_resumable_run(tmp_path, "det") is None
    old = tmp_path / "20260101-000000_det_abc1234"
    new = tmp_path / "20260102-000000_det_abc1234"
    for run_dir in (old, new):
        (run_dir / "checkpoints").mkdir(parents=True)
        (run_dir / "checkpoints" / "last.pt").write_bytes(b"x")
    (tmp_path / "20260103-000000_det_abc1234").mkdir()  # no checkpoint -> not resumable
    run, resumed = start_run(tmp_path, "det", Cfg())
    assert resumed
    assert run.root == new
