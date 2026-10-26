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


def test_sessions_and_freeze_are_recorded_per_start_and_resume(tmp_path: Path) -> None:
    run, _ = start_run(tmp_path, "det", Cfg())
    run.last_checkpoint.write_bytes(b"x")  # make it resumable
    again, resumed = start_run(tmp_path, "det", Cfg())
    assert resumed and again.root == run.root
    sessions = run.sessions()
    assert [s["session"] for s in sessions] == [0, 1]
    assert [s["resumed"] for s in sessions] == [False, True]
    assert all({"sha", "dirty"} <= set(s["git"]) for s in sessions)
    assert "pydantic" in {name.lower() for name in sessions[0]["packages"]}
    pins = (run.root / "requirements.freeze.txt").read_text().splitlines()
    assert pins and all("==" in line for line in pins)


def test_dirty_code_saves_a_patch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import mrz.utils.run as run_module

    monkeypatch.setattr(run_module, "git_info", lambda: {"sha": "a" * 40, "dirty": True})
    monkeypatch.setattr(run_module, "git_diff", lambda: "diff --git a/x b/x\n+change\n")
    run, _ = start_run(tmp_path, "dirty", Cfg())
    session = run.sessions()[0]
    assert session["patch"] == "diffs/session-0.patch"
    assert "+change" in (run.root / session["patch"]).read_text()
    assert run.run_id.endswith("_aaaaaaa")


def test_record_inputs_keeps_history_and_warns_on_change(tmp_path: Path) -> None:
    run, _ = start_run(tmp_path / "runs", "x", Cfg())
    data = tmp_path / "index.jsonl"
    data.write_text("a\n")
    first = run.record_inputs({"index": data, "absent": tmp_path / "missing"})
    assert first["absent"]["missing"] is True and "sha256" in first["index"]
    data.write_text("b\n")
    run.record_inputs({"index": data})
    # The warning lands in the run's own log, where an audit of the run would look.
    log = (run.root / "train.log").read_text(encoding="utf-8")
    assert "inputs changed since this run started: ['index']" in log
    history = json.loads((run.root / "inputs.json").read_text())["sessions"]
    assert len(history) == 2
    assert history[0]["inputs"]["index"]["sha256"] != history[1]["inputs"]["index"]["sha256"]
