"""Small, offline checks for the agent-facing installation command."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import SimpleITK as sitk

from scripts import check_install as check


def test_published_install_is_separate_from_checkout(monkeypatch, tmp_path):
    monkeypatch.setattr(check, "ROOT", tmp_path)
    (tmp_path / 'pyproject.toml').write_text('[project]\nversion = "4.0.0"\n')
    commands = []
    monkeypatch.setattr(subprocess, "run", lambda command, **kw: commands.append(command))
    python = check.install(pypi=True, quiet=True)
    assert tmp_path / ".venv-agent-pypi" in python.parents
    assert any("moosez==4.0.0" in cmd for cmd in commands)
    assert not any("." in cmd for cmd in commands)


def test_result_checks_geometry_and_label_ids(tmp_path, monkeypatch):
    ct = tmp_path / "ct.nii.gz"
    mask = tmp_path / "mask.nii.gz"
    monkeypatch.setattr(check, "SAMPLE", ct)
    image = sitk.GetImageFromArray(np.ones((3, 4, 5), np.uint8))
    sitk.WriteImage(image, str(ct))
    sitk.WriteImage(image, str(mask))
    info = {"tool_version": "4.0.0", "accelerator": "cpu",
            "models": {check.MODEL: {"cases": {"ct": {"segmentation_file": str(mask)}}}}}
    (tmp_path / "MOOSE_information.json").write_text(json.dumps(info))
    dictionary = tmp_path / "clin_CT_organs_organ_indices.json"
    dictionary.write_text('{"organ_indices": {"1": {}}}')
    result = check.check_result(tmp_path, "cpu")
    assert result["foreground_voxels"] == 60 and result["label_ids"] == [1]
    with pytest.raises(ValueError, match="accelerator"):
        check.check_result(tmp_path, "cuda")
    dictionary.write_text('{"organ_indices": {"2": {}}}')
    with pytest.raises(ValueError, match="IDs"):
        check.check_result(tmp_path, None)
    image.SetOrigin((1, 0, 0))
    sitk.WriteImage(image, str(mask))
    with pytest.raises(ValueError, match="origin"):
        check.check_result(tmp_path, None)


def test_json_failure_has_a_nonzero_exit_code(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(check.sysconfig, "get_path", lambda name: str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["check_install.py", "--current-env", "--json"])
    assert check.main() != 0
    record = json.loads(capsys.readouterr().out)
    assert record["status"] == "fail" and "moosez" in record["error"]


def test_json_success_reports_the_installed_version(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["check_install.py", "--current-env", "--json"])
    monkeypatch.setattr(check, "run_sample", lambda *args: {"status": "pass", "version": "4.0.0"})
    assert check.main() == 0
    assert json.loads(capsys.readouterr().out) == {"status": "pass", "version": "4.0.0"}
