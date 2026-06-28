"""Tests for the CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from discopy_workflow.cli import main


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "discopy-workflow" in out


def test_cli_diagram_linear(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["diagram", "--preset", "linear", "--size", "4"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "4 tasks" in out
    assert "Boxes" in out


def test_cli_diagram_diamond(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["diagram", "--preset", "diamond", "--depth", "2"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "tasks" in out


def test_cli_run_linear(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["run", "--preset", "linear", "--size", "5", "--seed", "10"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Both backends agree" in out


def test_cli_run_diamond(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["run", "--preset", "diamond", "--depth", "2", "--seed", "0"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Both backends agree" in out


def test_cli_benchmark_specific_workflow(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    wf_path = tmp_path / "wf.json"
    wf_path.write_text(
        json.dumps(
            {
                "tasks": [
                    {"id": "a", "op": "load", "inputs": []},
                    {"id": "b", "op": "clean", "inputs": ["a"]},
                    {"id": "c", "op": "feat", "inputs": ["b"]},
                    {"id": "d", "op": "score", "inputs": ["c"]},
                ]
            }
        )
    )
    rc = main(["benchmark", "--workflow", str(wf_path), "--iterations", "30"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "reduction" in out.lower()


def test_cli_benchmark_sweep(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["benchmark", "--sizes", "8,16", "--iterations", "20"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "memory benchmark sweep" in out.lower()


def test_cli_requires_workflow_or_preset(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["diagram"])
