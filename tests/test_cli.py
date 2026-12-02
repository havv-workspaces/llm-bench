import pytest

from llm_bench.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert "llm-bench" in capsys.readouterr().out
