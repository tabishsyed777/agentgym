import sys
from pathlib import Path
from runpy import run_path

import pytest


def test_invalid_evaluation_arguments(monkeypatch):
    cli = run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "run_eval.py"))
    for args in (["--n-seeds", "0"], ["--difficulties", "6"], ["--envs", "web", "web"]):
        monkeypatch.setattr(sys, "argv", ["run_eval.py", *args])
        with pytest.raises(SystemExit) as error:
            cli["parse_args"]()
        assert error.value.code == 2
