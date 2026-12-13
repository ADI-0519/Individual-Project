"""The real published report must reproduce without models or local raw vectors."""

import importlib.util
from pathlib import Path


def test_frozen_robustness_release_hashes_and_cpu_replay():
    path = Path(__file__).resolve().parents[1] / "scripts/check_probe_robustness_release.py"
    spec = importlib.util.spec_from_file_location("robustness_release_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.verify()
    assert result["passed"] is True
    assert result["evaluation_rows"] == 192
    assert result["model_calls"] == 0
