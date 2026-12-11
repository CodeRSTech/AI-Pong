import json
from pathlib import Path

import pytest

from scripts.diagnose_checkpoints import diagnose, main
from src.ga.player import IndividualPlayer


def test_diagnostics_records_reproducible_actions_and_misses(tmp_path):
    checkpoint = tmp_path / "model.pt"
    IndividualPlayer().neural_net.save_weights(str(checkpoint))
    result = diagnose([checkpoint], [72601, 72602], 100)
    assert result == diagnose([checkpoint], [72601, 72602], 100)
    assert len(result["runs"]) == 2
    for run in result["runs"]:
        assert sum(run["actions"].values()) == 100
        assert len(run["misses"]) == run["cpu_score"]
        assert len(run["checkpoint_sha256"]) == 64
    output = tmp_path / "report.json"
    assert main(["--checkpoint", str(checkpoint), "--seed", "72601", "--steps", "2",
                 "--output", str(output)]) == 0
    assert len(json.loads(output.read_text())["runs"]) == 1
    with pytest.raises(FileExistsError):
        main(["--checkpoint", str(checkpoint), "--seed", "72601", "--output", str(output)])


def test_diagnostics_rejects_duplicate_seeds():
    with pytest.raises(ValueError, match="unique"):
        diagnose([Path("checkpoint.pt")], [3, 3], 10)
