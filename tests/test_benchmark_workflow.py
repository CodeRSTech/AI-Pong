from pathlib import Path


def test_benchmark_workflow_exposes_validation_and_bounded_runtime():
    workflow = (Path(__file__).resolve().parents[1] / ".github" / "workflows" / "benchmark.yml").read_text(
        encoding="utf-8"
    )
    assert 'validation_games:\n' in workflow
    assert 'VALIDATION_GAMES: ${{ inputs.validation_games }}' in workflow
    assert '--validation-games "$VALIDATION_GAMES"' in workflow
    assert '("VALIDATION_GAMES", 1)' in workflow
    assert "timeout-minutes: 330" in workflow
    assert "timeout-minutes: 270" in workflow
    assert "timeout-minutes: 45" in workflow
    assert "if: always()" in workflow
