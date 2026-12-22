import json

import pytest

from score_summary import analyze_model


@pytest.mark.parametrize(
    ("scores", "expected_avg", "expected_pass"),
    [
        ([0.6] * 4, 0.6, False),
        ([1.0] * 4, 1.0, True),
        ([1.0, 1.0, 1.0, 0.0], 0.75, True),
        ([0.75] * 3, 0.75, True),
        ([1.0, 1.0], 2 / 3, False),
    ],
)
def test_average_uses_all_graded_trials_and_pads_missing_ones(
    tmp_path, scores, expected_avg, expected_pass
):
    for i, score in enumerate(scores):
        trace = tmp_path / f"T01_{i:08x}.jsonl"
        event = {"type": "grading_result", "task_id": "T01", "task_score": score}
        trace.write_text(json.dumps(event) + "\n", encoding="utf-8")

    result = analyze_model("model", tmp_path)
    task = result["tasks"]["T01"]
    assert task["n_graded"] == len(scores)
    assert task["avg_score"] == pytest.approx(expected_avg)
    assert task["avg_pass"] is expected_pass
    assert result["overall_avg_score"] == pytest.approx(expected_avg)
    assert result["n_avg_pass"] == int(expected_pass)
