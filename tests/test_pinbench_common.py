from pathlib import Path

import pytest

from claw_eval.graders import get_grader
from claw_eval.models.content import TextBlock
from claw_eval.models.message import Message
from claw_eval.models.task import TaskDefinition
from claw_eval.models.trace import TraceMessage


@pytest.mark.parametrize(
    ("task_id", "line"),
    [
        ("T087_pinbench_market_news_brief", "# Market brief"),
        ("T089_pinbench_config_workflow_notes", "- Check the endpoint"),
        ("T090_pinbench_config_change_plan", "1. Back up production"),
        ("T095_pinbench_apm_market_research", "## Executive summary"),
    ],
)
def test_required_structure_matches_at_line_starts(task_id: str, line: str) -> None:
    tasks = Path(__file__).resolve().parents[1] / "tasks"
    task = TaskDefinition.from_yaml(tasks / task_id / "task.yaml")
    grader = get_grader(task_id, tasks_dir=tasks)

    def completion(reply: str) -> float:
        response = Message(role="assistant", content=[TextBlock(text=reply)])
        message = TraceMessage(trace_id="test", message=response)
        return grader.grade([message], [], task).completion

    # Keep length and keywords constant so only the marker's position changes.
    assert completion(f"{line}\nIntro") == completion(f"Intro\n{line}") > completion(f"Intro {line}")
