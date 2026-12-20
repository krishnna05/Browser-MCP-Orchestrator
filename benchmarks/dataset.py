"""Versioned public inputs, fixture pages and separate grading labels."""

import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from orchestration.state import WorkflowStatus

ROOT = Path(__file__).resolve().parent
VERSION = "1.0"
COUNTS = dict(simple=15, structured=15, research=15, comparison=15,
              numeric=10, conflict=10, missing=10, recovery=10)
PROFILES = ("fixed_sequential", "adaptive_sequential", "adaptive_parallel", "verification_analysis")
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
Slug = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{1,79}$")]


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Page(Spec):
    title: Text
    layout: Literal["paragraph", "note", "list", "table"]
    intro: Text
    lines: list[Text] = Field(min_length=1)


class Task(Spec):
    task_id: Slug
    dataset_version: Literal["1.0"]
    category: str
    difficulty: Literal["easy", "medium", "hard"]
    objective: Text
    source_references: list[Slug] = Field(min_length=1)
    applicable_execution_profiles: list[str] = Field(min_length=1)
    tags: list[str]
    fault: Literal["none", "navigate_once", "navigate_twice", "navigation_down", "timeout_once",
                   "empty_once", "empty_twice", "snapshot_reset", "second_reset", "second_empty", "unconfirmed_once"]


class Fact(Spec):
    entity: Text
    property: Text
    value: Text
    source: Slug
    tolerance: Decimal = Field(Decimal(0), ge=0, allow_inf_nan=False)

    def key(self):
        return self.entity + " " + self.property

    def sentence(self):
        return f"{self.key()} is {self.value}."


class Label(Spec):
    expected_facts: list[Fact]
    expected_records: list[Fact]
    expected_source_ids: list[Slug] = Field(min_length=1)
    mandatory_requirements: list[Text] = Field(min_length=1)
    acceptable_alternatives: dict[Text, list[Text]]
    expected_conflicts: list[tuple[Fact, Fact]]
    expected_abstention: bool = Field(strict=True)
    expected_terminal_outcomes: list[WorkflowStatus] = Field(min_length=1)
    scoring_method: Literal["facts", "records", "conflict", "abstention"]


def validate(task: Task, label: Label, pages: dict[str, Page]):
    facts = label.expected_facts + label.expected_records
    pairs = label.expected_conflicts
    expected = {"structured": "records", "missing": "abstention", "conflict": "conflict"}.get(task.category, "facts")
    refs = set(task.source_references)
    keys = {f.key() for f in facts}
    valid = (
        refs <= pages.keys() and len(refs) == len(task.source_references)
        and set(label.expected_source_ids) == refs and len(label.expected_source_ids) == len(refs)
        and set(task.applicable_execution_profiles) <= set(PROFILES)
        and len(set(task.tags) & {"holdout", "development"}) == 1
        and label.scoring_method == expected and label.expected_abstention == (expected == "abstention")
        and bool(pairs) == (expected == "conflict") and bool(label.expected_records) == (expected == "records")
        and bool(label.expected_facts) == (expected == "facts")
        and len(keys) == len(facts) and label.acceptable_alternatives.keys() <= keys
        and (not facts or set(label.mandatory_requirements) == keys)
        and all(a.key() == b.key() and a.value != b.value and a.source != b.source for a, b in pairs)
        and (task.category == "recovery") == (task.fault != "none")
    )
    assertions = facts + [item for pair in pairs for item in pair]
    if assertions:
        valid = valid and {f.source for f in assertions} == refs and all(
            f.sentence() in pages[f.source].lines for f in assertions)
    if not valid:
        raise ValueError(f"Inconsistent task or source label for {task.task_id}")


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate dataset key")
    return result


class Dataset:
    def __init__(self, root: Path = ROOT):
        inputs, pages, labels = data = [
            json.loads((root / path).read_text(encoding="utf8"), object_pairs_hook=unique)
            for path in ("datasets/tasks.json", "fixtures/pages.json", "datasets/labels.json")
        ]
        self.checksum = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        self.tasks = [Task.model_validate(item) for item in inputs]
        self.pages = {k: Page.model_validate(page) for k, page in pages.items()}
        self.labels = {k: Label.model_validate(value) for k, value in labels.items()}
        ids = {t.task_id for t in self.tasks}
        if (Counter(t.category for t in self.tasks) != COUNTS or len(ids) != 100 or ids != labels.keys()
                or len({t.objective for t in self.tasks}) != 100
                or Counter(t.category for t in self.tasks if "holdout" in t.tags) != dict.fromkeys(COUNTS, 2)):
            raise ValueError("Invalid distribution, holdout or task identity")
        for task in self.tasks:
            validate(task, self.labels[task.task_id], self.pages)
