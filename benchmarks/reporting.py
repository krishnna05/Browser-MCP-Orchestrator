"""Sanitized, reproducible views of the private trial journal."""

import csv
import json
from pathlib import Path

from .metrics import analyze


def csv_safe(value):
    text = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value if value is not None else "")
    if isinstance(value, str) and text.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + text
    return text


def write_csv(path, records, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for item in records:
            writer.writerow([csv_safe(item.get(key)) for key in fields])


def command(manifest, row=None):
    flags = ["run" if row or manifest["filters"]["profile"] else "compare", "--mode", manifest["mode"],
             "--seed", manifest["seed"], "--timeout", manifest["workflow_limits"]["deadline"],
             "--repetitions", manifest["repetitions"]]
    filters = dict(profile=row["profile"], task_id=row["task_id"]) if row else manifest["filters"]
    for key, value in filters.items():
        if value is not None:
            for entry in value if isinstance(value, list) else [value]:
                flags.extend(["--" + key.replace("_", "-"), entry])
    if row and manifest["mode"] == "live_model":
        flags.extend(["--limit", 1])
    for key in ("max_calls", "max_seconds", "max_usd"):
        if manifest[key] is not None:
            flags.extend(["--" + key.replace("_", "-"), manifest[key]])
    if manifest["mode"] == "live_model":
        if manifest.get("model_profile"):
            flags.extend(["--model-profile", manifest["model_profile"]])
        if manifest.get("groq_snapshot"):
            flags.append("--groq-snapshot")
        flags.append("--dry-run")
    return r".\.venv\Scripts\python.exe -m benchmarks.cli " + " ".join(map(str, flags))


def report(folder: Path, manifest: dict, rows: list[dict]):
    if any((folder/name).is_symlink() for name in ("manifest.json", "metrics.json", "report.md", "failures.md",
                                                   "task_results.csv", "comparison.csv", "task_results.jsonl")):
        raise ValueError("Invalid report destination")
    metrics = analyze(rows, manifest)
    title = f'{manifest["label"]} · {manifest["experiment_id"]}'
    failures = [f"# {title} · Failures", "", "Categories may overlap. Each reproduction isolates a single task."]
    body = [
        "# " + title, "", f'Dataset {manifest["dataset_version"]} · {manifest["checksum"]}',
        f'{len(rows)} of {len(manifest["trial_order"])} planned attempts. Seed {manifest["seed"]}.',
        f'Browser {manifest["browser"]}. Provider {manifest["provider"]}. Python {manifest["python"]}.',
        "Fields, pairs, attributed values and missing information are checked against held-out answer files.",
        "Success uses all attempts. Workflow completion counts SUCCESS only. See metrics.json for pooled and task means.",
        "Durations include failures. Paired latency uses successful, uncensored pairs. Startup warmth is unclassified.",
        "Wilson intervals use unrepeated tasks only. Bootstrap resamples task means. Small groups are descriptive.",
        "Fictional fixtures cannot establish real-world accuracy. Simulated usage and costs are illustrative.",
        "Verification analysis compares candidate claims and published statements within the same executions.",
        "Configuration and profile limits are in manifest.json. See failures.md for unsuccessful attempts.",
        "", "## Reproduce", "", "`" + command(manifest) + "`",
    ]
    if len(manifest["profiles"]) == 1:
        body.append("Only one model is available. Multi-model advantages cannot be assessed.")
    for profile, stats in metrics["profiles"].items():
        body.extend(["", "## " + profile, "", f'{stats["correct"]}/{stats["attempted"]} correct, '
                     f'{stats["workflow_success"]} workflow successes, {stats["false_success"]} false successes.',
                     stats["warning"], "", "| Category | Correct | Attempts | Factual F1 |",
                     "|---|---:|---:|---:|"])
        for category, part in stats["categories"].items():
            body.append(f'| {category} | {part["correct"]} | {part["attempted"]} | {part["micro"]["factual_f1"]} |')
        body.extend(["", "### Measurements", "", "```json",
                     json.dumps({k: v for k, v in stats.items() if k != "categories"}, indent=2), "```"])
    body.extend(["", "## Matched comparisons", "", "```json", json.dumps(metrics["comparisons"], indent=2), "```"])
    for row in rows:
        if row["errors"]:
            failures.extend(["", f'## {row["task_id"]} · {row["profile"]} · trial {row["repetition"]}',
                             f'Expected {row["expected_outcomes"]}, observed {row["status"]}.',
                             f'Failed checks {row["errors"]}. Missing {row["missing"]}.',
                             f'Fixture references {row["evidence_sources"]}. Diagnostics {row["diagnostics"]}.',
                             "", "`" + command(manifest, row) + "`"])
    for filename, text in {
        "manifest.json": json.dumps(manifest, indent=2),
        "task_results.jsonl": "\n".join(json.dumps(row, allow_nan=False) for row in rows),
        "report.md": "\n".join(body), "failures.md": "\n".join(failures),
    }.items():
        (folder/filename).write_text(text + "\n", encoding="utf8")
    write_csv(folder/"task_results.csv", rows, list(rows[0]) if rows else ["task_id"])
    comparisons = metrics["comparisons"]
    write_csv(folder/"comparison.csv", comparisons, list(comparisons[0]) if comparisons else ["baseline", "variant"])
    (folder/"metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf8")
