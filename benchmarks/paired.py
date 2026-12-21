"""Compare two complete, equally configured development simulations."""

import argparse
import json
from collections import Counter

from .adapters import Blocked
from .dataset import PROFILES, Dataset
from .metrics import summary
from .runner import RESULTS, experiment_path


def load_development(folder, data):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf8"))
    if (manifest["mode"] != "offline" or manifest["filters"]["split"] != "development"
            or manifest["checksum"] != data.checksum or manifest["experiment_id"] != folder.name):
        raise Blocked("Expected a development-only offline experiment on the current dataset.")
    expected = {(t.task_id, p, r) for t in data.tasks if "development" in t.tags
                for p in PROFILES[:3] for r in range(1, manifest["repetitions"] + 1)}
    trials = {}
    for line in (folder / "task_results.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        key = row["task_id"], row["profile"], row["repetition"]
        if key not in expected or key in trials or row["holdout"] or row["price_version"] != manifest["price_version"]:
            raise Blocked("Unexpected or duplicate trial, holdout or incompatible pricing.")
        trials[key] = row
    if trials.keys() != expected or Counter(map(tuple, manifest["trial_order"])) != Counter(expected):
        raise Blocked("Incomplete development comparison.")
    controls = {k: v for k, v in manifest.items() if k not in {"dirty", "experiment_id", "git_revision", "code_checksum"}}
    return controls, trials


def compare(before, after, data):
    controls, old = load_development(before, data)
    current, new = load_development(after, data)
    if before == after or current != controls:
        raise Blocked("Two distinct experiments with matched controls are required.")
    result = {}
    for profile in PROFILES[:3]:
        keys = [k for k in old if k[1] == profile]
        transitions = Counter(("retained" if old[k]["correct"] else "gained") if new[k]["correct"] else
                              ("lost" if old[k]["correct"] else "still_incorrect") for k in keys)
        result[profile] = dict(pairs=len(keys), transitions=dict(transitions))
        for name, trials in (("before", old), ("after", new)):
            rows = [trials[k] for k in keys]
            stats = summary(rows)
            answerable = [r for r in rows if not r["abstention_expected"]]
            result[profile][name] = dict(
                correct=stats["correct"], success=stats["workflow_success"], false_success=stats["false_success"],
                false_success_rate=stats["false_success_rate"], quality=stats["micro"], answerable=len(answerable),
                incorrect_abstentions=sum(r["abstained"] for r in answerable),
                reviews=sum(r["status"] == "HUMAN_REVIEW_REQUIRED" for r in answerable),
                totals=stats["totals"], simulated_subtotal=stats["known_subtotal_usd"], timings=stats["timings"],
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before")
    parser.add_argument("after")
    args = parser.parse_args()
    try:
        print(json.dumps(compare(experiment_path(RESULTS, args.before), experiment_path(RESULTS, args.after),
                                 Dataset()), indent=2))
    except (Blocked, OSError, ValueError, KeyError) as error:
        parser.error(str(error) if isinstance(error, Blocked) else "Invalid or unavailable experiment.")
