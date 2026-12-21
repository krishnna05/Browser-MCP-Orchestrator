"""Run with python -m benchmarks.cli. No live inference by default."""

import argparse
import asyncio
import json
import sqlite3
from contextlib import closing
from decimal import Decimal, InvalidOperation
from pathlib import Path

from orchestration.config import ConfigurationError

from .adapters import Blocked
from .dataset import COUNTS, PROFILES, VERSION, Dataset
from .reporting import report
from .runner import MODES, RESULTS, Options, experiment_path, plan, read_rows, run


def money(value):
    try:
        return Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("Expected decimal USD.") from None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["validate", "list", "run", "compare", "report"])
    parser.add_argument("--mode", choices=MODES, default="offline")
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--model-profile", help="Require this configured primary ID for fixed live execution")
    parser.add_argument("--category", choices=COUNTS)
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"])
    parser.add_argument("--split", choices=["all", "development", "holdout"], default="all")
    parser.add_argument("--task-id", action="append", help="Repeat to select an exact ordered set of tasks")
    parser.add_argument("--groq-snapshot", action="store_true",
                        help="Use the dated Groq benchmark prices and strict 4096-token output ceiling")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=RESULTS)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--max-calls", type=int)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--max-usd", type=money)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--authorize-live", action="store_true")
    parser.add_argument("--resume")
    parser.add_argument("--run-id")
    args = vars(parser.parse_args(argv))
    command, key = args.pop("command"), args.pop("run_id")
    if command == "run" and not args["profile"] and args["mode"] != "live_model":
        args["profile"] = "adaptive_sequential"
    if args["task_id"] and len(args["task_id"]) == 1:
        args["task_id"] = args["task_id"][0]
    opts = Options(**args)
    try:
        if command == "validate":
            data = Dataset()
            print(VERSION, len(data.tasks), "tasks", len(data.pages), "sources", data.checksum)
        elif command == "list":
            for task, profile, repeat in plan(Dataset(), opts):
                print(task.task_id, profile, repeat, task.objective)
        elif command == "report":
            folder = experiment_path(opts.output_dir, key or "")
            journal = folder/"trials.db"
            if not journal.is_file() or journal.is_symlink():
                raise Blocked("Experiment unavailable.")
            with closing(sqlite3.connect(journal.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                manifest = json.loads(db.execute("SELECT manifest FROM campaign").fetchone()[0])
                if manifest["experiment_id"] != key or manifest["schema_version"] != 1:
                    raise Blocked("Invalid experiment journal.")
                rows = read_rows(db)
                if len(rows) != len(manifest["trial_order"]) and not (folder/"metrics.json").is_file():
                    raise Blocked("Resume the interrupted campaign before reporting.")
                if not (folder/"metrics.json").is_file():
                    report(folder, manifest, rows)
            print("Reports available for", key)
        else:
            if command == "compare" and (opts.mode == "live_model" or opts.profile):
                raise Blocked("Comparison runs use three simulated profiles. For live pilots use run.")
            print(json.dumps(asyncio.run(run(opts)), default=str))
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Completed trials are retained.")
        return 130
    except (Blocked, ConfigurationError) as exc:
        print(str(exc))
        return 2
    except Exception as exc:
        print("Benchmark stopped safely.", type(exc).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
