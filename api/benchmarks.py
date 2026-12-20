"""Read-only views of completed local reports. Never import the campaign runner."""

import json
import re
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Path as Parameter, Response

from .dependencies import ApiError
from .history import local_only

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
ID = r"^[0-9a-f]{32}$"
Key = Annotated[str, Parameter(pattern=ID)]
router = APIRouter(prefix="/api/v1/benchmarks", tags=["Benchmarks"], dependencies=[Depends(local_only)])
FILES = {"json": ("metrics.json", "application/json"), "markdown": ("report.md", "text/markdown"),
         "csv": ("comparison.csv", "text/csv"), "failures": ("failures.md", "text/markdown")}


def read(key, name):
    file = ROOT / key / name
    try:
        if (not re.fullmatch(ID, key) or file.resolve() != file.absolute() or not file.is_file()
                or file.stat().st_size > 8_000_000 or file.stat().st_nlink != 1):
            raise ValueError
        content = file.read_bytes()
        if name.endswith(".json"):
            data = json.loads(content)
            if not isinstance(data, dict):
                raise ValueError
            return data
        return content
    except (ValueError, OSError, RuntimeError):
        raise ApiError(404, "NO_BENCHMARK", "Benchmark report unavailable.") from None


def overview(key):
    data = read(key, "manifest.json")
    if (data.get("experiment_id") != key or data.get("schema_version") != 1
            or data.get("mode") not in ("offline", "local_browser", "live_model")):
        raise ApiError(404, "NO_BENCHMARK", "Invalid experiment record.")
    return {field: data.get(field) for field in
            ("experiment_id", "mode", "label", "dataset_version", "task_count", "planned", "repetitions", "seed")}


@router.get("")
def experiments() -> list[dict]:
    results = []
    if ROOT.is_dir() and ROOT.resolve() == ROOT.absolute():
        for folder in sorted(ROOT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            if re.fullmatch(ID, folder.name) and (folder / "metrics.json").is_file():
                try:
                    results.append(overview(folder.name))
                except ApiError:
                    continue
    return results


@router.get("/{experiment_id}")
def experiment(experiment_id: Key) -> dict:
    return {**overview(experiment_id), "metrics": read(experiment_id, "metrics.json")}


@router.get("/{experiment_id}/comparison")
def comparison(experiment_id: Key) -> list[dict]:
    return experiment(experiment_id)["metrics"].get("comparisons", [])


@router.get("/{experiment_id}/export")
def export(experiment_id: Key, format: Literal["json", "markdown", "csv", "failures"] = "json") -> Response:
    overview(experiment_id)
    filename, media = FILES[format]
    body = read(experiment_id, filename)
    return Response(json.dumps(body) if format == "json" else body, media_type=media, headers={
        "Content-Disposition": f'attachment; filename="{experiment_id}-{filename}"',
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff",
    })
