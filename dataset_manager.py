"""Dataset manager.

Stores generated tasks in a structured JSON dataset and exports evaluation
results to JSON and CSV. No inter-module imports, so it stays a leaf utility.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from config import EXPORT_DIR, TASK_DIR


def save_tasks(tasks: list, filename: str = "tasks.json") -> Path:
    """Persist validated tasks (objects with a `to_dict`) as JSON."""
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    path = TASK_DIR / filename
    rows = [t.to_dict() if hasattr(t, "to_dict") else t for t in tasks]
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return path


def load_tasks(filename: str = "tasks.json") -> list[dict]:
    path = TASK_DIR / filename
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def export_results(results: dict, filename: str | None = None) -> Path:
    """Write an evaluation to its own file, namespaced by LIVE/DEMO mode.

    Keeping the two modes in separate files is what guarantees a demo run can
    never be mistaken for a real model evaluation in the dashboard or exports.
    """
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    mode_value = results.get("mode")
    if mode_value not in ("LIVE", "DEMO"):
        raise ValueError("Evaluation results must declare mode as LIVE or DEMO.")
    mode = mode_value
    filename = filename or f"evaluation_results_{mode.lower()}.json"
    path = EXPORT_DIR / filename
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def export_csv(rows: list[dict], filename: str = "evaluation_results.csv") -> Path:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = EXPORT_DIR / filename
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def list_evaluations() -> list[dict]:
    """Every stored evaluation, newest first, with its mode made explicit."""
    rows = []
    for path in sorted(EXPORT_DIR.glob("evaluation_results*.json"), key=lambda p: p.stat().st_mtime,
                       reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if "scores" not in data:
            continue
        rows.append({
            "path": path,
            "name": path.name,
            "mode": str(
                data.get("mode")
                or ("DEMO" if "_demo" in path.stem.lower()
                    else "LIVE" if "_live" in path.stem.lower()
                    else "UNKNOWN")
            ).upper(),
            "provider": data.get("provider", ""),
            "model": data.get("model", ""),
            "model_id": data.get("model_id", ""),
            "evaluated_at": data.get("evaluated_at", ""),
            "scores": data["scores"],
            "raw": data,
        })
    return rows


def latest_evaluation(mode: str | None = None) -> dict | None:
    """Newest stored evaluation, optionally restricted to LIVE or DEMO."""
    for row in list_evaluations():
        if mode is None or row["mode"] == mode.upper():
            return row
    return None