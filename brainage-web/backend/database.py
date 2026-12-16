"""
BrainAge-AI — JSON Database Layer
===================================
Handles persistent storage of predictions and contact messages
using a flat JSON file (no external DB dependency needed for demo).

In production, replace with PostgreSQL / SQLite / MongoDB.
"""

import json
import os
import uuid
from datetime import datetime, timezone

# ---- File paths ----
_BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_BASE, "data")
PREDICTIONS_FILE = os.path.join(DATA_DIR, "predictions.json")
CONTACTS_FILE    = os.path.join(DATA_DIR, "contacts.json")

os.makedirs(DATA_DIR, exist_ok=True)


# ---- Generic helpers ----
def _load(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _save(path: str, data: list) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---- Predictions ----
def save_prediction(data: dict) -> dict:
    """
    Persist a prediction result.
    Adds: id, timestamp.
    Returns the record with those fields added.
    """
    records = _load(PREDICTIONS_FILE)
    record = {
        "id":        str(uuid.uuid4()),
        "timestamp": _now_iso(),
        **data,
    }
    records.insert(0, record)               # newest first
    records = records[:200]                 # keep last 200
    _save(PREDICTIONS_FILE, records)
    return record


def get_predictions(limit: int = 50) -> list:
    """Return the most recent `limit` predictions."""
    return _load(PREDICTIONS_FILE)[:limit]


def get_prediction_stats() -> dict:
    """Aggregate stats across all stored predictions."""
    records = _load(PREDICTIONS_FILE)
    if not records:
        return {"count": 0}

    bags = [r["bag"] for r in records if "bag" in r]
    ages = [r["chronological_age"] for r in records if "chronological_age" in r]
    scores = [r["brain_health_score"] for r in records if "brain_health_score" in r]

    def _mean(lst): return round(sum(lst) / len(lst), 2) if lst else None
    def _std(lst):
        if len(lst) < 2: return None
        m = sum(lst) / len(lst)
        return round((sum((x - m) ** 2 for x in lst) / (len(lst) - 1)) ** 0.5, 2)

    risk_counts = {"low": 0, "moderate": 0, "elevated": 0}
    for r in records:
        level = r.get("risk_level", "low")
        risk_counts[level] = risk_counts.get(level, 0) + 1

    return {
        "count":          len(records),
        "mean_bag":       _mean(bags),
        "std_bag":        _std(bags),
        "mean_age":       _mean(ages),
        "mean_score":     _mean(scores),
        "risk_counts":    risk_counts,
    }


# ---- Contacts ----
def save_contact(data: dict) -> dict:
    """Persist a contact message."""
    records = _load(CONTACTS_FILE)
    record = {
        "id":        str(uuid.uuid4()),
        "timestamp": _now_iso(),
        **data,
    }
    records.insert(0, record)
    records = records[:500]
    _save(CONTACTS_FILE, records)
    return record
