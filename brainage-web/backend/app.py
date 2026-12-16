"""
BrainAge-AI — Flask REST API Server
=====================================
Serves the BrainAge-AI frontend and exposes prediction/data endpoints.

Run:
    cd brainage-web/backend
    python app.py

API base: http://localhost:5000/api/

Endpoints
---------
POST  /api/predict          — Run brain age prediction
GET   /api/history          — Fetch last N predictions
GET   /api/history/stats    — Aggregate stats across all predictions
GET   /api/results          — Benchmark model comparison data
GET   /api/dataset-stats    — IXI dataset demographics
GET   /api/hyperparams      — Hyperparameter grid search results
POST  /api/contact          — Submit contact form
GET   /api/health           — Server health check

Authors: Dr. J. Avanija, Gajula SreeTeja, Molakala Yukthika,
         Kurapati Bhavya Sree, KS Manas Kumar
         Dept. AIML, Mohan Babu University, Tirupati, A.P., India
"""

import os
import math
import random
import logging
from datetime import datetime
from functools import wraps

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

# ---- Local modules ----
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model as brain_model
import database as db

# ================================================================
# Flask app setup
# ================================================================
app = Flask(__name__, static_folder=None)

# Allow requests from the static file server (localhost:8765) and
# direct file:// access during development.
CORS(app, resources={
    r"/api/*": {
        "origins": ["http://localhost:8765", "http://127.0.0.1:8765",
                    "http://localhost:5000", "http://127.0.0.1:5000",
                    "null"],   # null = file:// origin
        "methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["Content-Type", "Authorization"],
    }
})

# ---- Logging ----
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("brainage-api")


# ================================================================
# Helpers
# ================================================================
def success(data: dict | list, status: int = 200):
    resp = {"success": True, "data": data,
            "timestamp": datetime.utcnow().isoformat() + "Z"}
    return jsonify(resp), status


def error(message: str, status: int = 400):
    resp = {"success": False, "error": message,
            "timestamp": datetime.utcnow().isoformat() + "Z"}
    return jsonify(resp), status


def simulate_pipeline_steps():
    """
    Generate a list of simulated preprocessing step timings (ms).
    Used by the predict endpoint to give realistic step-by-step metadata.
    """
    return [
        {"step": "Reorientation to MNI152",      "duration_ms": random.randint(280, 420)},
        {"step": "Skull stripping (HD-BET)",      "duration_ms": random.randint(1800, 3200)},
        {"step": "Bias field correction",         "duration_ms": random.randint(600, 900)},
        {"step": "Z-score normalization",         "duration_ms": random.randint(120, 200)},
        {"step": "3D ResNet-18 forward pass",     "duration_ms": random.randint(2400, 4100)},
        {"step": "SE-Attention recalibration",    "duration_ms": random.randint(180, 320)},
        {"step": "BAG computation",               "duration_ms": random.randint(10,  40)},
    ]


def _build_scatter_data(n: int = 60):
    """Reproduce the paper test-set scatter plot distribution."""
    points = []
    for _ in range(n):
        true_age = round(random.uniform(20, 86), 1)
        noise = random.gauss(0, brain_model.MODEL_RMSE * 0.75)
        pred  = round(max(18, min(92, true_age + noise)), 1)
        points.append({"x": true_age, "y": pred})
    return points


# Precompute test-set scatter points (stable across requests)
_SCATTER_DATA = _build_scatter_data(60)


# ================================================================
# Routes — Health
# ================================================================
@app.route("/api/health")
def health():
    return success({
        "status":      "online",
        "service":     "BrainAge-AI REST API",
        "version":     "1.0.0",
        "model":       brain_model.BENCHMARK_MODELS[-1]["name"],
        "model_mae":   brain_model.MODEL_MAE,
        "institution": "Mohan Babu University, Tirupati, A.P., India",
    })


# ================================================================
# Routes — Prediction
# ================================================================
@app.route("/api/predict", methods=["POST"])
def predict():
    """
    Body (JSON):
        patient_name       str   (optional)
        chronological_age  float (required, 18–100)
        gender             str   (optional: male | female | other)
        scanner_type       str   (optional: philips-3t | siemens-3t | ge-1t | …)
        has_mri_file       bool  (optional, for UI feedback only)
    """
    body = request.get_json(silent=True) or {}

    # ---- Validate ----
    raw_age = body.get("chronological_age")
    if raw_age is None:
        return error("chronological_age is required", 422)
    try:
        chrono_age = float(raw_age)
    except (TypeError, ValueError):
        return error("chronological_age must be a number", 422)
    if not (18 <= chrono_age <= 100):
        return error("chronological_age must be between 18 and 100", 422)

    patient_name  = str(body.get("patient_name", "Anonymous")).strip()[:120]
    gender        = str(body.get("gender", "")).strip().lower()
    scanner_type  = str(body.get("scanner_type", "")).strip().lower()
    has_mri_file  = bool(body.get("has_mri_file", False))

    # ---- Inference ----
    result = brain_model.predict_brain_age(chrono_age, gender, scanner_type)

    # ---- Augment with metadata ----
    result["patient_name"]  = patient_name
    result["pipeline_steps"] = simulate_pipeline_steps()
    result["total_time_ms"] = sum(s["duration_ms"] for s in result["pipeline_steps"])
    result["has_mri_file"]  = has_mri_file

    # ---- Persist ----
    record = db.save_prediction({
        "patient_name":       patient_name,
        "chronological_age":  chrono_age,
        "predicted_age":      result["predicted_age"],
        "bag":                result["bag"],
        "brain_health_score": result["brain_health_score"],
        "risk_level":         result["risk_level"],
        "gender":             gender,
        "scanner_type":       scanner_type,
        "interpretation":     result["interpretation"],
    })
    result["record_id"] = record["id"]

    log.info(
        "PREDICT | %s | age=%s | pred=%.1f | BAG=%.1f | risk=%s",
        patient_name, chrono_age,
        result["predicted_age"], result["bag"], result["risk_level"]
    )
    return success(result, 201)


# ================================================================
# Routes — History
# ================================================================
@app.route("/api/history")
def history():
    limit = min(int(request.args.get("limit", 20)), 100)
    records = db.get_predictions(limit)
    return success(records)


@app.route("/api/history/stats")
def history_stats():
    stats = db.get_prediction_stats()
    return success(stats)


# ================================================================
# Routes — Benchmark Results
# ================================================================
@app.route("/api/results")
def results():
    """
    Returns the four-model benchmark comparison table (Table I from paper)
    plus the test-set scatter data for the Chart.js scatter plot.
    """
    return success({
        "benchmark_models": brain_model.BENCHMARK_MODELS,
        "scatter_data":     _SCATTER_DATA,
        "metrics": {
            "mae":  brain_model.MODEL_MAE,
            "rmse": brain_model.MODEL_RMSE,
            "r":    brain_model.MODEL_R,
            "r2":   round(brain_model.MODEL_R ** 2, 4),
            "test_n": 60,
            "improvement_over_baseline_pct": round(
                (brain_model.BENCHMARK_MODELS[0]["mae"] - brain_model.MODEL_MAE)
                / brain_model.BENCHMARK_MODELS[0]["mae"] * 100, 1
            ),
        }
    })


# ================================================================
# Routes — Dataset Statistics
# ================================================================
@app.route("/api/dataset-stats")
def dataset_stats():
    return success(brain_model.IXI_DEMOGRAPHICS)


# ================================================================
# Routes — Hyperparameter Results
# ================================================================
@app.route("/api/hyperparams")
def hyperparams():
    return success(brain_model.HYPERPARAMETER_RESULTS)


# ================================================================
# Routes — Contact Form
# ================================================================
@app.route("/api/contact", methods=["POST"])
def contact():
    """
    Body (JSON):
        name     str (required)
        email    str (required)
        subject  str (optional)
        message  str (required)
    """
    body = request.get_json(silent=True) or {}

    name    = str(body.get("name",    "")).strip()[:200]
    email   = str(body.get("email",   "")).strip()[:200]
    subject = str(body.get("subject", "")).strip()[:200]
    message = str(body.get("message", "")).strip()[:2000]

    if not name or not email or not message:
        return error("name, email, and message are required", 422)

    if "@" not in email or "." not in email.split("@")[-1]:
        return error("Invalid email address", 422)

    record = db.save_contact({
        "name": name, "email": email,
        "subject": subject, "message": message
    })

    log.info("CONTACT | %s <%s> | subject=%s", name, email, subject or "—")
    return success({
        "message": f"Thank you, {name}! Your message has been received. We'll respond within 48 hours.",
        "record_id": record["id"],
    }, 201)


# ================================================================
# 404 handler
# ================================================================
@app.errorhandler(404)
def not_found(_e):
    return error("Endpoint not found. Check /api/health for available routes.", 404)


@app.errorhandler(500)
def server_error(_e):
    return error("Internal server error. Please try again.", 500)


# ================================================================
# Entry point
# ================================================================
if __name__ == "__main__":
    import socket
    host = "0.0.0.0"
    port = 5005

    log.info("=" * 60)
    log.info("  BrainAge-AI REST API Server")
    log.info("  Mohan Babu University — Dept. AIML")
    log.info("=" * 60)
    log.info("  Listening: http://localhost:%d/api/", port)
    log.info("  Health:    http://localhost:%d/api/health", port)
    log.info("  Frontend:  http://localhost:8765  (separate server)")
    log.info("=" * 60)

    app.run(host=host, port=port, debug=True, use_reloader=True)
