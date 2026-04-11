#!/usr/bin/env python3
"""
Training Pipeline
Generates dataset, trains model, saves artifacts, and produces evaluation plots.
Run this once before launching the Streamlit app.

Usage:
    python train_pipeline.py
"""

import os
import sys
import json
import numpy as np

# Ensure project root is on the path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.dataset.builder import build_dataset
from src.model.trainer import train_model, save_model
from src.utils.visualizer import (
    plot_confusion_matrix,
    plot_feature_importance,
    fig_to_bytes,
)


def main():
    print("=" * 60)
    print("  🚀  Smart Sorting AI — Training Pipeline")
    print("=" * 60)

    # ── 1. Build dataset ──────────────────────────────────────
    print("\n[1/4] Generating dataset...")
    dataset_path = os.path.join(PROJECT_ROOT, "data", "processed", "dataset.csv")
    df = build_dataset(
        sizes=[10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
        repeats=5,
        save_path=dataset_path,
    )
    print(f"  ✅  Dataset: {len(df)} rows, saved to {dataset_path}")

    # ── 2. Train model ────────────────────────────────────────
    print("\n[2/4] Training Random Forest model...")
    model, le, metrics = train_model(df, n_estimators=200)

    # ── 3. Save model ─────────────────────────────────────────
    print("\n[3/4] Saving model artifacts...")
    model_path = os.path.join(PROJECT_ROOT, "models", "smart_sorter_model.pkl")
    encoder_path = os.path.join(PROJECT_ROOT, "models", "label_encoder.pkl")
    save_model(model, le, model_path=model_path, encoder_path=encoder_path)

    # Save metrics as JSON (for the app)
    metrics_out = {
        "accuracy": metrics["accuracy"],
        "cv_mean": metrics["cv_mean"],
        "cv_std": metrics["cv_std"],
        "classes": metrics["classes"],
        "feature_importance": metrics["feature_importance"],
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
    }
    metrics_path = os.path.join(PROJECT_ROOT, "models", "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics_out, f, indent=2)
    print(f"  ✅  Metrics saved → {metrics_path}")

    # ── 4. Generate evaluation plots ──────────────────────────
    print("\n[4/4] Generating evaluation plots...")
    graphs_dir = os.path.join(PROJECT_ROOT, "outputs", "graphs")
    os.makedirs(graphs_dir, exist_ok=True)

    # Confusion matrix
    cm_fig = plot_confusion_matrix(
        np.array(metrics["confusion_matrix"]),
        metrics["classes"],
    )
    cm_path = os.path.join(graphs_dir, "confusion_matrix.png")
    with open(cm_path, "wb") as f:
        f.write(fig_to_bytes(cm_fig))
    print(f"  ✅  Confusion matrix → {cm_path}")

    # Feature importance
    fi_fig = plot_feature_importance(metrics["feature_importance"])
    fi_path = os.path.join(graphs_dir, "feature_importance.png")
    with open(fi_path, "wb") as f:
        f.write(fig_to_bytes(fi_fig))
    print(f"  ✅  Feature importance → {fi_path}")

    print("\n" + "=" * 60)
    print(f"  🎉  Training complete!  Accuracy: {metrics['accuracy']:.2%}")
    print(f"  📦  Model ready at: {model_path}")
    print(f"  ▶️   Run the app:  streamlit run app/app.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
