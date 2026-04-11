"""
Model Training Module
Trains a Random Forest classifier to predict the best sorting algorithm.
"""

import os
import joblib
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.preprocessing import LabelEncoder

from src.feature_engineering.features import FEATURE_NAMES


def train_model(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    n_estimators: int = 200,
) -> Tuple[RandomForestClassifier, LabelEncoder, Dict[str, Any]]:
    """
    Train a Random Forest classifier.

    Args:
        df: Dataset with feature columns and 'best_algorithm' label.
        test_size: Fraction held out for testing.
        random_state: Seed for reproducibility.
        n_estimators: Number of trees.

    Returns:
        (model, label_encoder, metrics_dict)
    """
    X = df[FEATURE_NAMES].values
    y = df["best_algorithm"].values

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=None,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # Evaluate
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    cv_scores = cross_val_score(clf, X, y_encoded, cv=5, scoring="accuracy")

    report = classification_report(
        y_test, y_pred, target_names=le.classes_, output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred)

    feature_importance = dict(zip(FEATURE_NAMES, clf.feature_importances_))

    metrics = {
        "accuracy": accuracy,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "classification_report": report,
        "confusion_matrix": cm,
        "feature_importance": feature_importance,
        "classes": list(le.classes_),
    }

    print(f"\n{'='*50}")
    print(f"  Model Accuracy:  {accuracy:.4f}")
    print(f"  CV Accuracy:     {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"{'='*50}\n")

    return clf, le, metrics


def evaluate_model(
    model: RandomForestClassifier,
    le: LabelEncoder,
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """Evaluate the model on a full dataframe."""
    X = df[FEATURE_NAMES].values
    y = le.transform(df["best_algorithm"].values)
    y_pred = model.predict(X)
    accuracy = accuracy_score(y, y_pred)
    cm = confusion_matrix(y, y_pred)
    return {"accuracy": accuracy, "confusion_matrix": cm}


def save_model(
    model: RandomForestClassifier,
    le: LabelEncoder,
    model_path: str = "models/smart_sorter_model.pkl",
    encoder_path: str = "models/label_encoder.pkl",
) -> None:
    """Persist the trained model and label encoder."""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(le, encoder_path)
    print(f"Model saved  → {model_path}")
    print(f"Encoder saved → {encoder_path}")


def load_model(
    model_path: str = "models/smart_sorter_model.pkl",
    encoder_path: str = "models/label_encoder.pkl",
) -> Tuple[RandomForestClassifier, LabelEncoder]:
    """Load a previously trained model and encoder."""
    model = joblib.load(model_path)
    le = joblib.load(encoder_path)
    return model, le
