"""
Feature Engineering Module
Extracts numerical features from arrays for the ML model.
"""

import math
import numpy as np
from typing import List, Dict
from collections import Counter


FEATURE_NAMES = [
    "size",
    "inversions_ratio",
    "std_dev",
    "unique_ratio",
    "entropy",
    "is_nearly_sorted",
    "max_run_length_ratio",
]


def _count_inversions_approx(arr: List[int], sample_limit: int = 5000) -> float:
    """
    Approximate the number of inversions as a ratio (0 = sorted, 1 = reverse).
    Uses sampling for large arrays to keep O(n log n) or better.
    """
    n = len(arr)
    if n <= 1:
        return 0.0

    # For small arrays, compute exactly
    if n <= sample_limit:
        inv = 0
        for i in range(n):
            for j in range(i + 1, n):
                if arr[i] > arr[j]:
                    inv += 1
        max_inv = n * (n - 1) / 2
        return inv / max_inv if max_inv > 0 else 0.0

    # For large arrays, sample pairs
    rng = np.random.default_rng(42)
    num_samples = min(50000, n * (n - 1) // 2)
    inv_count = 0
    for _ in range(num_samples):
        i, j = sorted(rng.choice(n, 2, replace=False))
        if arr[i] > arr[j]:
            inv_count += 1
    return inv_count / num_samples


def _entropy(arr: List[int]) -> float:
    """Shannon entropy of value distribution."""
    n = len(arr)
    if n == 0:
        return 0.0
    counts = Counter(arr)
    probs = [c / n for c in counts.values()]
    return -sum(p * math.log2(p) for p in probs if p > 0)


def _max_run_length_ratio(arr: List[int]) -> float:
    """Longest sorted run as a ratio of total length."""
    n = len(arr)
    if n <= 1:
        return 1.0
    max_run = 1
    current_run = 1
    for i in range(1, n):
        if arr[i] >= arr[i - 1]:
            current_run += 1
            max_run = max(max_run, current_run)
        else:
            current_run = 1
    return max_run / n


def _is_nearly_sorted(arr: List[int], threshold: float = 0.05) -> float:
    """Returns 1.0 if the array is nearly sorted (few displaced elements), else 0.0."""
    n = len(arr)
    if n <= 1:
        return 1.0
    displaced = 0
    sorted_arr = sorted(arr)
    for i in range(n):
        if arr[i] != sorted_arr[i]:
            displaced += 1
    return 1.0 if (displaced / n) <= threshold else 0.0


def extract_features(arr: List[int]) -> Dict[str, float]:
    """
    Extract a feature vector from the input array.

    Returns:
        dict with feature names as keys and float values.
    """
    n = len(arr)
    np_arr = np.array(arr, dtype=float)

    features = {
        "size": float(n),
        "inversions_ratio": _count_inversions_approx(arr),
        "std_dev": float(np.std(np_arr)) if n > 0 else 0.0,
        "unique_ratio": len(set(arr)) / n if n > 0 else 0.0,
        "entropy": _entropy(arr),
        "is_nearly_sorted": _is_nearly_sorted(arr),
        "max_run_length_ratio": _max_run_length_ratio(arr),
    }
    return features
