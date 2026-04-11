"""
Dataset Builder Module
Generates training data by running all sorting algorithms on generated arrays,
recording features and execution times.
"""

import os
import pandas as pd
from typing import List, Optional

from src.data_generation.generator import generate_arrays, ArrayType
from src.feature_engineering.features import extract_features, FEATURE_NAMES
from src.algorithms.sorting import run_all_sorts, ALGORITHM_NAMES


def build_dataset(
    sizes: Optional[List[int]] = None,
    types: Optional[List[ArrayType]] = None,
    repeats: int = 3,
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Build the training dataset:
      1. Generate arrays of various types & sizes
      2. Extract features from each
      3. Time every sorting algorithm
      4. Label with the fastest algorithm

    Returns:
        DataFrame with features, timing columns, and 'best_algorithm' label.
    """
    if sizes is None:
        sizes = [50, 100, 200, 500, 1000, 2000, 5000]
    if types is None:
        types = list(ArrayType)

    arrays = generate_arrays(sizes=sizes, types=types, repeats=repeats)
    records = []

    for idx, (atype, size, arr) in enumerate(arrays):
        # Extract features
        feats = extract_features(arr)

        # Run all algorithms & record times
        results = run_all_sorts(arr)
        times = {f"time_{name}": results[name][1] for name in ALGORITHM_NAMES}

        # Determine best algorithm
        best_algo = min(ALGORITHM_NAMES, key=lambda name: times[f"time_{name}"])

        record = {
            "array_type": atype.value,
            **feats,
            **times,
            "best_algorithm": best_algo,
        }
        records.append(record)

        if (idx + 1) % 50 == 0:
            print(f"  Processed {idx + 1}/{len(arrays)} arrays...")

    df = pd.DataFrame(records)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        df.to_csv(save_path, index=False)
        print(f"Dataset saved to {save_path}  ({len(df)} rows)")

    return df
