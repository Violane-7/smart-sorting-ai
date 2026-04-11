"""
Data Generation Module
Generates arrays of various types and sizes for benchmarking sorting algorithms.
"""

import random
import numpy as np
from enum import Enum
from typing import List, Optional, Tuple


class ArrayType(Enum):
    RANDOM = "random"
    SORTED = "sorted"
    REVERSE_SORTED = "reverse_sorted"
    NEARLY_SORTED = "nearly_sorted"
    FEW_UNIQUE = "few_unique"


def _generate_random(size: int) -> List[int]:
    return [random.randint(0, size * 10) for _ in range(size)]


def _generate_sorted(size: int) -> List[int]:
    return list(range(size))


def _generate_reverse_sorted(size: int) -> List[int]:
    return list(range(size, 0, -1))


def _generate_nearly_sorted(size: int) -> List[int]:
    arr = list(range(size))
    # Swap ~5% of elements
    num_swaps = max(1, size // 20)
    for _ in range(num_swaps):
        i, j = random.sample(range(size), 2)
        arr[i], arr[j] = arr[j], arr[i]
    return arr


def _generate_few_unique(size: int) -> List[int]:
    unique_count = max(2, int(np.sqrt(size)))
    values = [random.randint(0, size * 10) for _ in range(unique_count)]
    return [random.choice(values) for _ in range(size)]


_GENERATORS = {
    ArrayType.RANDOM: _generate_random,
    ArrayType.SORTED: _generate_sorted,
    ArrayType.REVERSE_SORTED: _generate_reverse_sorted,
    ArrayType.NEARLY_SORTED: _generate_nearly_sorted,
    ArrayType.FEW_UNIQUE: _generate_few_unique,
}


def generate_arrays(
    sizes: Optional[List[int]] = None,
    types: Optional[List[ArrayType]] = None,
    repeats: int = 3,
) -> List[Tuple[ArrayType, int, List[int]]]:
    """
    Generate a collection of arrays for benchmarking.

    Returns:
        list of (array_type, size, array) tuples.
    """
    if sizes is None:
        sizes = [50, 100, 500, 1000, 2000, 5000]
    if types is None:
        types = list(ArrayType)

    arrays: List[Tuple[ArrayType, int, List[int]]] = []
    for atype in types:
        for size in sizes:
            for _ in range(repeats):
                arr = _GENERATORS[atype](size)
                arrays.append((atype, size, arr))
    return arrays
