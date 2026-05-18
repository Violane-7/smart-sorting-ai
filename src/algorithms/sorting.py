"""
Sorting Algorithms Module
Implements Merge Sort, Quick Sort, Insertion Sort, and Timsort.
Each function takes a list and returns a sorted copy.

NOTE: All algorithms are implemented in pure Python so benchmarks
reflect algorithmic complexity rather than CPython-vs-C differences.
"""

import time
import copy
import random
from typing import List, Dict, Tuple


# ---------------------------------------------------------------------------
# 1. Merge Sort
# ---------------------------------------------------------------------------
def merge_sort(arr: List[int]) -> List[int]:
    """Classic divide-and-conquer merge sort – O(n log n) worst case."""
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    return _merge(left, right)


def _merge(left: List[int], right: List[int]) -> List[int]:
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result


def merge_sort_with_steps(
    arr: List[int],
    quick_switch_threshold: int = 0,
) -> Tuple[List[int], List[Dict[str, List[int]]]]:
    """Merge sort that records each step and switches to quick sort on small partitions."""
    history: List[Dict[str, List[int]]] = []

    def _merge_sort(subarr: List[int]) -> List[int]:
        if len(subarr) <= 1:
            return subarr

        if quick_switch_threshold and len(subarr) <= quick_switch_threshold:
            sorted_sub = quick_sort(subarr)
            history.append({
                "phase": "quicksort",
                "before": subarr.copy(),
                "after": sorted_sub.copy(),
            })
            return sorted_sub

        mid = len(subarr) // 2
        left = _merge_sort(subarr[:mid])
        right = _merge_sort(subarr[mid:])

        merged: List[int] = []
        i = j = 0
        while i < len(left) and j < len(right):
            if left[i] <= right[j]:
                merged.append(left[i])
                i += 1
            else:
                merged.append(right[j])
                j += 1
        merged.extend(left[i:])
        merged.extend(right[j:])

        history.append({
            "phase": "merge",
            "left": left.copy(),
            "right": right.copy(),
            "merged": merged.copy(),
        })
        return merged

    sorted_arr = _merge_sort(list(arr))
    return sorted_arr, history


# ---------------------------------------------------------------------------
# 2. Quick Sort (Lomuto partition, median-of-three pivot)
# ---------------------------------------------------------------------------
def quick_sort(arr: List[int]) -> List[int]:
    """Quick sort with median-of-three pivot – O(n log n) average."""
    arr = list(arr)  # work on a copy
    _quick_sort_helper(arr, 0, len(arr) - 1)
    return arr


def _quick_sort_helper(arr: List[int], low: int, high: int) -> None:
    if low < high:
        pivot_idx = _partition(arr, low, high)
        _quick_sort_helper(arr, low, pivot_idx - 1)
        _quick_sort_helper(arr, pivot_idx + 1, high)


def _partition(arr: List[int], low: int, high: int) -> int:
    # Median-of-three pivot selection
    mid = (low + high) // 2
    candidates = [(arr[low], low), (arr[mid], mid), (arr[high], high)]
    candidates.sort(key=lambda x: x[0])
    median_val, median_idx = candidates[1]
    arr[median_idx], arr[high] = arr[high], arr[median_idx]

    pivot = arr[high]
    i = low - 1
    for j in range(low, high):
        if arr[j] <= pivot:
            i += 1
            arr[i], arr[j] = arr[j], arr[i]
    arr[i + 1], arr[high] = arr[high], arr[i + 1]
    return i + 1


# ---------------------------------------------------------------------------
# 3. Insertion Sort
# ---------------------------------------------------------------------------
def insertion_sort(arr: List[int]) -> List[int]:
    """Classic insertion sort – O(n²) worst, O(n) on nearly-sorted data."""
    arr = list(arr)  # work on a copy
    for i in range(1, len(arr)):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key
    return arr


# ---------------------------------------------------------------------------
# 4. Timsort (Pure Python implementation)
# ---------------------------------------------------------------------------
MIN_RUN = 32


def _calc_min_run(n: int) -> int:
    """Calculate minimum run size for Timsort."""
    r = 0
    while n >= MIN_RUN:
        r |= n & 1
        n >>= 1
    return n + r


def _tim_insertion_sort(arr: List[int], left: int, right: int) -> None:
    """Insertion sort on a slice [left, right]."""
    for i in range(left + 1, right + 1):
        key = arr[i]
        j = i - 1
        while j >= left and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key


def _tim_merge(arr: List[int], l: int, m: int, r: int) -> None:
    """Merge two sorted runs."""
    left = arr[l:m + 1]
    right = arr[m + 1:r + 1]
    i = j = 0
    k = l
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            arr[k] = left[i]
            i += 1
        else:
            arr[k] = right[j]
            j += 1
        k += 1
    while i < len(left):
        arr[k] = left[i]
        i += 1
        k += 1
    while j < len(right):
        arr[k] = right[j]
        j += 1
        k += 1


def timsort(arr: List[int]) -> List[int]:
    """Pure Python Timsort – hybrid merge/insertion sort.
    Detects natural runs and merges them, using insertion sort for small segments."""
    arr = list(arr)
    n = len(arr)
    if n <= 1:
        return arr

    min_run = _calc_min_run(n)

    # Sort individual runs using insertion sort
    for start in range(0, n, min_run):
        end = min(start + min_run - 1, n - 1)
        _tim_insertion_sort(arr, start, end)

    # Merge runs
    size = min_run
    while size < n:
        for left in range(0, n, 2 * size):
            mid = min(n - 1, left + size - 1)
            right = min(left + 2 * size - 1, n - 1)
            if mid < right:
                _tim_merge(arr, left, mid, right)
        size *= 2

    return arr


# ---------------------------------------------------------------------------
# Registry & runner
# ---------------------------------------------------------------------------
ALGORITHM_NAMES = ["merge_sort", "quick_sort", "insertion_sort", "timsort"]

_ALGORITHM_MAP = {
    "merge_sort": merge_sort,
    "quick_sort": quick_sort,
    "insertion_sort": insertion_sort,
    "timsort": timsort,
}


def run_all_sorts(arr: List[int]) -> Dict[str, Tuple[List[int], float]]:
    """
    Run every sorting algorithm on *arr* and return a dict mapping
    algorithm name → (sorted_array, elapsed_seconds).
    Runs each algorithm 3 times and takes the median for stability.
    """
    results: Dict[str, Tuple[List[int], float]] = {}
    for name, fn in _ALGORITHM_MAP.items():
        timings = []
        sorted_arr = None
        for _ in range(3):
            arr_copy = copy.deepcopy(arr)
            start = time.perf_counter()
            sorted_arr = fn(arr_copy)
            elapsed = time.perf_counter() - start
            timings.append(elapsed)
        median_time = sorted(timings)[1]  # Median of 3
        results[name] = (sorted_arr, median_time)
    return results


def run_single_sort(arr: List[int], algorithm_name: str) -> Tuple[List[int], float]:
    """Run a single sorting algorithm by name and return (sorted_array, time)."""
    fn = _ALGORITHM_MAP[algorithm_name]
    arr_copy = copy.deepcopy(arr)
    start = time.perf_counter()
    sorted_arr = fn(arr_copy)
    elapsed = time.perf_counter() - start
    return sorted_arr, elapsed
