"""
Explanation Engine
Generates human-readable summaries explaining why a particular
sorting algorithm was chosen for a given input.
"""

from typing import Dict, List


def explain_prediction(
    features: Dict[str, float],
    predicted_algo: str,
    times: Dict[str, float],
) -> str:
    """
    Generate a natural-language explanation for the predicted algorithm.

    Args:
        features: Extracted feature dict for the input array.
        predicted_algo: Name of the ML-selected algorithm.
        times: Dict mapping algorithm name → execution time (seconds).

    Returns:
        Multi-line human-readable explanation string.
    """
    n = int(features["size"])
    inv_ratio = features["inversions_ratio"]
    std_dev = features["std_dev"]
    unique_ratio = features["unique_ratio"]
    entropy = features["entropy"]
    nearly_sorted = features["is_nearly_sorted"]
    max_run = features["max_run_length_ratio"]

    lines: List[str] = []
    lines.append(f"📊 **Analysis of Input Array** (n = {n})")
    lines.append("")

    # ── Size analysis ──
    if n <= 100:
        lines.append(f"• **Size**: Small ({n} elements) — overhead of advanced algorithms may dominate.")
    elif n <= 1000:
        lines.append(f"• **Size**: Medium ({n} elements) — balanced trade-off between simple and divide-and-conquer sorts.")
    else:
        lines.append(f"• **Size**: Large ({n} elements) — O(n log n) algorithms strongly preferred to avoid quadratic scaling.")

    # ── Sortedness analysis ──
    if nearly_sorted > 0.5:
        lines.append(f"• **Sortedness**: Nearly sorted (inversion ratio = {inv_ratio:.3f}) — adaptive algorithms like Insertion Sort or Timsort excel here.")
    elif inv_ratio < 0.15:
        lines.append(f"• **Sortedness**: Mostly ordered (inversion ratio = {inv_ratio:.3f}) — algorithms that detect existing runs have an advantage.")
    elif inv_ratio > 0.45:
        lines.append(f"• **Sortedness**: Highly disordered (inversion ratio = {inv_ratio:.3f}) — all O(n log n) algorithms perform similarly.")
    else:
        lines.append(f"• **Sortedness**: Partially ordered (inversion ratio = {inv_ratio:.3f}).")

    # ── Run length ──
    if max_run > 0.3:
        lines.append(f"• **Longest sorted run**: {max_run:.1%} of array — Timsort can merge existing runs efficiently.")

    # ── Uniqueness ──
    if unique_ratio < 0.3:
        lines.append(f"• **Unique values**: Only {unique_ratio:.1%} unique — many duplicates may cause Quick Sort's partitioning to degrade.")
    elif unique_ratio > 0.9:
        lines.append(f"• **Unique values**: {unique_ratio:.1%} unique — high diversity, standard algorithms behave as expected.")

    # ── Entropy ──
    if entropy < 3.0:
        lines.append(f"• **Entropy**: Low ({entropy:.2f} bits) — low information content / many repeated patterns.")
    elif entropy > 8.0:
        lines.append(f"• **Entropy**: High ({entropy:.2f} bits) — rich value distribution.")

    lines.append("")

    # ── Algorithm-specific reasoning ──
    algo_reasons = {
        "insertion_sort": (
            "**Insertion Sort** was selected because the data is small or nearly sorted. "
            "Its O(n) best-case performance on nearly-sorted data outweighs its O(n²) worst case here. "
            "The low overhead makes it faster than divide-and-conquer approaches for this input."
        ),
        "merge_sort": (
            "**Merge Sort** was selected for its guaranteed O(n log n) worst-case performance. "
            "With this input's size and disorder level, Merge Sort's stability and predictable performance "
            "make it the most reliable choice, avoiding Quick Sort's O(n²) worst case."
        ),
        "quick_sort": (
            "**Quick Sort** was selected for its excellent average-case O(n log n) performance "
            "with low constant factors. The input's diversity (high unique ratio) ensures good pivot selection, "
            "and its cache-friendly in-place partitioning gives it an edge over Merge Sort."
        ),
        "timsort": (
            "**Timsort** was selected as it combines the best of Merge Sort and Insertion Sort. "
            "It detects and exploits existing sorted runs in the data, achieving near-O(n) performance "
            "on partially sorted inputs while maintaining O(n log n) guarantees."
        ),
    }

    lines.append(f"🧠 **Why {predicted_algo.replace('_', ' ').title()}?**")
    lines.append(algo_reasons.get(predicted_algo, f"{predicted_algo} was predicted as the best algorithm."))
    lines.append("")

    # ── Performance context ──
    best_time = times[predicted_algo]
    worst_algo = max(times, key=times.get)
    worst_time = times[worst_algo]

    if worst_time > 0 and best_time > 0:
        speedup = ((worst_time - best_time) / worst_time) * 100
        lines.append(
            f"⚡ **Performance**: {predicted_algo.replace('_', ' ').title()} was "
            f"**{speedup:.1f}% faster** than the slowest algorithm "
            f"({worst_algo.replace('_', ' ').title()})."
        )

    return "\n".join(lines)
