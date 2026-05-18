"""
Smart Sorting AI — Streamlit Application
=========================================
Interactive frontend that accepts an array, predicts the best sorting algorithm
using a trained ML model, and displays results with explanations and charts.
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd
import streamlit as st

# ── Path setup ──
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

from src.algorithms.sorting import (
    run_all_sorts,
    ALGORITHM_NAMES,
    run_single_sort,
    merge_sort_with_steps,
)
from src.feature_engineering.features import extract_features, FEATURE_NAMES
from src.model.trainer import load_model
from src.utils.explainer import explain_prediction
from src.utils.visualizer import (
    plot_time_comparison,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_bar_array,
)

# ══════════════════════════════════════════════════════════════
# Page configuration
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Smart Sorting AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════
# Custom CSS for premium dark theme
# ══════════════════════════════════════════════════════════════
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Global */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Hero header */
    .hero-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 16px;
        padding: 2.5rem 2rem;
        margin-bottom: 2rem;
        text-align: center;
        position: relative;
        overflow: hidden;
    }
    .hero-header::before {
        content: '';
        position: absolute;
        top: -50%;
        left: -50%;
        width: 200%;
        height: 200%;
        background: radial-gradient(circle at 30% 50%, rgba(99, 102, 241, 0.08) 0%, transparent 50%),
                    radial-gradient(circle at 70% 50%, rgba(244, 63, 94, 0.06) 0%, transparent 50%);
        z-index: 0;
    }
    .hero-header > * { position: relative; z-index: 1; }
    .hero-header h1 {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(135deg, #818cf8, #c084fc, #f472b6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .hero-header p {
        color: #94a3b8;
        font-size: 1.05rem;
        font-weight: 400;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(145deg, #1e293b, #0f172a);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(99, 102, 241, 0.15);
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #22d3ee, #818cf8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-label {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.25rem;
    }

    /* Result highlight */
    .result-box {
        background: linear-gradient(145deg, #1e293b, #0f172a);
        border: 1px solid #6366f1;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .result-box.winner {
        border-color: #22d3ee;
        box-shadow: 0 0 20px rgba(34, 211, 238, 0.1);
    }

    /* Table styling */
    .styled-table {
        width: 100%;
        border-collapse: separate;
        border-spacing: 0;
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid #334155;
    }
    .styled-table thead th {
        background: #1e293b;
        color: #e2e8f0;
        font-weight: 600;
        padding: 12px 16px;
        text-align: left;
        font-size: 0.9rem;
    }
    .styled-table tbody td {
        padding: 10px 16px;
        border-top: 1px solid #1e293b;
        color: #cbd5e1;
        font-size: 0.9rem;
    }
    .styled-table tbody tr:nth-child(even) { background: rgba(30, 41, 59, 0.3); }
    .styled-table tbody tr:hover { background: rgba(99, 102, 241, 0.08); }
    .styled-table .winner-row {
        background: rgba(34, 211, 238, 0.08) !important;
        font-weight: 600;
    }

    /* Badge */
    .algo-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-cyan { background: rgba(34, 211, 238, 0.15); color: #22d3ee; }
    .badge-green { background: rgba(16, 185, 129, 0.15); color: #10b981; }
    .badge-rose { background: rgba(244, 63, 94, 0.15); color: #f43f5e; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a, #1e1b4b) !important;
    }

    /* Expander */
    .streamlit-expanderHeader {
        font-weight: 600 !important;
        color: #e2e8f0 !important;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# Load model & metrics
# ══════════════════════════════════════════════════════════════
@st.cache_resource
def load_artifacts():
    model_path = os.path.join(PROJECT_ROOT, "models", "smart_sorter_model.pkl")
    encoder_path = os.path.join(PROJECT_ROOT, "models", "label_encoder.pkl")
    metrics_path = os.path.join(PROJECT_ROOT, "models", "metrics.json")

    if not os.path.exists(model_path):
        return None, None, None

    model, le = load_model(model_path=model_path, encoder_path=encoder_path)

    metrics = None
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            metrics = json.load(f)

    return model, le, metrics


model, le, saved_metrics = load_artifacts()


# ══════════════════════════════════════════════════════════════
# Hero header
# ══════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero-header">
    <h1>🧠 Smart Sorting AI</h1>
    <p>ML-powered algorithm selection — finds the optimal sort for your data in real time</p>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# Sidebar — model info & metrics
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 📊 Model Dashboard")

    if model is None:
        st.error("⚠️ No trained model found. Run `python train_pipeline.py` first.")
        st.stop()

    if saved_metrics:
        acc = saved_metrics["accuracy"]
        cv = saved_metrics["cv_mean"]
        cv_std = saved_metrics["cv_std"]

        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{acc:.1%}</div>
            <div class="metric-label">Test Accuracy</div>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("")
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{cv:.1%}</div>
            <div class="metric-label">CV Accuracy (±{cv_std:.2%})</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### ⚙️ Model Info")
    st.markdown(f"- **Algorithm**: Random Forest")
    st.markdown(f"- **Estimators**: 200")
    st.markdown(f"- **Features**: {len(FEATURE_NAMES)}")
    if saved_metrics:
        st.markdown(f"- **Classes**: {', '.join(saved_metrics['classes'])}")

    st.markdown("---")
    st.markdown("### 📈 Evaluation Plots")

    if saved_metrics:
        # Confusion Matrix
        with st.expander("Confusion Matrix", expanded=False):
            cm = np.array(saved_metrics["confusion_matrix"])
            fig_cm = plot_confusion_matrix(cm, saved_metrics["classes"])
            st.pyplot(fig_cm)

        # Feature Importance
        with st.expander("Feature Importance", expanded=False):
            fig_fi = plot_feature_importance(saved_metrics["feature_importance"])
            st.pyplot(fig_fi)


# ══════════════════════════════════════════════════════════════
# Main area — input & prediction
# ══════════════════════════════════════════════════════════════
col_input, col_spacer, col_quick = st.columns([3, 0.2, 1.5])

with col_input:
    st.markdown("### 🔢 Enter Your Array")
    array_input = st.text_area(
        "Paste comma-separated integers",
        value="45, 12, 89, 3, 67, 23, 1, 90, 34, 56, 78, 11, 44, 99, 2",
        height=100,
        help="Example: 5, 3, 8, 1, 9, 2",
    )

with col_quick:
    st.markdown("### ⚡ Quick Fill")
    quick_size = st.selectbox("Size", [20, 50, 100, 500, 1000], index=1)
    quick_type = st.selectbox(
        "Type",
        [
            "Random",
            "Sorted",
            "Reverse Sorted",
            "Nearly Sorted",
            "Few Unique",
            "Hybrid Example",
        ],
    )
    if st.button("Generate", use_container_width=True):
        import random
        if quick_type == "Random":
            arr = [random.randint(0, quick_size * 10) for _ in range(quick_size)]
        elif quick_type == "Sorted":
            arr = list(range(quick_size))
        elif quick_type == "Reverse Sorted":
            arr = list(range(quick_size, 0, -1))
        elif quick_type == "Nearly Sorted":
            arr = list(range(quick_size))
            for _ in range(max(1, quick_size // 20)):
                i, j = random.sample(range(quick_size), 2)
                arr[i], arr[j] = arr[j], arr[i]
        elif quick_type == "Hybrid Example":
            arr = [13, 3, 10, 7, 2, 9, 1, 8, 4, 6, 5, 11, 0, 12, 14, 15]
        else:  # Few Unique
            vals = [random.randint(0, quick_size) for _ in range(max(2, int(quick_size**0.5)))]
            arr = [random.choice(vals) for _ in range(quick_size)]
        array_input = ", ".join(map(str, arr))
        st.session_state["array_text"] = array_input
        st.rerun()

# Use session state for generated arrays
if "array_text" in st.session_state:
    array_input = st.session_state.pop("array_text")

st.markdown("")
show_hybrid_demo = st.checkbox(
    "Enable Merge→Quick hybrid optimization",
    value=False,
    help="Use Merge Sort for large partitions and switch to Quick Sort on small partitions when it is more efficient.",
)
run_button = st.button("🚀  Analyze & Sort", type="primary", use_container_width=True)

if run_button:
    # ── Parse input ──
    try:
        arr = [int(x.strip()) for x in array_input.split(",") if x.strip()]
        if len(arr) < 2:
            st.error("Please enter at least 2 numbers.")
            st.stop()
    except ValueError:
        st.error("Invalid input — please enter comma-separated integers only.")
        st.stop()

    with st.spinner("⏳ Running all sorting algorithms & ML prediction..."):
        # ── Extract features ──
        features = extract_features(arr)

        # ── ML prediction ──
        feature_vec = np.array([[features[f] for f in FEATURE_NAMES]])
        predicted_label = model.predict(feature_vec)[0]
        predicted_algo = le.inverse_transform([predicted_label])[0]

        # ── Run all sorts ──
        results = run_all_sorts(arr)
        times = {name: results[name][1] for name in ALGORITHM_NAMES}
        sorted_array = results[predicted_algo][0]

        # ── Actual best (ground truth) ──
        actual_best = min(ALGORITHM_NAMES, key=lambda n: times[n])

    # ══════════════════════════════════════════════════════════
    # Results display
    # ══════════════════════════════════════════════════════════
    st.markdown("---")

    # ── Top metrics row ──
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">🧠</div>
            <div class="metric-label">ML Pick</div>
            <div style="color:#22d3ee; font-weight:700; font-size:1.1rem; margin-top:4px;">
                {predicted_algo.replace('_', ' ').title()}
            </div>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{times[predicted_algo]*1000:.3f}</div>
            <div class="metric-label">ML Pick Time (ms)</div>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        worst_time = max(times.values())
        if worst_time > 0:
            improvement = ((worst_time - times[predicted_algo]) / worst_time) * 100
        else:
            improvement = 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{improvement:.1f}%</div>
            <div class="metric-label">Faster than Worst</div>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        match_icon = "✅" if predicted_algo == actual_best else "⚠️"
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{match_icon}</div>
            <div class="metric-label">Matches Actual Best</div>
            <div style="color:#94a3b8; font-size:0.85rem; margin-top:4px;">
                Actual: {actual_best.replace('_', ' ').title()}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # ── Two-column layout: table + chart ──
    col_table, col_chart = st.columns([1, 1])

    with col_table:
        st.markdown("#### 📋 Performance Breakdown")

        # Build HTML table
        rows_html = ""
        sorted_algos = sorted(ALGORITHM_NAMES, key=lambda n: times[n])
        for algo in sorted_algos:
            t = times[algo]
            pct = ((t - times[sorted_algos[0]]) / times[sorted_algos[0]] * 100) if times[sorted_algos[0]] > 0 else 0
            is_ml = algo == predicted_algo
            is_best = algo == sorted_algos[0]

            row_class = 'winner-row' if is_ml else ''
            badge = ""
            if is_ml:
                badge = '<span class="algo-badge badge-cyan">ML Pick</span> '
            if is_best and not is_ml:
                badge = '<span class="algo-badge badge-green">Fastest</span> '

            rows_html += f"""
            <tr class="{row_class}">
                <td>{badge}{algo.replace('_', ' ').title()}</td>
                <td>{t*1000:.4f} ms</td>
                <td>{f'+{pct:.1f}%' if pct > 0 else 'Baseline'}</td>
            </tr>
            """

        st.markdown(f"""
        <table class="styled-table">
            <thead>
                <tr><th>Algorithm</th><th>Time</th><th>vs Fastest</th></tr>
            </thead>
            <tbody>{rows_html}</tbody>
        </table>
        """, unsafe_allow_html=True)

    with col_chart:
        st.markdown("#### 📊 Time Comparison")
        fig_time = plot_time_comparison(times, predicted_algo=predicted_algo)
        st.pyplot(fig_time)

    st.markdown("")

    # ── Explanation ──
    st.markdown("#### 🧠 Why This Algorithm?")
    explanation = explain_prediction(features, predicted_algo, times)
    st.markdown(f"""
    <div class="result-box winner">
        {explanation.replace(chr(10), '<br>')}
    </div>
    """, unsafe_allow_html=True)

    # ── Features extracted ──
    with st.expander("🔍 Extracted Features", expanded=False):
        feat_df = pd.DataFrame([features])
        feat_df.columns = [c.replace("_", " ").title() for c in feat_df.columns]
        st.dataframe(feat_df, use_container_width=True)

    # ── Sorted array ──
    with st.expander("📦 Sorted Array", expanded=False):
        display_arr = sorted_array
        if len(display_arr) > 200:
            st.markdown(f"*Showing first 200 of {len(display_arr)} elements*")
            display_arr = display_arr[:200]
        st.code(", ".join(map(str, display_arr)), language=None)

    # ── Merge sort step-by-step visualization ──
    with st.expander("🔄 Merge Sort Step-by-Step Visualization", expanded=False):
        if len(arr) > 80:
            st.warning(
                "Visualization is best for arrays with 80 or fewer elements."
                " Use a smaller array for a cleaner step-by-step view."
            )

        threshold = 6 if show_hybrid_demo else 0
        sorted_merge, merge_steps = merge_sort_with_steps(arr, threshold)

        if show_hybrid_demo:
            st.markdown("**Algorithm:** `Merge Sort` with `Quick Sort` optimization on small partitions")
        else:
            st.markdown("**Algorithm:** `Merge Sort` only")

        st.markdown(f"**Total operations recorded:** {len(merge_steps)}")
        st.markdown("**Initial Array**")
        st.pyplot(plot_bar_array(arr, title="Initial Array"))

        step_limit = len(merge_steps)
        if len(merge_steps) > 40:
            st.info(f"Showing first 40 of {len(merge_steps)} steps for readability.")
            step_limit = 40

        for idx, step in enumerate(merge_steps[:step_limit], start=1):
            if step["phase"] == "merge":
                left = step["left"]
                right = step["right"]
                merged = step["merged"]
                st.markdown(
                    f"**Step {idx}: Merge Sort** — merge {left} + {right} → {merged}"
                )
                st.pyplot(plot_bar_array(merged, title=f"Merge Sort Step {idx}"))
            else:
                before = step["before"]
                after = step["after"]
                st.markdown(
                    f"**Step {idx}: Quick Sort** — sort leaf partition {before} → {after}"
                )
                st.pyplot(plot_bar_array(after, title=f"Quick Sort Step {idx}"))

        if len(merge_steps) > step_limit:
            st.markdown(
                f"...and {len(merge_steps) - step_limit} more operations not shown here."
            )

    # ── Input array preview ──
    with st.expander("📥 Original Input", expanded=False):
        preview = arr[:200]
        if len(arr) > 200:
            st.markdown(f"*Showing first 200 of {len(arr)} elements*")
        st.code(", ".join(map(str, preview)), language=None)

# ── Footer ──
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#64748b; font-size:0.85rem;'>"
    "Smart Sorting AI · DAA + Machine Learning · Built with Streamlit"
    "</div>",
    unsafe_allow_html=True,
)
