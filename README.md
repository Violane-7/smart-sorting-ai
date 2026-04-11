# 🧠 Smart Sorting using AI + DAA + DevOps

An intelligent system that uses **Machine Learning** to dynamically select the most efficient sorting algorithm for any given input array, based on its characteristics.

## ✨ Features

- **4 Sorting Algorithms** — Merge Sort, Quick Sort, Insertion Sort, Timsort
- **ML-Based Selection** — Random Forest classifier predicts the optimal algorithm
- **Feature Engineering** — Extracts size, inversions, entropy, std dev, unique ratio, etc.
- **Explainable AI** — Human-readable explanations for every prediction
- **Interactive Dashboard** — Streamlit UI with charts, tables, and real-time analysis
- **Performance Visualization** — Confusion matrix, feature importance, time comparisons

## 📁 Project Structure

```
smart-sorting-ai/
├── app/
│   └── app.py              # Streamlit frontend
├── src/
│   ├── algorithms/          # Sorting algorithm implementations
│   ├── data_generation/     # Array generator (random, sorted, reverse, etc.)
│   ├── dataset/             # Dataset builder (features + benchmarks)
│   ├── feature_engineering/ # Feature extraction module
│   ├── model/               # Random Forest training & persistence
│   └── utils/               # Explainer + visualizer
├── data/
│   ├── raw/
│   └── processed/           # Generated CSV dataset
├── models/                  # Saved model (.pkl) + metrics
├── outputs/
│   ├── graphs/              # Evaluation plots
│   └── reports/
├── train_pipeline.py        # One-command training script
├── requirements.txt
└── README.md
```

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train_pipeline.py
```

This generates the dataset, trains the Random Forest model, and saves all artifacts.

### 3. Launch the app

```bash
streamlit run app/app.py
```

## 🔬 How It Works

1. **Data Generation** — Arrays of various types (random, sorted, reverse, nearly sorted, few unique) and sizes are generated
2. **Feature Extraction** — Each array is characterized by: size, inversion ratio, std deviation, unique element ratio, entropy, nearly-sorted flag, max run length
3. **Benchmarking** — All 4 sorting algorithms are timed on each array
4. **Training** — A Random Forest classifier learns to predict the fastest algorithm from features
5. **Prediction** — Given a new array, features are extracted and the model predicts the best sort
6. **Explanation** — The system explains *why* that algorithm was chosen

## 📊 Tech Stack

- **Python** — Core language
- **Scikit-learn** — Random Forest classifier
- **Streamlit** — Interactive web UI
- **Matplotlib / Seaborn** — Visualizations
- **NumPy / Pandas** — Data processing
- **Joblib** — Model serialization