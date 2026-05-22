# 🔤 Letter Recognition — ML Classification with Decision Tree & KNN

A machine learning project that classifies **handwritten capital letters (A–Z)** from pixel-based image features using two supervised learning models: **Decision Tree** and **K-Nearest Neighbors (KNN)**. Models are tuned via **K-Fold Cross-Validation** and evaluated on held-out test data.

---

## 📌 Project Overview

| Detail | Info |
|---|---|
| **Dataset** | UCI Letter Recognition Dataset |
| **Instances** | 20,000 samples |
| **Features** | 16 numerical pixel/edge attributes |
| **Target** | Capital letter A–Z (26 classes) |
| **Models Used** | Decision Tree, K-Nearest Neighbors |
| **Tuning Method** | 5-Fold Cross-Validation |
| **Language** | Python 3 |

---

## 🧠 Problem Statement

Given a raster scan image of a capital letter, the task is to predict which of the **26 letters (A–Z)** it represents. Each image is encoded into **16 statistical features** (e.g., pixel counts, edge distributions, spatial moments) drawn from **20 different fonts**, each randomly distorted — making this a challenging multi-class classification problem.

---

## 📁 Project Structure

```
Letter_Recognition/
├── Code.ipynb          # Main Jupyter Notebook (full pipeline)
├── letter-recognition.data    # Dataset (20,000 samples, 17 columns)
├── letter-recognition.names   # Dataset documentation & feature descriptions
├── report.pdf                 # Written analysis and findings
├── requirements.txt           # Python dependencies
└── README.md                  # You are here
```

---

## 📊 Dataset Description

The dataset comes from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Letter+Recognition) (David J. Slate, 1991).

Each row represents one letter image encoded as 16 integer features (values 0–15):

| Feature | Description |
|---|---|
| `x-box` | Horizontal position of bounding box |
| `y-box` | Vertical position of bounding box |
| `width` | Width of bounding box |
| `high` | Height of bounding box |
| `onpix` | Total number of "on" pixels |
| `x-bar` | Mean x of on-pixels in box |
| `y-bar` | Mean y of on-pixels in box |
| `x2bar` | Mean x variance |
| `y2bar` | Mean y variance |
| `xybar` | Mean x-y correlation |
| `x2ybr` | Mean of x² × y |
| `xy2br` | Mean of x × y² |
| `x-ege` | Mean edge count (left to right) |
| `xegvy` | Correlation of x-edge with y |
| `y-ege` | Mean edge count (bottom to top) |
| `yegvx` | Correlation of y-edge with x |

**Class Distribution:** Roughly balanced across all 26 letters (~734–813 samples per class).  
**Missing Values:** None.

---

## 🔬 Methodology

### 1. Data Preparation
- Loaded the dataset with named columns
- Checked for missing values, data types, and duplicates
- Removed duplicate rows to ensure data quality

### 2. Data Exploration
- **Feature distributions:** Histogram + KDE plots for each of the 16 features
- **Pairwise analysis:** Top 10 correlated feature pairs (scatter plots)
- **Correlation heatmap:** Full feature correlation matrix

### 3. Model Building & Tuning

**Decision Tree — Hyperparameters tuned:**
- `max_depth`: [5, 10, 15, 20]
- `criterion`: ['gini', 'entropy']
- Best config selected via **5-Fold CV**

**KNN — Hyperparameters tuned:**
- `n_neighbors`: [3, 5, 7]
- `weights`: ['uniform', 'distance']
- `p = 2` (Euclidean distance, fixed)
- Best config selected via **5-Fold CV**

### 4. Evaluation
- 80/20 train-test split (`random_state=42`)
- Metrics: **Accuracy**, **Classification Report** (precision, recall, F1 per class), **Confusion Matrix**

---

## 🚀 How to Run

### Prerequisites
Make sure Python 3 is installed.

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/letter-recognition.git
cd letter-recognition
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Launch the notebook
```bash
jupyter notebook Code.ipynb
```

Run all cells top-to-bottom to reproduce the full pipeline: data loading → exploration → model training → evaluation.

---

## 📦 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
jupyter
```

Install all at once:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

---

## 📈 Results Summary

Both models were evaluated on a held-out 20% test set after hyperparameter tuning:

| Model | Best Parameters | Test Accuracy |
|---|---|---|
| Decision Tree | `max_depth=20`, `criterion='entropy'` | See notebook output |
| KNN | `k=3`, `weights='distance'`, `p=2` | See notebook output |

> Full classification reports (per-class precision, recall, F1) and confusion matrices are available in the notebook and the accompanying `report.pdf`.

---

## 📚 References

- Frey, P. W., & Slate, D. J. (1991). *Letter Recognition Using Holland-style Adaptive Classifiers*. Machine Learning, 6(2).
- [UCI ML Repository — Letter Recognition Dataset](https://archive.ics.uci.edu/ml/datasets/Letter+Recognition)
- Scikit-learn Documentation: [Decision Tree](https://scikit-learn.org/stable/modules/tree.html) | [KNN](https://scikit-learn.org/stable/modules/neighbors.html)

---

## 👤 Author

**Krupa Palani Ashoka**  
Data Science & Machine Learning  
[GitHub](https://github.com/YOUR_USERNAME) • [LinkedIn](https://linkedin.com/in/YOUR_PROFILE)
