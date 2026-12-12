<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:200122,50:6f0000,100:cb2d3e&height=230&section=header&text=Graph%20Fraud%20Detection&fontSize=50&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Spot%20fraud%20through%20graph%20relationships&descAlignY=60&descSize=18" alt="Graph Fraud Detection banner" />
</p>

<p align="center">
  <a href="https://github.com/divy-techie-cmd">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=FF4B4B&center=true&vCenter=true&width=750&lines=Graph-based+fraud+detection;Hand-made+graph+features+%2B+classical+ML;Compare+4+models+with+cross-validation;Interactive+Streamlit+dashboard" alt="Typing animation" />
  </a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="MIT License" />
</p>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=12,6,2&height=3" alt="divider" />
</p>

## 📌 Table of Contents

1. [Overview](#-overview)
2. [Problem Statement](#-problem-statement)
3. [Why Graphs Help Find Fraud](#-why-graphs-help-find-fraud)
4. [Dataset](#-dataset)
5. [Feature Engineering](#-feature-engineering)
6. [Pipeline Architecture](#-pipeline-architecture)
7. [Models and Selection](#-models-and-selection)
8. [Dashboard](#-dashboard)
9. [Project Structure](#-project-structure)
10. [Getting Started](#-getting-started)
11. [Outputs](#-outputs)
12. [Module Guide](#-module-guide)
13. [Customization](#-customization)
14. [Limitations](#-limitations)
15. [Future Improvements](#-future-improvements)
16. [Tech Stack](#-tech-stack)
17. [Author](#-author)
18. [License](#-license)

---

## 🚀 Overview

Fraudsters rarely act alone. Accounts, devices and transactions are linked, and fraud often shows up in **who an account is connected to** rather than in its own details.

This project captures that idea in a simple way. It uses **hand-made graph features** (such as how many neighbors are fraudulent and how tightly connected an account is) together with **classical machine learning models**.

It generates **2,000 synthetic records**, engineers two relationship features, compares **four classifiers**, selects the best by **3-fold cross-validated ROC-AUC**, and reports scores on a **held-out test set**. A **Streamlit dashboard** lets you enter an account's graph features and get a fraud prediction.

> **Important:** No graph neural network is trained here. The data is synthetic, so scores show how well the models recover simulated patterns, **not real-world performance**.

---

## 🎯 Problem Statement

> Given an account's position in a relationship graph, predict whether it is **fraudulent** (`1`) or **legitimate** (`0`).

This is a **binary classification** task.

---

## 🕸️ Why Graphs Help Find Fraud

```mermaid
graph LR
    A((Fraud)) --- B((Account))
    A --- C((Account))
    B --- C
    B --- D((Account))
    C --- E((Fraud))
    D --- F((Account))
    style A fill:#cb2d3e,color:#fff
    style E fill:#cb2d3e,color:#fff
    style B fill:#f7931e,color:#fff
    style C fill:#f7931e,color:#fff
```

| Graph signal | What it tells you |
|---|---|
| **Degree** | How many connections an account has |
| **Fraud neighbors** | How many of those connections are already known fraud |
| **Clustering coefficient** | How tightly an account's neighbors are linked to each other, which can hint at coordinated groups |
| **PageRank score** | How central or influential the account is in the network |

---

## 📊 Dataset

Created by `src/generate_data.py` and saved to `data/`.

| Column | Type | Description |
|---|---|---|
| `degree` | int | Number of connections |
| `fraud_neighbors` | int | Number of connected accounts flagged as fraud |
| `clustering_coef` | float | Local clustering coefficient |
| `pagerank_score` | float | PageRank centrality score |
| `is_fraud` | int (0/1) | **Target.** 1 means fraud |

- **Rows:** 2,000
- **Task:** Binary classification
- **Origin:** Simulated, with fraud patterns built in so the models have something to learn

---

## 🛠️ Feature Engineering

Two features are added in `src/model.py`:

| Feature | Formula | Intuition |
|---|---|---|
| `fraud_neighbor_ratio` | `fraud_neighbors / degree` | The share of connections that are fraud matters more than the raw count |
| `weighted_cluster` | `clustering_coef * degree` | A tight cluster means more when the account has many connections |

---

## 🏗️ Pipeline Architecture

```mermaid
flowchart LR
    A[generate_data.py<br/>Synthetic data] --> B[data_loader.py<br/>Load CSV]
    B --> C[model.py<br/>Feature engineering]
    C --> D[Train/test split]
    D --> E[3-fold CV on<br/>4 models]
    E --> F{Best ROC-AUC}
    F --> G[Held-out test<br/>evaluation]
    G --> H[(outputs/<br/>leaderboard, CSV,<br/>charts, model)]
    H --> I[app.py<br/>Streamlit dashboard]
```

1. **Generate** the synthetic dataset.
2. **Load** it into a DataFrame.
3. **Engineer** the two relationship features.
4. **Split** into training and held-out test sets.
5. **Cross-validate** each model on the training data only.
6. **Select** the model with the highest mean ROC-AUC.
7. **Evaluate** the winner once on the test set.
8. **Save** the artifacts and serve them in the dashboard.

---

## 🤖 Models and Selection

| Model | Why it is included |
|---|---|
| **Logistic Regression** | Simple, fast, interpretable baseline |
| **Random Forest** | Strong tree ensemble using bagging |
| **Extra Trees** | Randomized trees, often faster and less variable |
| **Gradient Boosting** | Sequential boosting that corrects earlier errors |

**Selection rule:** the best **3-fold cross-validated ROC-AUC** on the training set wins. The test set is kept for the final report only, so the model is not chosen using test data.

---

## 📈 Dashboard

Launch it with `streamlit run app.py`.

| Section | What you get |
|---|---|
| **Key metrics** | Headline numbers for the best model |
| **Prediction form** | Enter the graph features and get a fraud or legitimate prediction |
| **Analytics charts** | Distributions and relationships in the data |
| **Model comparison** | The leaderboard of all four models |
| **Download** | Results list as a CSV |

---

## 📁 Project Structure

```
Graph-Fraud-Detection/
├── README.md
├── app.py                  # Streamlit dashboard
├── main.py                 # Train, compare, save outputs
├── requirements.txt
├── LICENSE
├── .gitignore
├── outputs/.gitkeep        # Leaderboard, results CSV, charts, model land here
└── src/
    ├── __init__.py
    ├── generate_data.py    # Creates the synthetic dataset in data/
    ├── data_loader.py      # Loads the dataset
    └── model.py            # Features, training, selection, prediction
```

---

## ⚡ Getting Started

**Requirements:** Python 3.10 or newer.

```bash
# 1. Clone the repository
git clone https://github.com/divy-techie-cmd/Graph-Fraud-Detection.git
cd Graph-Fraud-Detection

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate the synthetic dataset
python -m src.generate_data

# 5. Train, compare and save outputs
python main.py

# 6. Launch the dashboard
streamlit run app.py
```

---

## 📦 Outputs

Running `python main.py` writes these to `outputs/`:

| Artifact | Purpose |
|---|---|
| Leaderboard | Cross-validated and test scores for every model |
| Results CSV | Per-record results, also downloadable from the dashboard |
| Charts | Visual summaries of the data and model performance |
| Best model | The saved model (via `joblib`) used for predictions |

---

## 🧩 Module Guide

<details>
<summary><b>src/generate_data.py</b></summary>

Builds 2,000 synthetic records with fraud patterns and saves them under `data/`. Run with `python -m src.generate_data`.
</details>

<details>
<summary><b>src/data_loader.py</b></summary>

Loads the generated dataset into a pandas DataFrame.
</details>

<details>
<summary><b>src/model.py</b></summary>

Adds the engineered features, defines the four candidate models, runs the cross-validated comparison, picks the best, and exposes a prediction function for the dashboard.
</details>

<details>
<summary><b>main.py</b></summary>

Runs training, evaluates on the held-out test set, then saves the leaderboard, results CSV, charts and best model.
</details>

<details>
<summary><b>app.py</b></summary>

The Streamlit dashboard: key metrics, prediction form, analytics charts, model comparison and CSV download.
</details>

---

## 🎛️ Customization

- **Change dataset size or fraud patterns:** edit `src/generate_data.py`, then rerun the pipeline.
- **Add a model:** add it to the candidate models in `src/model.py`.
- **Add a feature:** add the column in the feature engineering step in `src/model.py`.
- **Change the selection metric:** swap the scoring metric in the cross-validation step.

---

## ⚠️ Limitations

- The data is **simulated**, so results do not reflect real fraud.
- **No graph neural network** is used. Graph features are hand-made summaries.
- Predictions are batch only, with no live transaction scoring.
- High scores on synthetic data mostly show that the built-in patterns are learnable.

---

## 🔮 Future Improvements

- [ ] Build features from a real graph with NetworkX
- [ ] Train a graph neural network (for example GraphSAGE or GCN)
- [ ] Add SHAP-based explanations
- [ ] Handle class imbalance explicitly
- [ ] Add a graph visualization to the dashboard

---

## 🧰 Tech Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="pandas" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />
  <img src="https://img.shields.io/badge/joblib-555555?style=flat-square" alt="joblib" />
</p>

---

## 👤 Author

**Divytosh Upadhyay**

[![GitHub](https://img.shields.io/badge/GitHub-divy--techie--cmd-181717?style=for-the-badge&logo=github)](https://github.com/divy-techie-cmd)

---

## 📄 License

Released under the **MIT License**. See [LICENSE](LICENSE) for details.

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:cb2d3e,100:200122&height=100&section=footer" alt="footer wave" />
</p>

<p align="center"><i>If this project helped you, consider giving it a ⭐</i></p>
