<div align="center">

# PromoTarget

**Customer repeat purchase prediction and audience ranking**

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![pandas](https://img.shields.io/badge/pandas-343434?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-343434?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![CatBoost](https://img.shields.io/badge/CatBoost-38BDF8?style=flat-square&labelColor=242424)](https://catboost.ai/)
[![Streamlit](https://img.shields.io/badge/Streamlit-343434?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Live Demo](https://img.shields.io/badge/Live_Demo-PromoTarget-38BDF8?style=for-the-badge&logo=streamlit&logoColor=white)](https://promotarget.streamlit.app/)

[Русская версия](README.ru.md) · [Modeling notebook](notebooks/02_modeling.ipynb) · [Quick start](#quick-start) · [Metrics](artifacts/test_metrics.csv)

</div>

---

PromoTarget estimates the probability that an existing retail customer will make at least one paid product purchase in the next 30 days. Customers are ranked by model score to build an audience of a specified size.

The project covers transaction auditing, temporal feature engineering, exploratory analysis, controlled model comparisons and a local Streamlit application with an interactive customer simulator.

## Results

<div align="center">

| ROC-AUC | Average Precision | Precision@20% | Lift@20% |
|:---:|:---:|:---:|:---:|
| **0.7909** | **0.5770** | **55.10%** | **2.48×** |

</div>

On the September–November 2011 test period, CatBoost improved Precision@20% by **12.69 percentage points** over ranking by purchase recency. The top 20% of customers had approximately 2.48 times the buyer concentration of random selection.

| Model | ROC-AUC | AP | Precision@20% | Lift@20% |
|:--|--:|--:|--:|--:|
| **CatBoost Extended** | **0.7909** | **0.5770** | **55.10%** | **2.479×** |
| CatBoost Reduced | 0.7901 | 0.5747 | 55.04% | 2.477× |
| CatBoost Raw | 0.7901 | 0.5748 | 55.01% | 2.476× |
| LogReg Raw | 0.7823 | 0.5594 | 53.62% | 2.411× |
| LogReg Log Extended | 0.7848 | 0.5620 | 54.45% | 2.450× |
| LogReg Log | 0.7809 | 0.5561 | 53.44% | 2.403× |
| LogReg Log Reduced | 0.7810 | 0.5564 | 53.52% | 2.406× |
| Recency baseline | 0.7360 | 0.3891 | 42.41% | 1.913× |
| Dummy baseline | 0.5000 | 0.2238 | 22.39% | 1.001× |

ROC-AUC and AP are pooled across the test set; Precision and Lift are averages of monthly top-20% results. The final model was selected on validation using mean monthly Precision@20%. The test period was previously inspected during the initial iteration.

<p align="center">
  <img src="artifacts/test_lift.png" alt="Historical precision, recall and lift by audience size" width="850">
</p>

## Data and pipeline

[UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii) · December 2009 – December 2011.

| Original rows | Valid product rows | Customers | ML observations |
|---:|---:|---:|---:|
| 1,067,371 | 788,499 | 5,862 | 77,968 |

```mermaid
flowchart LR
    A[Retail transactions] --> B[Audit and cleaning]
    B --> C[Monthly snapshots]
    C --> D[14 base features and target]
    D --> E[EDA and model experiments]
    E --> F[CatBoost: 17 features]
    F --> G[Streamlit and inference]
```

Cross-sheet duplicates are verified before removal; 1,044,848 rows remain after merging. Valid product lines require a known customer, positive quantity and price, a non-cancelled invoice and a non-service stock code. Multiple orders on one date count as one purchase day, while separate invoices are retained for order-level features.

Each observation represents a customer at a monthly snapshot. Only transactions strictly before the snapshot are used for features; the binary target covers the 30 calendar days starting at the snapshot. Only existing customers and fully observable target windows are included.

| Split | Snapshot period | Observations | Positive rate |
|:--|:--|--:|--:|
| Train | Jun 2010 – May 2011 | 46,595 | 21.56% |
| Validation | Jun – Aug 2011 | 15,074 | 16.69% |
| Test | Sep – Nov 2011 | 16,299 | 22.38% |

Target windows do not cross split boundaries. EDA is performed on train.

## Research and feature engineering

The [executed notebook](notebooks/02_modeling.ipynb) contains distribution analysis, Pearson and Spearman heatmaps, missing-value analysis, individual feature AUC, recency–frequency interactions, model experiments, calibration and error analysis.

| Hypothesis | Experiment and finding |
|:--|:--|
| Shared zeros inflate correlations | Frequency vs. monetary value over 30 days: Spearman correlation fell from 0.987 to 0.454 among active buyers. |
| Log transforms help logistic regression | Validation Precision@20% fell from 46.93% to 46.40%. |
| Some features are redundant | Removing three correlated features increased CatBoost validation Precision@20% from 47.27% to 47.70%. |
| Derived behavioral features help | Adding three features increased CatBoost validation Precision@20% to 47.80%. |

Three additional features:

```python
has_repeat_purchase = int(total_purchase_days > 1)
recency_to_avg_gap = recency_days / avg_days_between_purchases
purchase_days_per_30d = 30 * total_purchase_days / max(customer_age_days, 30)
```

The interval and relative recency are undefined for customers with only one purchase day. Missing intervals are retained for CatBoost. The final model uses 17 features and 191 trees. Relative recency ranked second in validation permutation importance despite weak standalone AUC on train.

<p align="center">
  <img src="artifacts/catboost_importance.png" alt="CatBoost feature importance" width="780">
</p>

## Application

The Russian-language interface uses a graphite theme with cyan accents and includes four tabs:

- **Audience selection:** rank customers, choose the audience size and download a CSV. Includes a historical snapshot of 5,643 customers.
- **Customer simulator:** adjust purchase recency, frequency, order value and other parameters; generate a consistent synthetic history and see the model prediction against a historical audience threshold.
- **Model evaluation:** compare nine approaches, validation and test metrics, monthly results and feature importance.
- **Methodology:** data, target definition, feature formulas and limitations.

The app loads the saved model and computes the three derived features automatically. It does not retrain the model or accept raw transaction uploads.

## Quick start

With [uv](https://docs.astral.sh/uv/) installed, from the repository root:

```bash
uv sync
uv run streamlit run app.py
```

Open `http://localhost:8501`. The included historical snapshot and model are sufficient to run the demo; downloading the original dataset is not required.

If the application dependencies are not yet present in `pyproject.toml`, run `uv add "streamlit>=1.45,<2" "catboost==1.2.8"` first.

Run the inference and simulator tests:

```bash
uv run python -m unittest discover -s tests -v
```

## Reproduce the research

1. Download Online Retail II and place the workbook in `data/raw/online_retail_II.xlsx`.
2. Run `uv run python scripts/build_dataset.py` to create `data/processed/ml_dataset.parquet`.
3. Open [`notebooks/02_modeling.ipynb`](notebooks/02_modeling.ipynb) in Colab, upload the Parquet file and execute all cells.
4. Extract the exported model, metadata, metrics and demo features into `artifacts/` to use them in the app.

## Repository structure

```text
promotarget/
├── .streamlit/             # UI theme
├── artifacts/              # model, metadata, metrics and plots
├── notebooks/              # EDA, training and evaluation
├── reports/                # data audit
├── scripts/                # audits and dataset construction
├── tests/                  # inference and simulator tests
├── app.py                  # Streamlit interface
├── inference.py            # validation, features and ranking
├── simulator.py            # synthetic purchase history
├── requirements.txt       # app dependencies
├── pyproject.toml
└── uv.lock
```

## Limitations

This is purchase propensity modeling, not uplift modeling: the model does not estimate the incremental effect of advertising. Test data were previously inspected, and small differences among CatBoost variants have not been tested for statistical significance. Predicted probabilities are not separately calibrated; the dataset is historical and calibration drift was observed. The simulator uses simplified synthetic histories with fixed order characteristics. A fresh temporal holdout and a randomized campaign experiment would be required to evaluate current quality and causal marketing impact.
