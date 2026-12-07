# PromoTarget

[Русская версия](README.ru.md)

Customer repeat purchase prediction and audience prioritization for retail marketing.

PromoTarget estimates whether an existing customer will make at least one paid product purchase within the next 30 calendar days. The Streamlit demo ranks customers by their model scores and exports the selected audience as CSV.

## Results

| Model | ROC-AUC | Average precision | Precision@20% | Lift@20% |
|---|---:|---:|---:|---:|
| CatBoost Extended | **0.7909** | **0.5770** | **55.10%** | **2.479×** |
| CatBoost Reduced | 0.7901 | 0.5747 | 55.04% | 2.477× |
| CatBoost Raw | 0.7901 | 0.5748 | 55.01% | 2.476× |
| Logistic Regression (raw) | 0.7823 | 0.5594 | 53.62% | 2.411× |
| Recency baseline | 0.7360 | 0.3891 | 42.41% | 1.913× |
| Dummy baseline | 0.5000 | 0.2238 | 22.39% | 1.001× |

Test period: September–November 2011. ROC-AUC and AP are pooled; top-K metrics are monthly averages. CatBoost Extended was selected by validation Precision@20%, not by the test scores. Its test Precision@20% exceeded the recency baseline by 12.69 percentage points. The test period had already been examined during the first iteration, so this is not a fresh independent evaluation. Small improvements among CatBoost variants have not been tested for statistical significance.

![Audience size trade-off](artifacts/test_lift.png)

## Data and methodology

- Dataset: [UCI Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), 2009–2011.
- 1,067,371 original rows; 1,044,848 after removing verified cross-sheet duplicates; 788,499 valid product lines, 5,862 customers.
- A purchase day is one calendar date per customer; separate invoices are retained for order-level features.
- 77,968 customer-date observations over 18 monthly snapshots. Features use history strictly before the snapshot; target uses the next 30 days starting on that date.

| Split | Snapshot dates | Observations | Positive rate |
|---|---|---:|---:|
| Train | Jun 2010–May 2011 | 46,595 | 21.56% |
| Validation | Jun–Aug 2011 | 15,074 | 16.69% |
| Test | Sep–Nov 2011 | 16,299 | 22.38% |

Target windows do not cross split boundaries. Customers without prior purchases are excluded from each snapshot. Exploratory analysis is performed on train.

## Research and model selection

The [modeling notebook](notebooks/02_modeling.ipynb) examines distributions, missing values, Pearson and Spearman correlations, correlations among active buyers, feature-target relationships and recency-frequency interactions. Experiments compare nine approaches, including dummy and recency baselines, logistic regression and CatBoost with raw, transformed, reduced or extended features.

Key findings:

- Shared zeros inflate some rank correlations; correlations were rechecked among active buyers.
- Log transforms did not improve logistic regression's primary validation metric relative to its raw version.
- Removing three correlated features preserved or slightly improved CatBoost validation performance.
- Three deterministic features capture repeat history, relative recency and normalized purchase frequency. Together they improved validation Precision@20% from 47.27% to 47.80%.
- The final CatBoost model uses 17 features and 191 trees. Permutation importance and error analysis complement built-in feature importance.

![CatBoost feature importance](artifacts/catboost_importance.png)

## Run the demo

With [uv](https://docs.astral.sh/uv/) installed, run from the repository root:

```bash
uv sync
uv run streamlit run app.py
```

If Streamlit and CatBoost are not yet in the local project dependencies, first run `uv add "streamlit>=1.45,<2" "catboost==1.2.8"`.

The demo includes the November 2011 customer snapshot (5,643 customers). Upload a prepared CSV with the same 14 base features and customer ID and snapshot date; derived features are calculated automatically. Choose an audience share and download the ranked selection. Raw transaction uploads are not supported.

Run inference regression tests:

```bash
uv run python -m unittest discover -s tests -v
```

## Reproduce training

1. Download the original workbook from UCI and save it to `data/raw/online_retail_II.xlsx`.
2. Run `uv run python scripts/build_dataset.py` to generate `data/processed/ml_dataset.parquet`.
3. Open `notebooks/02_modeling.ipynb` in Google Colab and upload the Parquet file. Run all cells to recreate the experiments and the model artifact archive. The notebook uses pandas, NumPy, PyArrow, matplotlib, seaborn, scikit-learn, CatBoost and joblib.
4. Extract exported artifacts into `artifacts/`. Inference uses the CatBoost model and its metadata; the logistic regression model is exported for research reproducibility but is not needed by the demo.

## Limitations

This is a propensity model, not uplift modeling. Ranking identifies customers more likely to purchase, not customers whose behavior will change because of advertising. The data are historical; calibration drift was observed, and predicted scores should not be treated as guaranteed conversion rates. A new temporal holdout and a randomized campaign experiment would be needed to assess current performance and incremental impact respectively. The MVP uses Python and Parquet rather than a database.

## Stack

Python · pandas · NumPy · PyArrow · scikit-learn · CatBoost · matplotlib · seaborn · Streamlit · uv
