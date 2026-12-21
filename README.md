# FraudGuard: Explainable Fraud Detection (CPMAI)

An end-to-end machine learning project on bank card fraud: data preparation, three
models compared, SHAP explainability, and an interactive Streamlit dashboard with an
**AI Simulator** that explains its decisions in plain French.

Built during an internship at **GET Wireless** (Tunis), following the **CPMAI**
methodology (business understanding, data understanding, data preparation, modeling,
evaluation, deployment).

> **Please read: the data is synthetic.**
> No real banking data was available, so the dataset (50,000 transactions, 1.7% fraud)
> was generated following the company's standards, with interpretable features. The
> fraud rules were set when generating the data, so the models rediscover them. The
> results below **validate the pipeline and the method**, not real-world fraud
> detection performance.

![Dashboard overview](docs/images/dashboard_overview.jpg)

## Results

Test set: 10,000 transactions, 170 of them fraud (stratified split, SMOTE applied to
the training set only).

| Model | Frauds caught | False alarms | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 161 / 170 | 46 | **0.778** | **0.947** | **0.854** | 0.9965 |
| Random Forest | 154 / 170 | 45 | 0.774 | 0.906 | 0.835 | 0.9976 |
| XGBoost | 159 / 170 | 59 | 0.729 | 0.935 | 0.820 | **0.9979** |

**The simplest model won.** AUC is nearly identical for the three models (0.9965 to
0.9979), so it cannot separate them. On the fraud-centred metrics, the logistic
regression baseline beats both tree models. A plausible reason: data generated from
fixed rules is close to linearly separable, which favours a linear model. The lesson
holds anyway: a complex model is only worth it if it beats a simple baseline. In a
bank a missed fraud costs more than a false alarm, so recall is the metric to watch,
not accuracy (always answering "normal" would score 98.3%).

![ROC curves and class split](docs/images/roc_and_class_split.jpg)

## The dashboard

Four pages:

1. **Overview**: model comparison, KPIs, ROC curves, confusion matrices.
2. **Live prediction**: pick a held-out transaction or upload a CSV and compare the
   prediction with the real label. This page *validates* the model on known data.
3. **Explainability (SHAP)**: global feature importance and a per-transaction
   explanation, for the tree-based models.
4. **AI Simulator**: build a fictional transaction with sliders and get a verdict plus
   a sentence in French explaining why, generated from the SHAP values. This page lets
   you *explore* how the model reasons on scenarios you invent.

| AI Simulator | Live prediction |
|---|---|
| ![AI Simulator](docs/images/ai_simulator.jpg) | ![Live prediction](docs/images/live_prediction.jpg) |

### Explainability

| Global importance (SHAP summary) | One transaction explained |
|---|---|
| ![SHAP summary](docs/images/shap_summary.jpg) | ![SHAP single transaction](docs/images/shap_single_transaction.jpg) |

The most influential features are the number of transactions in the last hour, card
presence, amount, distance from home and hour of day. A high count of recent
transactions, a large amount or distance, a new merchant or a foreign transaction push
toward fraud; a physically present card and an older account push away from it.

### Confusion matrices

| Logistic Regression | Random Forest | XGBoost |
|---|---|---|
| ![LR](docs/images/cm_lr.jpg) | ![RF](docs/images/cm_rf.jpg) | ![XGB](docs/images/cm_xgb.jpg) |

## Method

| CPMAI phase | What was done |
|---|---|
| Business understanding | Fraud detection chosen over credit scoring, segmentation and AML on four criteria: business value, data availability, complexity, demonstrability. Recall prioritised. |
| Data understanding | 50,000 rows, no missing values, no duplicates, 1.7% fraud. Fraud amounts are about 3.6x higher on average. Strongest correlations with fraud: transactions in the last hour (+0.44), distance from home (+0.39), amount (+0.32). |
| Data preparation | `RobustScaler` on the amount (outliers kept: they can be the signal), one-hot encoding of merchant category, stratified 80/20 split, **SMOTE on the training set only**. |
| Modeling | Logistic Regression (baseline), Random Forest (100 trees), XGBoost (100 trees, depth 6, learning rate 0.1). |
| Evaluation | Confusion matrices, precision, recall, F1 on the fraud class, ROC/AUC, SHAP. |
| Deployment | Streamlit dashboard served from Google Colab through an ngrok tunnel. |

## Repository structure

```
fraud-detection-cpmai/
├── notebooks/fraud_detection_pipeline.ipynb   # EDA, preparation, models, evaluation, SHAP, export
├── streamlit_app.py                           # the 4-page dashboard
├── data/README.md                             # dataset schema and where to put the CSV
├── docs/images/                               # screenshots used in this README
├── requirements.txt
└── .gitignore
```

## Getting started

The dataset file is not versioned by default (see [`data/README.md`](data/README.md)
for its schema).

**In Google Colab (how the project was built)**

1. Upload `fraud_dataset_interpretable.csv` and `streamlit_app.py` to the session.
2. Run `notebooks/fraud_detection_pipeline.ipynb` top to bottom. It trains the models and
   writes the artifacts to `dashboard_files/`.
3. Add your ngrok token in Colab **Secrets** under the name `NGROK_TOKEN`, then run the
   last cell to get a public URL.

**Locally**

```bash
pip install -r requirements.txt
# after running the notebook, make sure dashboard_files/ sits next to streamlit_app.py
streamlit run streamlit_app.py
```

Note: the saved models are pickle files, so load them with the same
scikit-learn and XGBoost versions used to train them.

## Limitations

- **Synthetic data.** Results demonstrate the pipeline, not real-world detection. The
  method transfers to real data; the numbers do not.
- **Simulator shortcut.** The AI Simulator feeds the raw amount to the model instead of
  re-applying the training scaler (the scaler was not saved). Fine for a demo, not for
  production.
- **Demo deployment.** Colab plus ngrok is temporary: the URL changes at each restart
  and the service stops with the session.
- **Default threshold.** The decision threshold was not tuned to the real cost of a
  missed fraud versus a false alarm.

## Next steps

Validate the method on a real labelled dataset, tune the decision threshold, track data
drift, and host the dashboard properly with a prediction API.

## Author

**Ines Ben Saad**, Data Science engineering student at ESPRIT.
[LinkedIn](https://www.linkedin.com/in/ines-bensaad-b0a226251/)

Thanks to GET Wireless and Asma Rmadi for the trust and the freedom to explore.
