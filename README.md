# Online Shoppers Purchasing Intention Classifier

- **Author:** Ege Gürkan Atalay
- **Student Number:** 0515240008
- **Course:** Programming for Data Science — Term Project
- **Deployed Streamlit App:** https://pds-app-0515240008.streamlit.app

## Project Overview

This Streamlit application explores e-commerce user session behavior with interactive Plotly visualizations and predicts whether a browsing session ends in a completed purchase (`Revenue = True`) or not (`Revenue = False`). It includes dataset inspection, interactive Plotly charts, leakage-free preprocessing, training-set feature importance analysis, Random Forest classification, and single-session prediction with preset profiles.

On a stratified 80/20 train/test split (`9,864` training sessions / `2,466` test sessions, `random_state=42`), the `RandomForestClassifier(n_estimators=200, random_state=42)` pipeline achieves:
- **Test Accuracy:** `90.19%`
- **Test Error Rate:** `9.81%`

## Dataset

- **Name:** Online Shoppers Purchasing Intention Dataset
- **File Path:** `data/online_shoppers_intention.csv`
- **Size:** 12,330 sessions (rows) and 18 columns (17 predictive features + 1 binary target variable `Revenue`)
- **Missing Values:** 0 across all columns
- **Target Distribution:** 10,422 `False` (84.53%) and 1,908 `True` (15.47%)
- **License:** CC BY 4.0
- **Source:** [UCI Machine Learning Repository (Dataset ID 468)](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset)
- **Citation:** Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications*, 31(10), 6893-6908.

## Repository Structure

```text
.
├── app.py
├── data/
│   └── online_shoppers_intention.csv
├── requirements.txt
├── README.md
└── .gitignore
```

## Local Setup & Run Instructions

1. Create and activate a Python virtual environment (recommended):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit application:
   ```bash
   streamlit run app.py
   ```

## References

1. Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Online Shoppers Purchasing Intention Dataset (CC BY 4.0). UCI Machine Learning Repository. https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset
2. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python (`Pipeline`, `ColumnTransformer`, `OneHotEncoder`, `RandomForestClassifier`). https://scikit-learn.org/stable/
3. Streamlit Documentation (`st.tabs`, `st.form`, `st.cache_data`, `st.cache_resource`). https://docs.streamlit.io/
4. Plotly Python Graphing Library (`plotly.express`, `plotly.graph_objects`). https://plotly.com/python/

## AI Use Statement

- **AI Tools Used:** AI coding assistants were used during development.
- **Scope of Assistance:** Assisted with Streamlit page structuring, debugging, and code review across `app.py` and project documentation.
- **Verification:** All preprocessing logic, train/test split data-leakage safeguards, chart outputs, feature importances, accuracy/error metrics, and single-row predictions were locally executed and verified against `data/online_shoppers_intention.csv`.
