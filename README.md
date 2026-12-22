# Bank Term Deposit Subscription — End-to-End ML, FastAPI & Streamlit Project

## Project Structure
- `new_train.csv` — Raw Bank Marketing dataset (32,950 rows, 16 columns)
- `src/features.py` — Shared domain feature engineering (`BankFeatureEngineer`) and schema constants
- `notebooks/bank_marketing_ml.ipynb` — Full executed Jupyter notebook: data profiling, Seaborn/Matplotlib EDA, leak-free train/val/test split, preprocessing, 7 ML algorithms, classification reports, unseen test evaluation, and `.joblib` model dumping
- `artifacts/` — Serialized `.joblib` pipelines (`models/`), `model_registry.json`, `eda_summary.json`, `unseen_samples.csv`, and EDA/evaluation PNG figures (`plots/`)
- `backend/main.py` — FastAPI backend serving all 7 dumped pipelines, batch scoring, EDA stats, unseen samples, and notebook plots
- `frontend/app.py` — Interactive Streamlit dashboard connected to FastAPI
- `tests/test_api.py` — Automated pytest suite for FastAPI endpoints and predictions

## Quick Start
```powershell
# Launch both FastAPI (port 8000) and Streamlit (port 8501)
.\run_app.ps1
```

Or run them separately:
```powershell
# Terminal 1: FastAPI backend
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit frontend
.\.venv\Scripts\python.exe -m streamlit run frontend\app.py --server.port 8501
```
