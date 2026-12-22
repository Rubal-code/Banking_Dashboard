"""Interactive Streamlit Frontend for Bank Term Deposit ML Platform (powered by FastAPI)."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import os
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

DEFAULT_API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Bank Term Deposit ML Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
API_URL = "http://127.0.0.1:8000"


@st.cache_resource
def start_backend():
    log_file = open("/tmp/backend.log", "a")

    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host", "127.0.0.1",
            "--port", "8000",
        ],
        cwd=PROJECT_ROOT,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    log_file.close()

    session = requests.Session()
    session.trust_env = False

    for _ in range(60):
        if process.poll() is not None:
            raise RuntimeError("FastAPI stopped. Check /tmp/backend.log")

        try:
            response = session.get(
                f"{API_URL}/health",
                timeout=2
            )

            if response.status_code == 200:
                return process

        except requests.RequestException:
            pass

        time.sleep(1)

    process.terminate()
    raise RuntimeError("FastAPI startup timed out.")


try:
    backend_process = start_backend()
except Exception as e:
    st.error(f"Backend startup failed: {e}")

    if Path("/tmp/backend.log").exists():
        st.code(Path("/tmp/backend.log").read_text()[-5000:])

    st.stop()

# Custom Fintech UI styling
st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 55%, #065f46 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        color: #f8fafc;
        margin-bottom: 1.25rem;
        box-shadow: 0 10px 25px rgba(15, 23, 42, 0.18);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #cbd5e1;
        margin: 0;
    }
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        color: #64748b;
        letter-spacing: 0.04em;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.15rem;
    }
    .kpi-delta {
        font-size: 0.8rem;
        color: #059669;
        font-weight: 600;
    }
    .verdict-yes {
        background: linear-gradient(135deg, #ecfdf5 0%, #d1fae5 100%);
        border-left: 6px solid #059669;
        padding: 1.15rem 1.3rem;
        border-radius: 12px;
        color: #064e3b;
    }
    .verdict-no {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border-left: 6px solid #dc2626;
        padding: 1.15rem 1.3rem;
        border-radius: 12px;
        color: #7f1d1d;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------- API Client Helpers --------------------
def _get_session(url: str) -> requests.Session:
    session = requests.Session()
    if "127.0.0.1" in url or "localhost" in url:
        session.trust_env = False
    return session


@st.cache_data(ttl=30, show_spinner=False)
def fetch_json(url: str) -> dict[str, Any]:
    resp = _get_session(url).get(url, timeout=15)
    resp.raise_for_status()
    return resp.json()


@st.cache_data(ttl=60, show_spinner=False)
def fetch_image_bytes(url: str) -> bytes:
    resp = _get_session(url).get(url, timeout=15)
    resp.raise_for_status()
    return resp.content


def post_json(url: str, payload: dict[str, Any]) -> dict[str, Any]:
    resp = _get_session(url).post(url, json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()


def build_confusion_matrix_fig(cm: list[list[int]], title: str) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=["Predicted: NO", "Predicted: YES"],
            y=["Actual: NO", "Actual: YES"],
            text=[[str(val) for val in row] for row in cm],
            texttemplate="%{text}",
            textfont={"size": 16},
            colorscale="Blues",
            showscale=False,
        )
    )
    fig.update_layout(
        title=title,
        height=330,
        margin=dict(l=20, r=20, t=45, b=20),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def build_gauge_fig(prob_yes: float, threshold: float, model_name: str) -> go.Figure:
    bar_color = "#059669" if prob_yes >= threshold else "#dc2626"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=round(prob_yes * 100, 2),
            number={"suffix": "%", "font": {"size": 34}},
            delta={"reference": round(threshold * 100, 1), "suffix": "% vs threshold"},
            title={"text": f"Subscription Probability ({model_name})", "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": bar_color},
                "steps": [
                    {"range": [0, threshold * 100], "color": "#fee2e2"},
                    {"range": [threshold * 100, 100], "color": "#d1fae5"},
                ],
                "threshold": {
                    "line": {"color": "#0f172a", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=45, b=10))
    return fig


# -------------------- Sidebar --------------------
with st.sidebar:
    st.markdown("### ⚙️ Control Center")
    api_url = st.text_input("FastAPI Backend URL", value=DEFAULT_API_URL).rstrip("/")

    try:
        health = fetch_json(f"{api_url}/health")
        registry = fetch_json(f"{api_url}/models")
        eda_payload = fetch_json(f"{api_url}/eda")
        st.success(f"Backend Connected · {health['loaded_models']} Models Ready")
    except Exception as exc:
        st.error(f"Cannot reach FastAPI backend at `{api_url}`.\n\nError: {exc}")
        st.info("Start FastAPI with:\n`uvicorn backend.main:app --host 127.0.0.1 --port 8000`")
        st.stop()

    models_list = registry["models"]
    slug_to_meta = {m["slug"]: m for m in models_list}
    model_options = [m["slug"] for m in models_list]

    def _format_model(slug: str) -> str:
        m = slug_to_meta[slug]
        badge = " ⭐ Best" if m["is_best"] else ""
        return f"{m['name']} ({m['test_metrics']['accuracy']*100:.1f}% Acc){badge}"

    selected_slug = st.selectbox(
        "Select ML Algorithm",
        options=model_options,
        index=0,
        format_func=_format_model,
        help="Switch between all 7 dumped models to inspect predictions and metrics.",
    )
    selected_meta = slug_to_meta[selected_slug]

    threshold = st.slider(
        "Decision Threshold (P(yes) ≥ τ)",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Lower threshold catches more subscribers (higher recall); higher threshold increases precision.",
    )

    st.markdown("---")
    st.markdown(f"**Active Model:** `{selected_meta['name']}`")
    st.caption(f"Family: {selected_meta['family']}")
    st.caption(selected_meta["description"])
    st.metric("Unseen Test Accuracy", f"{selected_meta['test_metrics']['accuracy']*100:.2f}%")
    st.metric("Unseen Test ROC-AUC", f"{selected_meta['test_metrics']['roc_auc']:.4f}")


# -------------------- Hero Banner & Top KPIs --------------------
eda_summary = eda_payload["summary"]
best_meta = slug_to_meta[registry["best_model_slug"]]

st.markdown(
    f"""
    <div class="hero-box">
        <div class="hero-title">🏦 Bank Term Deposit Subscription — ML Prediction & Analytics Studio</div>
        <p class="hero-sub">
            End-to-end Scikit-Learn & XGBoost pipelines served via <b>FastAPI</b> · Interactive evaluation across
            <b>7 ML algorithms</b>, unseen test records, classification reports, and EDA insights.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Clean Banking Records</div>
            <div class="kpi-value">{eda_summary['total_rows_clean']:,}</div>
            <div class="kpi-delta">{eda_summary['target_distribution']['yes_rate_pct']}% subscribed (yes)</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Majority-Class Baseline</div>
            <div class="kpi-value">{registry['baseline_majority_accuracy']*100:.2f}%</div>
            <div class="kpi-delta">Reference benchmark</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Selected Algo Unseen Acc</div>
            <div class="kpi-value">{selected_meta['test_metrics']['accuracy']*100:.2f}%</div>
            <div class="kpi-delta">{selected_meta['name']}</div>
        </div>""",
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        f"""<div class="kpi-card">
            <div class="kpi-label">Best ROC-AUC (Unseen Test)</div>
            <div class="kpi-value">{best_meta['test_metrics']['roc_auc']:.4f}</div>
            <div class="kpi-delta">Champion: {best_meta['name']}</div>
        </div>""",
        unsafe_allow_html=True,
    )

st.write("")

# -------------------- Main Navigation Tabs --------------------
tab_sim, tab_batch, tab_models, tab_eda = st.tabs(
    [
        "🎯 Live Customer Simulator",
        "🧪 Unseen Data & Batch Testing",
        "📊 7-Model Leaderboard & Reports",
        "📈 EDA & Notebook Visualizations",
    ]
)

cat_opts = eda_summary["category_options"]

# Default form state
LIKELY_SUBSCRIBER = {
    "age": 61,
    "job": "retired",
    "marital": "married",
    "education": "university.degree",
    "default": "no",
    "housing": "no",
    "loan": "no",
    "contact": "cellular",
    "month": "oct",
    "day_of_week": "thu",
    "duration": 640,
    "campaign": 1,
    "pdays": 6,
    "previous": 2,
    "poutcome": "success",
}

UNLIKELY_PROSPECT = {
    "age": 39,
    "job": "blue-collar",
    "marital": "married",
    "education": "basic.9y",
    "default": "unknown",
    "housing": "yes",
    "loan": "no",
    "contact": "telephone",
    "month": "may",
    "day_of_week": "mon",
    "duration": 95,
    "campaign": 4,
    "pdays": 999,
    "previous": 0,
    "poutcome": "nonexistent",
}

if "sim_inputs" not in st.session_state:
    st.session_state["sim_inputs"] = LIKELY_SUBSCRIBER.copy()
if "sim_actual_y" not in st.session_state:
    st.session_state["sim_actual_y"] = None


# ==================== TAB 1: LIVE SIMULATOR ====================
with tab_sim:
    st.subheader("Test What Happens When You Apply an Algorithm to a Customer Profile")
    pcol1, pcol2, pcol3, pcol4 = st.columns([1.2, 1.2, 1.5, 2.1])
    with pcol1:
        if st.button("✨ Preset: Likely Subscriber", width="stretch"):
            st.session_state["sim_inputs"] = LIKELY_SUBSCRIBER.copy()
            st.session_state["sim_actual_y"] = None
    with pcol2:
        if st.button("📉 Preset: Unlikely Prospect", width="stretch"):
            st.session_state["sim_inputs"] = UNLIKELY_PROSPECT.copy()
            st.session_state["sim_actual_y"] = None
    with pcol3:
        if st.button("🎲 Load Random Unseen Record", width="stretch"):
            samples_resp = fetch_json(f"{api_url}/unseen-samples?limit=60")
            sample_list = samples_resp["samples"]
            if sample_list:
                idx = st.session_state.get("sample_cursor", 0) % len(sample_list)
                st.session_state["sample_cursor"] = idx + 1
                chosen = dict(sample_list[idx])
                st.session_state["sim_actual_y"] = chosen.pop("actual_y", None)
                st.session_state["sim_inputs"] = chosen
    with pcol4:
        if st.session_state.get("sim_actual_y") is not None:
            st.info(f"Loaded Unseen Test Record · True Ground Truth `y`: **{st.session_state['sim_actual_y'].upper()}**")

    cur = st.session_state["sim_inputs"]

    with st.form("customer_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**👤 Client Demographics**")
            age = st.number_input("Age", min_value=17, max_value=98, value=int(cur["age"]))
            job = st.selectbox("Job", cat_opts["job"], index=cat_opts["job"].index(cur["job"]))
            marital = st.selectbox("Marital Status", cat_opts["marital"], index=cat_opts["marital"].index(cur["marital"]))
            education = st.selectbox("Education", cat_opts["education"], index=cat_opts["education"].index(cur["education"]))
            default = st.selectbox("Credit in Default?", cat_opts["default"], index=cat_opts["default"].index(cur["default"]))

        with c2:
            st.markdown("**💳 Banking & Contact Channel**")
            housing = st.selectbox("Housing Loan?", cat_opts["housing"], index=cat_opts["housing"].index(cur["housing"]))
            loan = st.selectbox("Personal Loan?", cat_opts["loan"], index=cat_opts["loan"].index(cur["loan"]))
            contact = st.selectbox("Contact Type", cat_opts["contact"], index=cat_opts["contact"].index(cur["contact"]))
            month = st.selectbox("Contact Month", cat_opts["month"], index=cat_opts["month"].index(cur["month"]))
            day_of_week = st.selectbox("Day of Week", cat_opts["day_of_week"], index=cat_opts["day_of_week"].index(cur["day_of_week"]))

        with c3:
            st.markdown("**📞 Campaign Interaction Metrics**")
            duration = st.slider("Last Call Duration (seconds)", min_value=0, max_value=3000, value=int(cur["duration"]))
            campaign = st.number_input("Campaign Contacts", min_value=1, max_value=56, value=int(cur["campaign"]))
            pdays = st.number_input("Days Since Previous Contact (999 = never)", min_value=0, max_value=999, value=int(cur["pdays"]))
            previous = st.number_input("Previous Campaign Contacts", min_value=0, max_value=10, value=int(cur["previous"]))
            poutcome = st.selectbox("Previous Outcome", cat_opts["poutcome"], index=cat_opts["poutcome"].index(cur["poutcome"]))

        submitted = st.form_submit_button("🚀 Run Prediction via FastAPI", type="primary", width="stretch")

    customer_payload = {
        "age": int(age),
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "month": month,
        "day_of_week": day_of_week,
        "duration": int(duration),
        "campaign": int(campaign),
        "pdays": int(pdays),
        "previous": int(previous),
        "poutcome": poutcome,
    }
    st.session_state["sim_inputs"] = customer_payload

    if submitted or "last_pred" not in st.session_state:
        try:
            st.session_state["last_pred"] = post_json(
                f"{api_url}/predict",
                {
                    "customer": customer_payload,
                    "model_slug": selected_slug,
                    "threshold": threshold,
                    "compare_all": True,
                },
            )
        except Exception as exc:
            st.error(f"Prediction request failed: {exc}")

    # Re-run live if user switched algorithm or threshold in sidebar
    if st.session_state.get("last_pred") and (
        st.session_state["last_pred"]["selected_model"]["slug"] != selected_slug
        or abs(st.session_state["last_pred"]["threshold"] - threshold) > 1e-6
    ):
        st.session_state["last_pred"] = post_json(
            f"{api_url}/predict",
            {
                "customer": customer_payload,
                "model_slug": selected_slug,
                "threshold": threshold,
                "compare_all": True,
            },
        )

    pred_res = st.session_state.get("last_pred")
    if pred_res:
        sel = pred_res["selected_model"]
        r_left, r_right = st.columns([1.15, 1.0])
        with r_left:
            is_yes = sel["predicted_label"] == "yes"
            css_cls = "verdict-yes" if is_yes else "verdict-no"
            verdict_txt = "✅ LIKELY TO SUBSCRIBE (YES)" if is_yes else "❌ UNLIKELY TO SUBSCRIBE (NO)"
            actual_note = ""
            if st.session_state.get("sim_actual_y") is not None:
                truth = st.session_state["sim_actual_y"]
                match_txt = "Matches Ground Truth ✅" if truth == sel["predicted_label"] else "Differs from Ground Truth ⚠️"
                actual_note = f"<br><b>Actual Unseen Ground Truth:</b> {truth.upper()} ({match_txt})"

            st.markdown(
                f"""
                <div class="{css_cls}">
                    <h3 style="margin:0 0 0.4rem 0;">{verdict_txt}</h3>
                    <b>Algorithm:</b> {sel['name']} ({sel['family']})<br>
                    <b>Subscription Probability:</b> {sel['prob_yes']*100:.2f}% &nbsp;|&nbsp;
                    <b>Confidence:</b> {pred_res['confidence_tier']} &nbsp;|&nbsp;
                    <b>Latency:</b> {sel['latency_ms']} ms
                    {actual_note}
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("#### 🔍 Behavioral Decision Drivers")
            for drv in pred_res["decision_drivers"]:
                st.markdown(f"- {drv}")

        with r_right:
            st.plotly_chart(build_gauge_fig(sel["prob_yes"], threshold, sel["name"]), width="stretch")

        st.markdown("#### ⚖️ What Every Algorithm Predicts on This Same Customer")
        comp_df = pd.DataFrame(pred_res["all_models_comparison"])
        comp_df["prob_yes_pct"] = (comp_df["prob_yes"] * 100).round(2)
        fig_comp = px.bar(
            comp_df.sort_values("prob_yes_pct", ascending=True),
            x="prob_yes_pct",
            y="name",
            orientation="h",
            color="predicted_label",
            color_discrete_map={"yes": "#059669", "no": "#ef4444"},
            text="prob_yes_pct",
            labels={"prob_yes_pct": "Predicted Subscription Probability (%)", "name": "Algorithm", "predicted_label": "Decision"},
        )
        fig_comp.add_vline(x=threshold * 100, line_dash="dash", line_color="#0f172a", annotation_text=f"Threshold {threshold*100:.0f}%")
        fig_comp.update_layout(height=340, margin=dict(l=10, r=20, t=20, b=20))
        fig_comp.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        c_chart, c_tbl = st.columns([1.35, 1.0])
        with c_chart:
            st.plotly_chart(fig_comp, width="stretch")
        with c_tbl:
            st.dataframe(
                comp_df[["name", "predicted_label", "prob_yes", "latency_ms"]].rename(
                    columns={"name": "Algorithm", "predicted_label": "Prediction", "prob_yes": "P(yes)", "latency_ms": "Latency (ms)"}
                ),
                hide_index=True,
                width="stretch",
            )


# ==================== TAB 2: UNSEEN DATA & BATCH TESTING ====================
with tab_batch:
    st.subheader("Pass Unseen Data Through Any Algorithm & Inspect Live Accuracy + Classification Report")
    mode = st.radio(
        "Choose Unseen Data Source",
        ["Held-out Unseen Test Samples (from notebook test split)", "Upload Custom CSV File"],
        horizontal=True,
    )

    batch_records: list[dict[str, Any]] | None = None

    if mode.startswith("Held-out"):
        sample_n = st.slider("Number of Unseen Test Records to Evaluate", min_value=10, max_value=60, value=40, step=5)
        if st.button("🧪 Score Unseen Test Batch via FastAPI", type="primary"):
            samples_resp = fetch_json(f"{api_url}/unseen-samples?limit={sample_n}")
            batch_records = samples_resp["samples"]
    else:
        st.caption("Upload a CSV with the 15 banking input columns (`age, job, marital, education, default, housing, loan, contact, month, day_of_week, duration, campaign, pdays, previous, poutcome`) and optional `y` or `actual_y` column.")
        uploaded = st.file_uploader("Upload CSV", type=["csv"])
        if uploaded is not None:
            up_df = pd.read_csv(uploaded)
            if "y" in up_df.columns and "actual_y" not in up_df.columns:
                up_df["actual_y"] = up_df["y"]
            st.write(f"Loaded `{len(up_df):,}` rows from `{uploaded.name}`")
            if st.button("🚀 Score Uploaded CSV via FastAPI", type="primary"):
                batch_records = up_df.head(2000).to_dict(orient="records")

    if batch_records is not None:
        batch_out = post_json(
            f"{api_url}/predict/batch",
            {"records": batch_records, "model_slug": selected_slug, "threshold": threshold},
        )
        st.session_state["last_batch_out"] = batch_out

    if "last_batch_out" in st.session_state:
        bo = st.session_state["last_batch_out"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Algorithm Applied", bo["model_name"])
        m2.metric("Records Scored", bo["total_records"])
        m3.metric("Predicted YES", f"{bo['predicted_yes_count']} ({bo['predicted_yes_rate_pct']}%)")
        m4.metric("Batch Latency", f"{bo['latency_ms']} ms")

        if bo["evaluation_on_batch"] is not None:
            ev = bo["evaluation_on_batch"]
            st.markdown("#### 🎯 Live Evaluation Against Unseen Ground Truth")
            e1, e2, e3, e4, e5 = st.columns(5)
            e1.metric("Batch Accuracy", f"{ev['accuracy']*100:.2f}%")
            e2.metric("Precision (yes)", f"{ev['precision']:.4f}")
            e3.metric("Recall (yes)", f"{ev['recall']:.4f}")
            e4.metric("F1-Score (yes)", f"{ev['f1']:.4f}")
            e5.metric("ROC-AUC", f"{ev.get('roc_auc', 0.0):.4f}" if "roc_auc" in ev else "N/A")

            cm_col, rep_col = st.columns([1.0, 1.35])
            with cm_col:
                st.plotly_chart(
                    build_confusion_matrix_fig(ev["confusion_matrix"], f"Batch Confusion Matrix ({bo['model_name']})"),
                    width="stretch",
                )
            with rep_col:
                rep_df = pd.DataFrame(ev["classification_report"]).T.round(4)
                st.markdown("**Classification Report on Unseen Batch**")
                st.dataframe(rep_df, width="stretch")

        pred_df = pd.DataFrame(bo["predictions"])
        st.markdown("#### 📋 Per-Record Unseen Predictions")
        st.dataframe(pred_df, width="stretch")
        st.download_button(
            "⬇️ Download Batch Predictions CSV",
            data=pred_df.to_csv(index=False).encode("utf-8"),
            file_name=f"predictions_{bo['model_slug']}.csv",
            mime="text/csv",
        )


# ==================== TAB 3: MODEL LEADERBOARD & REPORTS ====================
with tab_models:
    st.subheader("Benchmark Comparison Across All 7 Trained Algorithms")
    eval_split = st.radio(
        "Inspection Split",
        ["Unseen Test Split (15% Held-Out)", "Validation Split (15%)"],
        horizontal=True,
    )
    metric_key = "test_metrics" if eval_split.startswith("Unseen") else "validation_metrics"

    rows = []
    for m in models_list:
        met = m[metric_key]
        rows.append(
            {
                "Algorithm": m["name"],
                "Family": m["family"],
                "Accuracy": met["accuracy"],
                "Precision (yes)": met["precision"],
                "Recall (yes)": met["recall"],
                "F1-Score (yes)": met["f1"],
                "ROC-AUC": met["roc_auc"],
                "PR-AUC": met["pr_auc"],
                "CV Accuracy": m["cv_metrics"]["accuracy"],
                "Train Time (s)": m["train_time_s"],
                "Best": "⭐" if m["is_best"] else "",
            }
        )
    lb_df = pd.DataFrame(rows)
    st.dataframe(lb_df, hide_index=True, width="stretch")

    melted = lb_df.melt(
        id_vars="Algorithm",
        value_vars=["Accuracy", "F1-Score (yes)", "ROC-AUC", "PR-AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig_lb = px.bar(
        melted,
        x="Algorithm",
        y="Score",
        color="Metric",
        barmode="group",
        title=f"7-Algorithm Performance Comparison ({eval_split})",
        height=400,
    )
    fig_lb.update_yaxes(range=[0, 1.05])
    st.plotly_chart(fig_lb, width="stretch")

    c_roc, c_pr = st.columns(2)
    with c_roc:
        fig_roc = go.Figure()
        for m in models_list:
            fig_roc.add_trace(
                go.Scatter(
                    x=m["curves"]["roc_fpr"],
                    y=m["curves"]["roc_tpr"],
                    mode="lines",
                    name=f"{m['name']} (AUC={m['validation_metrics']['roc_auc']:.3f})",
                )
            )
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random"))
        fig_roc.update_layout(title="ROC Curves Across All 7 Models", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate", height=390)
        st.plotly_chart(fig_roc, width="stretch")

    with c_pr:
        fig_pr = go.Figure()
        for m in models_list:
            fig_pr.add_trace(
                go.Scatter(
                    x=m["curves"]["pr_recall"],
                    y=m["curves"]["pr_precision"],
                    mode="lines",
                    name=f"{m['name']} (AP={m['validation_metrics']['pr_auc']:.3f})",
                )
            )
        fig_pr.update_layout(title="Precision-Recall Curves Across All 7 Models", xaxis_title="Recall", yaxis_title="Precision", height=390)
        st.plotly_chart(fig_pr, width="stretch")

    st.markdown(f"### 🔎 Deep-Dive: `{selected_meta['name']}` ({eval_split})")
    sel_met = selected_meta[metric_key]
    d1, d2 = st.columns([1.0, 1.3])
    with d1:
        st.plotly_chart(
            build_confusion_matrix_fig(sel_met["confusion_matrix"], f"Confusion Matrix — {selected_meta['name']}"),
            width="stretch",
        )
    with d2:
        st.markdown("**Full Classification Report**")
        st.dataframe(pd.DataFrame(sel_met["classification_report"]).T.round(4), width="stretch")
        st.code(sel_met["classification_report_text"], language="text")

    st.markdown("### 🏆 Top Predictive Features (Best Model Permutation Importance)")
    imp_df = pd.DataFrame(registry["feature_importance_best"]).head(12)
    fig_imp = px.bar(
        imp_df.sort_values("importance_mean", ascending=True),
        x="importance_mean",
        y="feature",
        orientation="h",
        color="importance_mean",
        color_continuous_scale="Tealgrn",
        labels={"importance_mean": "Mean ROC-AUC Drop When Permuted", "feature": "Feature"},
        height=380,
    )
    fig_imp.update_layout(coloraxis_showscale=False)
    st.plotly_chart(fig_imp, width="stretch")


# ==================== TAB 4: EDA & NOTEBOOK PLOTS ====================
with tab_eda:
    st.subheader("Exploratory Data Analysis (Interactive Charts + Notebook Matplotlib/Seaborn Plots)")

    e_left, e_right = st.columns(2)
    with e_left:
        t_dist = eda_summary["target_distribution"]
        fig_tgt = px.pie(
            names=["No (Not Subscribed)", "Yes (Subscribed)"],
            values=[t_dist["no"], t_dist["yes"]],
            hole=0.45,
            color_discrete_sequence=["#4C72B0", "#059669"],
            title=f"Target Class Distribution (n={eda_summary['total_rows_clean']:,})",
        )
        st.plotly_chart(fig_tgt, width="stretch")

    with e_right:
        pout_df = pd.DataFrame(eda_summary["conversion_by_poutcome"])
        fig_pout = px.bar(
            pout_df,
            x="poutcome",
            y="yes_rate_pct",
            text="yes_rate_pct",
            color="poutcome",
            title="Subscription Conversion Rate (%) by Previous Campaign Outcome",
            labels={"poutcome": "Previous Outcome", "yes_rate_pct": "Subscription Rate (%)"},
        )
        fig_pout.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_pout.update_layout(showlegend=False)
        st.plotly_chart(fig_pout, width="stretch")

    j_col, m_col = st.columns(2)
    with j_col:
        job_df = pd.DataFrame(eda_summary["conversion_by_job"]).sort_values("yes_rate_pct", ascending=True)
        fig_job = px.bar(
            job_df,
            x="yes_rate_pct",
            y="job",
            orientation="h",
            text="yes_rate_pct",
            color="yes_rate_pct",
            color_continuous_scale="Viridis",
            title="Subscription Rate (%) by Client Occupation",
            labels={"job": "Job", "yes_rate_pct": "Subscription Rate (%)"},
        )
        fig_job.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_job.update_layout(coloraxis_showscale=False, height=430)
        st.plotly_chart(fig_job, width="stretch")

    with m_col:
        month_order = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
        mon_df = pd.DataFrame(eda_summary["conversion_by_month"])
        mon_df["month"] = pd.Categorical(mon_df["month"], categories=month_order, ordered=True)
        mon_df = mon_df.sort_values("month")
        fig_mon = px.bar(
            mon_df,
            x="month",
            y="yes_rate_pct",
            text="yes_rate_pct",
            color="yes_rate_pct",
            color_continuous_scale="Teal",
            title="Seasonal Subscription Rate (%) by Month",
            labels={"month": "Campaign Month", "yes_rate_pct": "Subscription Rate (%)"},
        )
        fig_mon.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_mon.update_layout(coloraxis_showscale=False, height=430)
        st.plotly_chart(fig_mon, width="stretch")

    with st.expander("📋 Dataset Quality, Missingness ('unknown') & Numerical Summary"):
        st.write(
            f"- **Raw rows:** {eda_summary['total_rows_raw']:,} · **Exact duplicates removed:** {eda_summary['duplicates_removed']} · **Clean rows:** {eda_summary['total_rows_clean']:,}"
        )
        q1, q2 = st.columns(2)
        with q1:
            unk_df = pd.DataFrame(
                [{"Column": k, "Unknown Count": v} for k, v in eda_summary["unknown_counts"].items() if v > 0]
            ).sort_values("Unknown Count", ascending=False)
            st.markdown("**Implicit Missingness (`unknown` token counts)**")
            st.dataframe(unk_df, hide_index=True, width="stretch")
        with q2:
            st.markdown("**Numeric Feature Summary**")
            st.dataframe(pd.DataFrame(eda_summary["numeric_summary"]).T, width="stretch")

    st.markdown("### 🖼️ Seaborn & Matplotlib Notebook Figures (Served via FastAPI)")
    plot_names = eda_payload.get("available_plots", [])
    if plot_names:
        for i in range(0, len(plot_names), 2):
            cols = st.columns(2)
            for col_box, pname in zip(cols, plot_names[i : i + 2]):
                with col_box:
                    img_bytes = fetch_image_bytes(f"{api_url}/plots/{pname}")
                    st.image(img_bytes, caption=pname.replace("_", " ").replace(".png", "").title(), width="stretch")
