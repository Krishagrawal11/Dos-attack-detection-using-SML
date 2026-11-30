import os
import time
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from xgboost import XGBClassifier

st.set_page_config(
    page_title="DoS Anomaly Detection Workbench | CSET211",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Full 122,099-row test set metrics from SML_PROJECT_DOS_Attack_Detection_version5 (1).ipynb
FULL_TEST_BENCHMARK = pd.DataFrame([
    {
        "Model": "XGBoost",
        "Paradigm": "Boosting",
        "Accuracy": 0.9998,
        "DoS Precision": 0.9995,
        "DoS Recall": 0.9999,
        "DoS F1": 0.9997,
        "False Negatives": 5,
        "False Positives": 18,
        "FN Rate (%)": 0.01,
        "FP Rate (%)": 0.02,
        "Train Time (s)": 30.09,
        "Inference Time (s)": 0.3561,
        "Peak RAM (MB)": 3.73,
    },
    {
        "Model": "Random Forest",
        "Paradigm": "Bagging",
        "Accuracy": 0.9993,
        "DoS Precision": 0.9990,
        "DoS Recall": 0.9988,
        "DoS F1": 0.9989,
        "False Negatives": 45,
        "False Positives": 37,
        "FN Rate (%)": 0.12,
        "FP Rate (%)": 0.04,
        "Train Time (s)": 162.79,
        "Inference Time (s)": 0.9055,
        "Peak RAM (MB)": 219.04,
    },
    {
        "Model": "LinearSVC",
        "Paradigm": "Max-margin",
        "Accuracy": 0.9897,
        "DoS Precision": 0.9808,
        "DoS Recall": 0.9868,
        "DoS F1": 0.9838,
        "False Negatives": 510,
        "False Positives": 750,
        "FN Rate (%)": 1.32,
        "FP Rate (%)": 0.90,
        "Train Time (s)": 76.40,
        "Inference Time (s)": 0.0138,
        "Peak RAM (MB)": 302.29,
    },
    {
        "Model": "Logistic Regression",
        "Paradigm": "Linear",
        "Accuracy": 0.9841,
        "DoS Precision": 0.9677,
        "DoS Recall": 0.9827,
        "DoS F1": 0.9752,
        "False Negatives": 669,
        "False Positives": 1270,
        "FN Rate (%)": 1.73,
        "FP Rate (%)": 1.52,
        "Train Time (s)": 42.25,
        "Inference Time (s)": 0.0157,
        "Peak RAM (MB)": 306.52,
    },
    {
        "Model": "Gaussian Mixture Model",
        "Paradigm": "Unsupervised",
        "Accuracy": 0.7775,
        "DoS Precision": 0.6094,
        "DoS Recall": 0.8328,
        "DoS F1": 0.7038,
        "False Negatives": 6481,
        "False Positives": 20681,
        "FN Rate (%)": 16.72,
        "FP Rate (%)": 24.81,
        "Train Time (s)": 99.82,
        "Inference Time (s)": 0.4398,
        "Peak RAM (MB)": 853.76,
    },
])

MODEL_ORDER = [
    "XGBoost",
    "Random Forest",
    "LinearSVC",
    "Logistic Regression",
    "Gaussian Mixture Model",
]

st.markdown(
    """
    <style>
        .stApp {
            background-color: #0b0f13;
            color: #e6edf3;
        }
        header[data-testid="stHeader"] {
            background: rgba(11, 15, 19, 0.88);
            backdrop-filter: blur(6px);
        }
        .block-container {
            padding-top: 3.6rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }
        .card-box {
            background-color: #121820;
            border: 1px solid #24303d;
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 12px;
        }
        .kpi-card {
            background-color: #121820;
            border: 1px solid #24303d;
            border-radius: 10px;
            padding: 12px 14px;
        }
        .kpi-label {
            font-size: 0.72rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #8b949e;
            margin-bottom: 4px;
        }
        .kpi-value {
            font-size: 1.4rem;
            font-weight: 700;
            color: #f0f6fc;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #7ee787;
            margin-top: 2px;
        }
        .kpi-sub-warn {
            font-size: 0.78rem;
            color: #ffa657;
            margin-top: 2px;
        }
        .live-strip {
            background-color: #101720;
            border: 1px solid #293848;
            border-left: 4px solid #2ea043;
            border-radius: 8px;
            padding: 9px 14px;
            font-size: 0.85rem;
            color: #d0d7de;
            margin-bottom: 14px;
        }
        .badge-benign {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            background-color: rgba(46, 160, 67, 0.18);
            border: 1px solid #2ea043;
            color: #7ee787;
            font-weight: 600;
            font-size: 0.82rem;
        }
        .badge-dos {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            background-color: rgba(248, 81, 73, 0.18);
            border: 1px solid #f85149;
            color: #ff7b72;
            font-weight: 600;
            font-size: 0.82rem;
        }
        .small-muted {
            color: #8b949e;
            font-size: 0.84rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    artifact_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard_artifacts")
    scaler = joblib.load(os.path.join(artifact_dir, "scaler.joblib"))
    feature_names = joblib.load(os.path.join(artifact_dir, "feature_names.joblib"))
    gmm_dos_cluster = joblib.load(os.path.join(artifact_dir, "gmm_dos_cluster.joblib"))

    sklearn_path = os.path.join(artifact_dir, "sklearn_models.joblib")
    legacy_path = os.path.join(artifact_dir, "models.joblib")

    if os.path.exists(sklearn_path):
        models = joblib.load(sklearn_path)
    elif os.path.exists(legacy_path):
        raw_models = joblib.load(legacy_path)
        models = {k: v for k, v in raw_models.items() if k != "XGBoost"}
    else:
        raise FileNotFoundError(f"Missing model artifacts in {artifact_dir}")

    xgb_json_path = os.path.join(artifact_dir, "xgb_model.json")
    if os.path.exists(xgb_json_path):
        xgb_model = XGBClassifier()
        xgb_model.load_model(xgb_json_path)
        models["XGBoost"] = xgb_model

    sample_df = pd.read_csv(os.path.join(artifact_dir, "test_sample_2000.csv"))
    return scaler, feature_names, models, gmm_dos_cluster, sample_df


def score_flows(df_rows, model_name, scaler, feature_names, models, gmm_dos_cluster):
    X_raw = df_rows[feature_names].copy()
    t0 = time.perf_counter()
    X_scaled = scaler.transform(X_raw)
    model = models[model_name]

    if model_name == "Gaussian Mixture Model":
        clusters = model.predict(X_scaled)
        preds = np.where(clusters == gmm_dos_cluster, 1, 0).astype(int)
        scores = model.score_samples(X_scaled)
        score_label = "Log-Likelihood"
    elif hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_scaled)[:, 1]
        preds = (probs >= 0.5).astype(int)
        scores = probs
        score_label = "P(DoS Attack)"
    elif hasattr(model, "decision_function"):
        margin = model.decision_function(X_scaled)
        preds = model.predict(X_scaled).astype(int)
        scores = margin
        score_label = "Decision Margin"
    else:
        preds = model.predict(X_scaled).astype(int)
        scores = np.zeros(len(preds))
        score_label = "Score"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return preds, scores, score_label, elapsed_ms


def compute_replay_summary(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    total = len(y_true)
    correct = int(np.sum(y_true == y_pred))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    acc_pct = (correct / total * 100.0) if total > 0 else 0.0
    return {
        "Total": total,
        "Correct": correct,
        "Accuracy (%)": round(acc_pct, 2),
        "DoS Caught (TP)": tp,
        "Benign OK (TN)": tn,
        "Missed DoS (FN)": fn,
        "False Alarms (FP)": fp,
    }


def get_top_features(model_name, feature_names, models, top_n=10):
    model = models.get(model_name)
    if model is None:
        return None, ""
    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
        metric_name = "Feature Importance Score"
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        vals = np.abs(coef[0] if coef.ndim > 1 else coef)
        metric_name = "Absolute Standardized Coefficient |w|"
    else:
        return None, ""

    imp_df = pd.DataFrame({"Feature": feature_names, "Importance": vals})
    imp_df = imp_df.sort_values("Importance", ascending=False).head(top_n).reset_index(drop=True)
    return imp_df, metric_name


scaler, feature_names, models, gmm_dos_cluster, sample_df = load_artifacts()
available_models = [m for m in MODEL_ORDER if m in models] + [
    m for m in models.keys() if m not in MODEL_ORDER
]

# Session state initialization
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Summary"
if "selected_model" not in st.session_state:
    st.session_state.selected_model = available_models[0]
if "scenario" not in st.session_state:
    st.session_state.scenario = "Mixed Live Traffic"
if "replay_batch_size" not in st.session_state:
    st.session_state.replay_batch_size = 50
if "replay_df" not in st.session_state:
    init_batch = sample_df.sample(n=50, random_state=42).copy()
    preds, scores, score_label, ms = score_flows(
        init_batch, st.session_state.selected_model, scaler, feature_names, models, gmm_dos_cluster
    )
    init_batch["Pred_Label"] = preds
    init_batch["Score"] = scores
    init_batch["Score_Label"] = score_label
    init_batch["Batch_Latency_ms"] = ms
    st.session_state.replay_df = init_batch.reset_index(drop=True)
if "replay_idx" not in st.session_state:
    st.session_state.replay_idx = 0
if "practice_row" not in st.session_state:
    st.session_state.practice_row = sample_df.sample(n=1).iloc[0]
if "practice_choice" not in st.session_state:
    st.session_state.practice_choice = None
if "practice_stats" not in st.session_state:
    st.session_state.practice_stats = {"rounds": 0, "user_correct": 0, "model_correct": 0, "streak": 0, "best": 0}

# Top Title + Full-Width Navigation Row
st.markdown("### DoS Anomaly Workbench")
st.markdown(
    '<div class="small-muted" style="margin-bottom: 10px;">CICIDS2017 Wednesday Flow IDS · Solo Project · Krish Agrawal (S25CSEU0985)</div>',
    unsafe_allow_html=True,
)

nav_views = ["Summary", "Replay", "Signals", "Models", "Practice", "About"]
nav_cols = st.columns(len(nav_views))
for i, view in enumerate(nav_views):
    btn_type = "primary" if st.session_state.active_tab == view else "secondary"
    if nav_cols[i].button(view, key=f"nav_{view}", type=btn_type, use_container_width=True):
        st.session_state.active_tab = view
        st.rerun()

st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

active_tab = st.session_state.active_tab
cur_model = st.session_state.selected_model

# Controls Row: Replay Batch Size is ONLY shown on the Replay page
if active_tab == "Replay":
    c1, c2, c3, c4 = st.columns([2.1, 2.3, 2.0, 1.6])
else:
    c1, c2, c4 = st.columns([2.6, 3.2, 1.8])
    c3 = None

with c1:
    chosen_model = st.selectbox(
        "Active Model",
        available_models,
        index=available_models.index(st.session_state.selected_model),
        key="global_model_select",
    )
    if chosen_model != st.session_state.selected_model:
        st.session_state.selected_model = chosen_model
        preds, scores, score_label, ms = score_flows(
            st.session_state.replay_df, chosen_model, scaler, feature_names, models, gmm_dos_cluster
        )
        st.session_state.replay_df["Pred_Label"] = preds
        st.session_state.replay_df["Score"] = scores
        st.session_state.replay_df["Score_Label"] = score_label
        st.session_state.replay_df["Batch_Latency_ms"] = ms
        st.rerun()

scenario_options = [
    "Mixed Live Traffic",
    "Normal Browsing Surge (Benign)",
    "DoS Attack Flood (Hulk / Slowloris / GoldenEye)",
    "Misclassified Flows Only (Sample)",
]
with c2:
    chosen_scenario = st.selectbox(
        "Traffic Scenario",
        scenario_options,
        index=scenario_options.index(st.session_state.scenario),
        key="global_scenario_select",
    )
    st.session_state.scenario = chosen_scenario

if c3 is not None:
    with c3:
        st.session_state.replay_batch_size = st.select_slider(
            "Replay Batch Size",
            options=[10, 25, 50, 100],
            value=st.session_state.replay_batch_size,
        )

with c4:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    if st.button("New Traffic Burst", type="primary", use_container_width=True):
        target_n = st.session_state.replay_batch_size if active_tab == "Replay" else len(st.session_state.replay_df)
        if chosen_scenario == "Normal Browsing Surge (Benign)":
            pool = sample_df[sample_df["True_Label"] == 0]
        elif chosen_scenario == "DoS Attack Flood (Hulk / Slowloris / GoldenEye)":
            pool = sample_df[sample_df["True_Label"] == 1]
        elif chosen_scenario == "Misclassified Flows Only (Sample)":
            all_preds, _, _, _ = score_flows(
                sample_df, st.session_state.selected_model, scaler, feature_names, models, gmm_dos_cluster
            )
            err_mask = sample_df["True_Label"].values != all_preds
            pool = sample_df[err_mask]
            if pool.empty:
                st.toast(f"0 misclassified rows in test_sample_2000.csv for {st.session_state.selected_model}")
                pool = sample_df
        else:
            pool = sample_df

        new_batch = pool.sample(n=min(target_n, len(pool)), replace=False).copy()
        preds, scores, score_label, ms = score_flows(
            new_batch, st.session_state.selected_model, scaler, feature_names, models, gmm_dos_cluster
        )
        new_batch["Pred_Label"] = preds
        new_batch["Score"] = scores
        new_batch["Score_Label"] = score_label
        new_batch["Batch_Latency_ms"] = ms
        st.session_state.replay_df = new_batch.reset_index(drop=True)
        st.session_state.replay_idx = 0
        st.toast(f"Scored {len(new_batch)} flows in {ms:.2f} ms ({st.session_state.selected_model})")
        st.rerun()

# Real-Time Replay Results Strip visible on ALL pages
live_stats = compute_replay_summary(
    st.session_state.replay_df["True_Label"].values,
    st.session_state.replay_df["Pred_Label"].values,
)
live_latency = float(st.session_state.replay_df["Batch_Latency_ms"].iloc[0]) if len(st.session_state.replay_df) > 0 else 0.0

st.markdown(
    f'<div class="live-strip">'
    f'<b>Real-Time Replay Results ({st.session_state.selected_model} · {st.session_state.scenario}):</b> &nbsp;'
    f'Correctly Identified: <b>{live_stats["Correct"]}/{live_stats["Total"]} ({live_stats["Accuracy (%)"]:.2f}%)</b> · '
    f'DoS Caught (TP): <b>{live_stats["DoS Caught (TP)"]}</b> · '
    f'Missed DoS (FN): <b>{live_stats["Missed DoS (FN)"]}</b> · '
    f'False Alarms (FP): <b>{live_stats["False Alarms (FP)"]}</b> · '
    f'Burst Latency: <b>{live_latency:.2f} ms</b>'
    f'</div>',
    unsafe_allow_html=True,
)

cur_model = st.session_state.selected_model
cur_row = FULL_TEST_BENCHMARK[FULL_TEST_BENCHMARK["Model"] == cur_model].iloc[0]

# =====================================================================
# VIEW 1: SUMMARY
# =====================================================================
if active_tab == "Summary":
    st.markdown("#### Model Trade-Offs & Asymmetric DoS Detection Errors (122,099 Held-Out Flows)")
    st.markdown(
        '<div class="small-muted">Full held-out test metrics from SEED = 42. DoS Attack is the positive class (38,751 DoS, 83,348 Benign).</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">DoS F1-Score ({cur_model})</div>'
            f'<div class="kpi-value">{cur_row["DoS F1"]:.4f}</div>'
            f'<div class="kpi-sub">Acc {cur_row["Accuracy"]:.4f} · P {cur_row["DoS Precision"]:.4f} / R {cur_row["DoS Recall"]:.4f}</div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">False Negatives (Missed DoS)</div>'
            f'<div class="kpi-value">{int(cur_row["False Negatives"]):,}</div>'
            f'<div class="kpi-sub-warn">{cur_row["FN Rate (%)"]:.2f}% of 38,751 DoS flows</div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">False Positives (False Alarms)</div>'
            f'<div class="kpi-value">{int(cur_row["False Positives"]):,}</div>'
            f'<div class="kpi-sub-warn">{cur_row["FP Rate (%)"]:.2f}% of 83,348 Benign flows</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Train Time (488,393 Rows)</div>'
            f'<div class="kpi-value">{cur_row["Train Time (s)"]:.2f} s</div>'
            f'<div class="kpi-sub">Batch test inf: {cur_row["Inference Time (s)"]:.4f} s</div></div>',
            unsafe_allow_html=True,
        )
    with k5:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Peak Traced RAM</div>'
            f'<div class="kpi-value">{cur_row["Peak RAM (MB)"]:.2f} MB</div>'
            f'<div class="kpi-sub">tracemalloc Python heap</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    st.markdown('<div class="card-box"><b>All Five Models on 122,099 Held-Out Flows</b>', unsafe_allow_html=True)
    display_cols = [
        "Model", "Paradigm", "Accuracy", "DoS F1", "DoS Precision", "DoS Recall",
        "False Negatives", "False Positives", "Train Time (s)", "Inference Time (s)", "Peak RAM (MB)"
    ]
    st.dataframe(
        FULL_TEST_BENCHMARK[display_cols].style.format({
            "Accuracy": "{:.4f}",
            "DoS F1": "{:.4f}",
            "DoS Precision": "{:.4f}",
            "DoS Recall": "{:.4f}",
            "Train Time (s)": "{:.2f}",
            "Inference Time (s)": "{:.4f}",
            "Peak RAM (MB)": "{:.2f}",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.markdown("</div>", unsafe_allow_html=True)

    # Full-width maximized error comparison chart
    st.markdown('<div class="card-box"><b>Error Breakdown: False Negatives vs. False Positives (Full-Screen View)</b>', unsafe_allow_html=True)
    chart_mode = st.radio(
        "Model subset",
        ["Supervised Models (Linear vs. Tree)", "All Models Including GMM"],
        horizontal=True,
        label_visibility="collapsed",
    )
    err_df = FULL_TEST_BENCHMARK.copy()
    if chart_mode == "Supervised Models (Linear vs. Tree)":
        err_df = err_df[err_df["Model"] != "Gaussian Mixture Model"]
    err_plot = err_df.set_index("Model")[["False Negatives", "False Positives"]]
    st.bar_chart(err_plot, use_container_width=True, height=360)
    st.markdown("</div>", unsafe_allow_html=True)

# =====================================================================
# VIEW 2: REPLAY
# =====================================================================
elif active_tab == "Replay":
    r_df = st.session_state.replay_df.reset_index(drop=True)
    max_i = max(0, len(r_df) - 1)
    st.session_state.replay_idx = min(st.session_state.replay_idx, max_i)

    st.markdown("#### Flow-by-Flow Replay & Model Comparison Metrics")
    st.markdown(
        '<div class="small-muted">Compare how each model performs on the active replay burst and inspect individual flows.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    # Replay performance KPIs for active model
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Correctly Identified</div>'
        f'<div class="kpi-value">{live_stats["Correct"]} / {live_stats["Total"]}</div>'
        f'<div class="kpi-sub">{live_stats["Accuracy (%)"]:.2f}% burst accuracy</div></div>',
        unsafe_allow_html=True,
    )
    m2.markdown(
        f'<div class="kpi-card"><div class="kpi-label">DoS Attacks Caught (TP)</div>'
        f'<div class="kpi-value">{live_stats["DoS Caught (TP)"]}</div>'
        f'<div class="kpi-sub">Benign OK: {live_stats["Benign OK (TN)"]}</div></div>',
        unsafe_allow_html=True,
    )
    m3.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Missed DoS (FN)</div>'
        f'<div class="kpi-value">{live_stats["Missed DoS (FN)"]}</div>'
        f'<div class="kpi-sub-warn">Attack flows predicted Benign</div></div>',
        unsafe_allow_html=True,
    )
    m4.markdown(
        f'<div class="kpi-card"><div class="kpi-label">False Alarms (FP)</div>'
        f'<div class="kpi-value">{live_stats["False Alarms (FP)"]}</div>'
        f'<div class="kpi-sub-warn">Benign flows predicted DoS</div></div>',
        unsafe_allow_html=True,
    )
    m5.markdown(
        f'<div class="kpi-card"><div class="kpi-label">Replay Scoring Latency</div>'
        f'<div class="kpi-value">{live_latency:.2f} ms</div>'
        f'<div class="kpi-sub">Model: {cur_model}</div></div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Side-by-side comparison of all loaded models on this exact replay burst
    replay_cmp_rows = []
    for m_name in available_models:
        m_preds, _, _, m_ms = score_flows(r_df, m_name, scaler, feature_names, models, gmm_dos_cluster)
        s = compute_replay_summary(r_df["True_Label"].values, m_preds)
        replay_cmp_rows.append({
            "Model": m_name,
            "Correctly Identified": f"{s['Correct']}/{s['Total']}",
            "Replay Accuracy (%)": s["Accuracy (%)"],
            "DoS Caught (TP)": s["DoS Caught (TP)"],
            "Benign OK (TN)": s["Benign OK (TN)"],
            "Missed DoS (FN)": s["Missed DoS (FN)"],
            "False Alarms (FP)": s["False Alarms (FP)"],
            "Latency (ms)": round(m_ms, 2),
        })
    st.markdown('<div class="card-box"><b>Model Performance on Current Replay Burst</b>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(replay_cmp_rows), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

    # Flow stepping controls
    nav1, nav2, nav3, nav4 = st.columns([1.0, 1.0, 1.3, 3.7])
    with nav1:
        if st.button("◀ Prev Flow", use_container_width=True, disabled=(st.session_state.replay_idx <= 0)):
            st.session_state.replay_idx -= 1
            st.rerun()
    with nav2:
        if st.button("Next Flow ▶", use_container_width=True, disabled=(st.session_state.replay_idx >= max_i)):
            st.session_state.replay_idx += 1
            st.rerun()
    with nav3:
        mismatches = np.where(r_df["True_Label"].values != r_df["Pred_Label"].values)[0]
        if st.button("Next Error", use_container_width=True, disabled=(len(mismatches) == 0)):
            later = mismatches[mismatches > st.session_state.replay_idx]
            st.session_state.replay_idx = int(later[0] if len(later) > 0 else mismatches[0])
            st.rerun()
    with nav4:
        st.session_state.replay_idx = st.slider(
            "Flow index in current burst",
            min_value=0,
            max_value=max_i,
            value=st.session_state.replay_idx,
        )

    left_r, right_r = st.columns([1.35, 1.0])
    selected_row = r_df.iloc[st.session_state.replay_idx]
    true_lbl = int(selected_row["True_Label"])
    pred_lbl = int(selected_row["Pred_Label"])
    score_val = float(selected_row["Score"])
    score_lbl = str(selected_row["Score_Label"])

    with left_r:
        st.markdown('<div class="card-box"><b>Burst Verdict Stream (1 = DoS Attack, 0 = Benign)</b>', unsafe_allow_html=True)
        stream_plot = pd.DataFrame({
            "True Label": r_df["True_Label"].astype(int),
            f"{cur_model} Verdict": r_df["Pred_Label"].astype(int),
        })
        st.line_chart(stream_plot, use_container_width=True, height=210)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="card-box"><b>Flows in Current Replay Burst</b>', unsafe_allow_html=True)
        preview_cols = [
            c for c in [
                "Destination Port", "Flow Duration", "Avg Bwd Segment Size",
                "Packet Length Mean", "Bwd IAT Std"
            ] if c in r_df.columns
        ]
        tbl_view = r_df[preview_cols].copy()
        tbl_view["True"] = np.where(r_df["True_Label"] == 1, "DoS ATTACK", "BENIGN")
        tbl_view["Pred"] = np.where(r_df["Pred_Label"] == 1, "DoS ATTACK", "BENIGN")
        tbl_view["Match"] = np.where(r_df["True_Label"] == r_df["Pred_Label"], "✓", "✗")
        st.dataframe(tbl_view, use_container_width=True, height=230)
        st.markdown("</div>", unsafe_allow_html=True)

    with right_r:
        true_badge = '<span class="badge-dos">DoS ATTACK (1)</span>' if true_lbl == 1 else '<span class="badge-benign">BENIGN (0)</span>'
        pred_badge = '<span class="badge-dos">DoS ATTACK (1)</span>' if pred_lbl == 1 else '<span class="badge-benign">BENIGN (0)</span>'
        verdict_ok = "Match (Correct)" if true_lbl == pred_lbl else "Mismatch (Error)"

        st.markdown(
            f'<div class="card-box">'
            f'<b>Flow #{st.session_state.replay_idx} Inspector ({cur_model})</b><br><br>'
            f'True Label: {true_badge} &nbsp;&nbsp; Model Verdict: {pred_badge}<br>'
            f'<div class="small-muted" style="margin-top: 6px;">'
            f'Status: <b>{verdict_ok}</b> · {score_lbl}: <b>{score_val:.4f}</b>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="card-box"><b>Single-Flow "What-If" Perturbation</b>', unsafe_allow_html=True)
        mutated = selected_row[feature_names].copy()

        if "Destination Port" in mutated.index:
            mutated["Destination Port"] = st.number_input(
                "Destination Port",
                min_value=0,
                max_value=65535,
                value=int(mutated["Destination Port"]),
                step=1,
            )
        if "Flow Duration" in mutated.index:
            mutated["Flow Duration"] = st.number_input(
                "Flow Duration (µs)",
                value=float(mutated["Flow Duration"]),
                step=10000.0,
            )
        if "Avg Bwd Segment Size" in mutated.index:
            mutated["Avg Bwd Segment Size"] = st.number_input(
                "Avg Bwd Segment Size",
                value=float(mutated["Avg Bwd Segment Size"]),
                step=10.0,
            )
        if "Packet Length Mean" in mutated.index:
            mutated["Packet Length Mean"] = st.number_input(
                "Packet Length Mean",
                value=float(mutated["Packet Length Mean"]),
                step=10.0,
            )

        mut_df = pd.DataFrame([mutated], columns=feature_names)
        m_preds, m_scores, m_slabel, _ = score_flows(
            mut_df, cur_model, scaler, feature_names, models, gmm_dos_cluster
        )
        m_lbl_txt = "DoS ATTACK (1)" if int(m_preds[0]) == 1 else "BENIGN (0)"
        st.markdown(
            f'<div class="small-muted" style="margin-top: 8px;">'
            f'Perturbed Verdict: <b>{m_lbl_txt}</b> ({m_slabel}: <b>{float(m_scores[0]):.4f}</b>)'
            f'</div>',
            unsafe_allow_html=True,
        )
        st.markdown("</div>", unsafe_allow_html=True)

# =====================================================================
# VIEW 3: SIGNALS
# =====================================================================
elif active_tab == "Signals":
    st.markdown("#### Feature Drivers, Shortcut Risk & Limits of Static Importance")
    imp_df, metric_name = get_top_features(cur_model, feature_names, models, top_n=10)
    left_sig, right_sig = st.columns([1.35, 1.0])

    with left_sig:
        st.markdown(f'<div class="card-box"><b>Top-10 Features: {cur_model}</b>', unsafe_allow_html=True)
        if imp_df is not None:
            st.bar_chart(imp_df.set_index("Feature")["Importance"], use_container_width=True, height=340)
            st.dataframe(imp_df, use_container_width=True, hide_index=True, height=230)
        else:
            st.info(
                "Gaussian Mixture Model is unsupervised in this pipeline and does not expose supervised "
                "feature_importances_ or linear coefficients. Switch to XGBoost, Random Forest, "
                "LinearSVC, or Logistic Regression to inspect top-10 feature rankings."
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with right_sig:
        st.markdown(
            '<div class="card-box">'
            '<b>What the Rankings Show</b><br><br>'
            '<span class="small-muted">'
            '• <b>Tree ensembles (XGBoost & Random Forest):</b> Driven primarily by backward-direction and packet-size statistics '
            '(such as <i>Avg Bwd Segment Size</i>, <i>Packet Length Mean</i>, and backward byte/packet totals), alongside timing/activity features like <i>Bwd IAT Std</i>.<br><br>'
            '• <b>Linear models (LinearSVC & Logistic Regression):</b> <i>Destination Port</i> carries the largest standardized magnitude, '
            'making targeted-service port behavior a potential shortcut risk in a single-day capture.<br><br>'
            '• <b>Correlated & static limits:</b> Several CICFlowMeter packet-length features are correlated, and global importance shows '
            'average model behavior rather than per-flow SHAP attributions.'
            '</span></div>',
            unsafe_allow_html=True,
        )

# =====================================================================
# VIEW 4: MODELS & PIPELINE AUDIT
# =====================================================================
elif active_tab == "Models":
    st.markdown("#### Pipeline Stages, Anti-Leakage Controls & Model Configuration")
    stages = [
        ("1. Raw Capture", "691,406 flows", "Wednesday-workingHours.pcap_ISCX.csv"),
        ("2. Column Drops & ±inf/NaN", "0 rows dropped", "Identifiers & targeted length cols dropped before dedup"),
        ("3. Exact Deduplication", "610,492 clean rows", "80,914 exact duplicates (11.70%) removed; 75 features + Label"),
        ("4. Stratified 80/20 Split", "488,393 / 122,099", "SEED = 42, stratify=y (68.26% Benign / 31.74% DoS)"),
        ("5. Train-Only Scaling", "StandardScaler", "Fitted on X_train only, then applied to X_test"),
        ("6. Cost-Sensitive Fit", "No SMOTE used", "class_weight='balanced' & XGBoost scale_pos_weight = 2.1508"),
    ]

    for row_start in range(0, len(stages), 3):
        cols_st = st.columns(3)
        for idx_offset in range(3):
            title, big_val, desc = stages[row_start + idx_offset]
            with cols_st[idx_offset]:
                st.markdown(
                    f'<div class="kpi-card" style="margin-bottom: 12px;">'
                    f'<div class="kpi-label">{title}</div>'
                    f'<div class="kpi-value" style="font-size: 1.2rem;">{big_val}</div>'
                    f'<div class="small-muted" style="margin-top: 4px;">{desc}</div></div>',
                    unsafe_allow_html=True,
                )

    st.markdown('<div class="card-box"><b>Model Configurations & Complexity Summary</b>', unsafe_allow_html=True)
    st.dataframe(FULL_TEST_BENCHMARK, use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

# =====================================================================
# VIEW 5: PRACTICE ("BEAT THE IDS")
# =====================================================================
elif active_tab == "Practice":
    st.markdown("#### Beat the IDS — Interactive Flow Challenge")
    p_row = st.session_state.practice_row
    p_df_single = pd.DataFrame([p_row[feature_names]], columns=feature_names)
    xgb_name_used = "XGBoost" if "XGBoost" in models else cur_model
    xgb_pred_arr, xgb_score_arr, xgb_slabel, _ = score_flows(
        p_df_single, xgb_name_used, scaler, feature_names, models, gmm_dos_cluster
    )
    xgb_pred = int(xgb_pred_arr[0])
    xgb_score = float(xgb_score_arr[0])
    true_ans = int(p_row["True_Label"])

    left_p, right_p = st.columns([1.4, 1.0])

    with left_p:
        st.markdown('<div class="card-box"><b>Observed Flow Features (Answer Hidden Until Guess)</b>', unsafe_allow_html=True)
        inspect_cols = [
            c for c in [
                "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
                "Packet Length Mean", "Avg Bwd Segment Size", "Bwd IAT Std", "Fwd IAT Total"
            ] if c in p_row.index
        ]
        feat_table = pd.DataFrame({
            "Feature": inspect_cols,
            "Flow Value": [p_row[c] for c in inspect_cols],
        })
        st.dataframe(feat_table, use_container_width=True, hide_index=True, height=315)

        b1, b2, b3 = st.columns(3)
        if b1.button("Guess: BENIGN (0)", use_container_width=True, disabled=(st.session_state.practice_choice is not None)):
            st.session_state.practice_choice = 0
            st.session_state.practice_stats["rounds"] += 1
            if 0 == true_ans:
                st.session_state.practice_stats["user_correct"] += 1
                st.session_state.practice_stats["streak"] += 1
                st.session_state.practice_stats["best"] = max(
                    st.session_state.practice_stats["best"], st.session_state.practice_stats["streak"]
                )
            else:
                st.session_state.practice_stats["streak"] = 0
            if xgb_pred == true_ans:
                st.session_state.practice_stats["model_correct"] += 1
            st.rerun()

        if b2.button("Guess: DoS ATTACK (1)", type="primary", use_container_width=True, disabled=(st.session_state.practice_choice is not None)):
            st.session_state.practice_choice = 1
            st.session_state.practice_stats["rounds"] += 1
            if 1 == true_ans:
                st.session_state.practice_stats["user_correct"] += 1
                st.session_state.practice_stats["streak"] += 1
                st.session_state.practice_stats["best"] = max(
                    st.session_state.practice_stats["best"], st.session_state.practice_stats["streak"]
                )
            else:
                st.session_state.practice_stats["streak"] = 0
            if xgb_pred == true_ans:
                st.session_state.practice_stats["model_correct"] += 1
            st.rerun()

        if b3.button("Next Flow", use_container_width=True):
            st.session_state.practice_row = sample_df.sample(n=1).iloc[0]
            st.session_state.practice_choice = None
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

    with right_p:
        ps = st.session_state.practice_stats
        st.markdown(
            f'<div class="card-box"><b>Scoreboard</b><br><br>'
            f'Rounds Played: <b>{ps["rounds"]}</b> · '
            f'Your Correct: <b>{ps["user_correct"]}</b> · '
            f'{xgb_name_used} Correct: <b>{ps["model_correct"]}</b><br>'
            f'<span class="small-muted">Current streak: {ps["streak"]} · Best streak: {ps["best"]}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        if st.session_state.practice_choice is not None:
            guess_txt = "DoS ATTACK (1)" if st.session_state.practice_choice == 1 else "BENIGN (0)"
            true_txt = "DoS ATTACK (1)" if true_ans == 1 else "BENIGN (0)"
            xgb_txt = "DoS ATTACK (1)" if xgb_pred == 1 else "BENIGN (0)"
            st.markdown(
                f'<div class="card-box">'
                f'<b>Round Result</b><br><br>'
                f'• Your Guess: <b>{guess_txt}</b><br>'
                f'• {xgb_name_used} Prediction: <b>{xgb_txt}</b> ({xgb_slabel}: {xgb_score:.4f})<br>'
                f'• True Ground Truth: <b>{true_txt}</b>'
                f'</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="card-box"><span class="small-muted">Select a guess on the left to reveal the model prediction and ground truth label.</span></div>',
                unsafe_allow_html=True,
            )

# =====================================================================
# VIEW 6: ABOUT
# =====================================================================
elif active_tab == "About":
    st.markdown("#### About This Project")
    a1, a2, a3 = st.columns(3)
    with a1:
        st.markdown(
            '<div class="card-box">'
            '<b>The Problem</b><br><br>'
            '<span class="small-muted">'
            'Application-layer DoS attacks (DoS Hulk, GoldenEye, Slowloris, Slowhttptest) often use syntactically valid '
            'protocol requests over standard connections, making flow-level statistical patterns essential. '
            'Duplicate flows, shortcut features, and class imbalance (~2.15:1 Benign to DoS) can distort evaluation if mishandled.'
            '</span></div>',
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            '<div class="card-box">'
            '<b>What Was Built & Found</b><br><br>'
            '<span class="small-muted">'
            'A solo leakage-aware, cost-weighted pipeline on CICIDS2017 Wednesday (610,492 deduplicated rows, 75 numeric features) '
            'comparing Logistic Regression, LinearSVC, Random Forest, XGBoost, and an unsupervised GMM. '
            'XGBoost achieved the top DoS F1 (0.9997; 5 FNs, 18 FPs) with 30.09 s training time and 3.73 MB traced memory.'
            '</span></div>',
            unsafe_allow_html=True,
        )
    with a3:
        st.markdown(
            '<div class="card-box">'
            '<b>Scope & Limitations</b><br><br>'
            '<span class="small-muted">'
            'Results come from a single-day Wednesday capture using a single 80/20 stratified split (SEED = 42), fixed '
            'hyperparameters, and a simulated flow workbench rather than a live packet sniffer or cross-day deployment.'
            '</span></div>',
            unsafe_allow_html=True,
        )
        """
Set-Location -Path "D:\coding\Project\dos_ids_demo"
python -m streamlit run app.py
        """