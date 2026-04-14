"""
app.py
------
Streamlit web application for the Mule Account Fraud Detection System.

Run with:
    streamlit run app.py

Features
--------
• Upload a transaction CSV
• Summary metrics dashboard
• Risk table with colour-coded labels
• Risk distribution bar chart
• Top suspicious accounts chart
• CSV export of results
"""

import io
import sys
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ── Make sibling packages importable regardless of cwd ──────────────────────
sys.path.insert(0, os.path.dirname(__file__))

from utils.features import preprocess, engineer_features
from model.detector  import MuleDetector


# ── Page configuration ───────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "Mule Account Detector",
    page_icon   = "🔍",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS – clean banking aesthetic ─────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }

    /* Sidebar */
    [data-testid="stSidebar"] { background: #0d1117; }
    [data-testid="stSidebar"] * { color: #c9d1d9 !important; }

    /* Metric cards */
    [data-testid="metric-container"] {
        background: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 16px 20px;
    }

    /* Risk label badges */
    .badge-high   { background:#ff4d4f22; color:#ff4d4f; border:1px solid #ff4d4f55;
                    padding:2px 10px; border-radius:20px; font-size:0.78rem; font-weight:600; }
    .badge-medium { background:#faad1422; color:#faad14; border:1px solid #faad1455;
                    padding:2px 10px; border-radius:20px; font-size:0.78rem; font-weight:600; }
    .badge-low    { background:#52c41a22; color:#52c41a; border:1px solid #52c41a55;
                    padding:2px 10px; border-radius:20px; font-size:0.78rem; font-weight:600; }

    /* Header strip */
    .page-header {
        background: linear-gradient(135deg, #0d1117 0%, #161b22 100%);
        border-bottom: 1px solid #30363d;
        padding: 24px 32px;
        margin: -1rem -1rem 2rem -1rem;
    }
    .page-header h1 { color:#58a6ff; font-family:'IBM Plex Mono',monospace;
                      font-size:1.6rem; margin:0; }
    .page-header p  { color:#8b949e; margin:4px 0 0 0; font-size:0.9rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Header ────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="page-header">
      <h1>🕵️ Mule Account Fraud Detection System Using ML</h1>
      <p> anomaly detection · Isolation Forest · Final Year Project</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")

    contamination = st.slider(
        "Expected fraud rate (%)",
        min_value=5, max_value=40, value=15, step=1,
        help="Percentage of accounts expected to be suspicious (contamination parameter).",
    ) / 100

    n_estimators = st.select_slider(
        "Number of trees",
        options=[50, 100, 150, 200, 300],
        value=200,
        help="More trees → more stable scores but slower training.",
    )

    st.markdown("---")
    st.markdown("### 📊 Risk Thresholds")
    st.markdown("- 🔴 **High Risk**: 70–100")
    st.markdown("- 🟡 **Medium Risk**: 40–69")
    st.markdown("- 🟢 **Low Risk**: 0–39")

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown(
        "Uses **Isolation Forest** to detect accounts with unusual "
        "transaction patterns without requiring labelled data."
    )


# ── File upload ───────────────────────────────────────────────────────────────
st.markdown("### 📂 Upload Transaction Data")

uploaded_file = st.file_uploader(
    "Upload a CSV file with columns: account_id, transaction_amount, timestamp, receiver_id",
    type=["csv"],
)

use_demo = st.checkbox("Use built-in demo dataset instead", value=False)


# ── Helper: load data ─────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_demo() -> pd.DataFrame:
    """Generate and return the synthetic demo dataset."""
    # Import here so the app works even if data/ is not in sys.path
    from data.generate_data import generate_dataset
    import tempfile, os
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "txns.csv")
        df   = generate_dataset(n_normal=200, n_mule=40, output_path=path)
    return df


# ── Main pipeline ─────────────────────────────────────────────────────────────
df_raw = None

if use_demo:
    with st.spinner("Generating demo dataset …"):
        df_raw = load_demo()
    st.success(f"Demo dataset loaded — {len(df_raw):,} transactions across {df_raw['account_id'].nunique()} accounts.")

elif uploaded_file is not None:
    try:
        df_raw = pd.read_csv(uploaded_file)
        st.success(f"File uploaded — {len(df_raw):,} rows detected.")
    except Exception as e:
        st.error(f"Could not read CSV: {e}")


if df_raw is not None:
    # ── Validate columns ──────────────────────────────────────────────────────
    required_cols = {"account_id", "transaction_amount", "timestamp", "receiver_id"}
    missing_cols  = required_cols - set(df_raw.columns)
    if missing_cols:
        st.error(f"CSV is missing required columns: {missing_cols}")
        st.stop()

    # ── Run pipeline ──────────────────────────────────────────────────────────
    with st.spinner("Processing transactions and training model …"):
        df_clean   = preprocess(df_raw)
        features   = engineer_features(df_clean)
        detector   = MuleDetector(n_estimators=n_estimators, contamination=contamination)
        results    = detector.fit_predict(features)

    # ── Summary metrics ───────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📈 Summary Metrics")

    total_accounts   = len(results)
    high_risk_count  = (results["risk_label"] == "High Risk").sum()
    medium_risk_count= (results["risk_label"] == "Medium Risk").sum()
    low_risk_count   = (results["risk_label"] == "Low Risk").sum()
    avg_risk         = results["risk_score"].mean()

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Accounts",   f"{total_accounts:,}")
    col2.metric("🔴 High Risk",      f"{high_risk_count:,}",
                delta=f"{high_risk_count/total_accounts*100:.1f}%", delta_color="inverse")
    col3.metric("🟡 Medium Risk",    f"{medium_risk_count:,}")
    col4.metric("🟢 Low Risk",       f"{low_risk_count:,}")
    col5.metric("Avg Risk Score",    f"{avg_risk:.1f}/100")

    # ── Charts ────────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 📊 Visualisations")

    chart_col1, chart_col2 = st.columns(2)

    # Chart 1: Risk distribution
    with chart_col1:
        st.markdown("#### Risk Label Distribution")
        label_counts = results["risk_label"].value_counts().reset_index()
        label_counts.columns = ["Risk Label", "Count"]

        colour_map = {
            "High Risk":   "#ff4d4f",
            "Medium Risk": "#faad14",
            "Low Risk":    "#52c41a",
        }
        fig_dist = px.bar(
            label_counts,
            x="Risk Label",
            y="Count",
            color="Risk Label",
            color_discrete_map=colour_map,
            text="Count",
            template="plotly_dark",
        )
        fig_dist.update_traces(textposition="outside")
        fig_dist.update_layout(
            showlegend=False,
            plot_bgcolor="#161b22",
            paper_bgcolor="#161b22",
            font_color="#c9d1d9",
            xaxis=dict(gridcolor="#30363d"),
            yaxis=dict(gridcolor="#30363d"),
        )
        st.plotly_chart(fig_dist, use_container_width=True)

    # Chart 2: Top 15 suspicious accounts
    with chart_col2:
        st.markdown("#### Top 15 Suspicious Accounts")
        top15 = results.head(15).copy()
        colour_list = [
            colour_map.get(lbl, "#888") for lbl in top15["risk_label"]
        ]
        fig_top = go.Figure(go.Bar(
            x=top15["risk_score"],
            y=top15["account_id"],
            orientation="h",
            marker_color=colour_list,
            text=top15["risk_score"],
            textposition="outside",
        ))
        fig_top.update_layout(
            xaxis_title="Risk Score",
            yaxis=dict(autorange="reversed", gridcolor="#30363d"),
            xaxis=dict(range=[0, 110], gridcolor="#30363d"),
            plot_bgcolor="#161b22",
            paper_bgcolor="#161b22",
            font_color="#c9d1d9",
        )
        st.plotly_chart(fig_top, use_container_width=True)

    # Chart 3: Risk score histogram
    st.markdown("#### Risk Score Distribution Across All Accounts")
    fig_hist = px.histogram(
        results,
        x="risk_score",
        nbins=20,
        color="risk_label",
        color_discrete_map=colour_map,
        labels={"risk_score": "Risk Score", "count": "Accounts"},
        template="plotly_dark",
        barmode="overlay",
        opacity=0.8,
    )
    fig_hist.update_layout(
        plot_bgcolor="#161b22",
        paper_bgcolor="#161b22",
        font_color="#c9d1d9",
        xaxis=dict(gridcolor="#30363d"),
        yaxis=dict(gridcolor="#30363d"),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    # ── Results Table ─────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 🗂️ Account Risk Table")

    # Filter controls
    filter_col1, filter_col2 = st.columns([2, 3])
    with filter_col1:
        selected_labels = st.multiselect(
            "Filter by risk label",
            options=["High Risk", "Medium Risk", "Low Risk"],
            default=["High Risk", "Medium Risk", "Low Risk"],
        )
    filtered = results[
        (results["risk_label"].isin(selected_labels))
    ]

    st.caption(f"Showing {len(filtered):,} of {len(results):,} accounts")

    # Display columns
    display_cols = [
        "account_id", "risk_score", "risk_label",
        "total_transactions", "total_amount", "avg_amount",
        "unique_receivers", "night_txn_ratio", "txn_per_hour",
    ]
    
    def _color_risk_label(val):
        if val == "High Risk":
            return "color: #ff4d4f; font-weight: 600;"
        elif val == "Medium Risk":
            return "color: #faad14; font-weight: 600;"
        elif val == "Low Risk":
            return "color: #52c41a; font-weight: 600;"
        return ""

    styled_df = (
        filtered[display_cols]
        .style
        .applymap(_color_risk_label, subset=["risk_label"])
        .format({
            "risk_score":        "{:.0f}",
            "total_amount":      "{:,.2f}",
            "avg_amount":        "{:,.2f}",
            "night_txn_ratio":   "{:.2%}",
            "txn_per_hour":      "{:.3f}",
        })
    )

    st.dataframe(styled_df, use_container_width=True, height=420)

    # ── Feature Explorer ──────────────────────────────────────────────────────
    with st.expander("🔬 Feature Explorer — Full Data"):
        st.dataframe(filtered, use_container_width=True)

    # ── CSV Export ────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### 💾 Export Results")

    csv_buffer = io.StringIO()
    results.to_csv(csv_buffer, index=False)
    csv_bytes = csv_buffer.getvalue().encode("utf-8")

    st.download_button(
        label     = "⬇️  Download Full Results CSV",
        data      = csv_bytes,
        file_name = "mule_detection_results.csv",
        mime      = "text/csv",
    )

    high_risk_only = results[results["risk_label"] == "High Risk"]
    if not high_risk_only.empty:
        csv_hr = high_risk_only.to_csv(index=False).encode("utf-8")
        st.download_button(
            label     = "⬇️  Download High-Risk Accounts Only",
            data      = csv_hr,
            file_name = "high_risk_accounts.csv",
            mime      = "text/csv",
        )

else:
    # ── Landing state ─────────────────────────────────────────────────────────
    st.info(
        "👆 Upload a CSV file or enable the **demo dataset** checkbox above to begin."
    )

    with st.expander("📋 Expected CSV Format"):
        sample = pd.DataFrame({
            "account_id":         ["ACCT_001", "ACCT_001", "ACCT_002"],
            "transaction_amount": [1500.00, 2300.50, 75.00],
            "timestamp":          ["2024-01-01 14:22:00",
                                   "2024-01-01 23:45:00",
                                   "2024-01-02 09:10:00"],
            "receiver_id":        ["RCV_8821", "RCV_8821", "RCV_4412"],
        })
        st.dataframe(sample, use_container_width=True)

    with st.expander("🧠 How the Detection Works"):
        st.markdown(
            """
            **1. Feature Engineering**
            Raw transactions are aggregated per account into 10 behavioural
            features: transaction volume, amount statistics, receiver
            concentration, time-span, velocity, and night-activity ratio.

            **2. Normalisation**
            All features are scaled to [0, 1] using MinMaxScaler so that
            no single feature dominates the model.

            **3. Isolation Forest**
            The model randomly partitions the feature space using decision
            trees.  Anomalous accounts (mule-like) are easier to isolate
            and receive shorter average path lengths, translating to a
            higher risk score.

            **4. Risk Scoring**
            Raw anomaly scores are linearly mapped to a 0–100 scale and
            grouped into Low / Medium / High risk bands.
            """
        )
