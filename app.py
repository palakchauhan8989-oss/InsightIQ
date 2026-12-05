import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import google.generativeai as genai
from ml_engine import auto_clean_data, forecast_metric, detect_anomalies
from report_gen import create_pdf_report

st.set_page_config(
    page_title="InsightIQ | Automated BI & Analytics",
    layout="wide",
    page_icon="📊",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .stApp {
        background: radial-gradient(circle at top left, #112A4E 0%, #071325 55%, #050D1A 100%);
        color: #E8F1FF;
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(16, 38, 72, 0.92) 0%, rgba(10, 24, 48, 0.95) 100%);
        border: 1px solid rgba(0, 229, 255, 0.25);
        border-radius: 16px;
        padding: 22px 26px;
        margin-bottom: 18px;
        box-shadow: 0 12px 30px rgba(0, 0, 0, 0.35);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(0, 229, 255, 0.14);
        color: #00E5FF;
        border: 1px solid rgba(0, 229, 255, 0.35);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.4px;
        margin-bottom: 8px;
    }
    .hero-title {
        font-size: 30px;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0 0 6px 0;
    }
    .hero-sub {
        color: #A8C0E0;
        font-size: 14px;
        margin: 0;
    }
    div[data-testid="metric-container"] {
        background: rgba(15, 35, 66, 0.85);
        border: 1px solid rgba(0, 229, 255, 0.2);
        padding: 16px 18px;
        border-radius: 14px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-2px);
        border-color: #00E5FF;
    }
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        border: 1px solid rgba(0, 229, 255, 0.35);
        transition: all 0.2s ease;
    }
    .stButton > button:hover {
        border-color: #00E5FF;
        box-shadow: 0 0 14px rgba(0, 229, 255, 0.25);
    }
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 14px;
    }
    </style>
""", unsafe_allow_html=True)

def ask_gemini(key, prompt_text):
    genai.configure(api_key=key.strip())
    last_err = ""
    for model_name in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]:
        try:
            m = genai.GenerativeModel(model_name)
            resp = m.generate_content(prompt_text)
            if getattr(resp, "text", None):
                return resp.text
        except Exception as e:
            last_err = f"{model_name}: {str(e)}"
            continue
    return f"⚠️ Gemini API Error: {last_err}"

st.markdown("""
    <div class="hero-card">
        <div class="hero-badge">⚡ AUTOMATED BUSINESS INTELLIGENCE</div>
        <div class="hero-title">InsightIQ Analytics Studio</div>
        <div class="hero-sub">One-click data health & cleaning, interactive Plotly intelligence, ML forecasting, anomaly alerts, and AI executive strategy.</div>
    </div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Control Center")
    secret_key = ""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""
    api_key = st.text_input("Gemini API Key", type="password", value=secret_key, placeholder="Paste your API key...")
    uploaded_file = st.file_uploader("Upload Dataset (CSV / Excel)", type=["csv", "xlsx"])
    if st.button("🚀 Load Sample Business Data", use_container_width=True):
        st.session_state["use_sample"] = True
        st.session_state.pop("df", None)
        st.rerun()

@st.cache_data
def get_sample_data():
    np.random.seed(42)
    dates = pd.date_range(start="2025-01-01", periods=150)
    rev = np.random.randint(15000, 45000, 150)
    rev[25] = 115000
    rev[98] = 120000
    cost = np.random.randint(8000, 25000, 150)
    return pd.DataFrame({
        "Date": dates,
        "Region": np.random.choice(["North", "South", "East", "West"], 150),
        "Category": np.random.choice(["Cloud Services", "Hardware", "SaaS Licenses", "Consulting"], 150),
        "Revenue": rev,
        "Cost": cost,
        "Profit": rev - cost,
        "Units_Sold": np.random.randint(20, 250, 150)
    })

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file) if uploaded_file.name.lower().endswith(".csv") else pd.read_excel(uploaded_file)
    st.session_state["df"] = raw_df
elif st.session_state.get("use_sample") and "df" not in st.session_state:
    st.session_state["df"] = get_sample_data()

if "df" in st.session_state:
    base_df = st.session_state["df"].copy()
    numeric_all = base_df.select_dtypes(include=np.number).columns.tolist()
    cat_all = [c for c in base_df.select_dtypes(exclude=np.number).columns.tolist() if "date" not in c.lower()]

    filtered_df = base_df.copy()
    with st.sidebar:
        if cat_all:
            st.markdown("---")
            st.markdown("### 🎯 Dynamic Filters")
            filter_col = st.selectbox("Filter Column", ["None"] + cat_all)
            if filter_col != "None":
                options = sorted(filtered_df[filter_col].dropna().astype(str).unique().tolist())
                selected_vals = st.multiselect(f"Select {filter_col}", options, default=options)
                if selected_vals:
                    filtered_df = filtered_df[filtered_df[filter_col].astype(str).isin(selected_vals)]

    df = filtered_df
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    missing_pct = (df.isnull().sum().sum() / max(df.size, 1)) * 100
    health_score = round(max(0.0, 100.0 - missing_pct), 1)

    head_l, head_r1, head_r2 = st.columns([4, 1.2, 1.2])
    with head_l:
        st.markdown("### 📌 Executive KPI Overview")
    with head_r1:
        if st.button("🧹 Auto-Clean", use_container_width=True):
            st.session_state["df"] = auto_clean_data(base_df)
            st.rerun()
    with head_r2:
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Export CSV", data=csv_bytes, file_name="InsightIQ_Data.csv", mime="text/csv", use_container_width=True)

    k1, k2, k3, k4 = st.columns(4)
    kpi_dict = {
        "Total Records": f"{len(df):,}",
        "Data Health Score": f"{health_score}%"
    }
    k1.metric("Total Records", kpi_dict["Total Records"], delta=f"{len(df.columns)} Columns")
    k2.metric("Data Health Score", kpi_dict["Data Health Score"], delta="Clean Ready" if health_score == 100 else "Needs Cleaning")

    if len(numeric_cols) >= 1:
        val1 = f"{df[numeric_cols[0]].sum():,.0f}"
        kpi_dict[f"Total {numeric_cols[0]}"] = val1
        k3.metric(f"Total {numeric_cols[0]}", val1)
    if len(numeric_cols) >= 2:
        val2 = f"{df[numeric_cols[1]].mean():,.1f}"
        kpi_dict[f"Avg {numeric_cols[1]}"] = val2
        k4.metric(f"Avg {numeric_cols[1]}", val2)

    st.markdown("")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Interactive BI",
        "🔮 ML Forecast & Anomalies",
        "🎛️ What-If Simulator",
        "🤖 AI Summary & PDF",
        "💬 Chat with Data"
    ])

    with tab1:
        if cat_cols and numeric_cols:
            ctrl1, ctrl2 = st.columns(2)
            with ctrl1:
                x_col = st.selectbox("Dimension (Category)", cat_cols)
            with ctrl2:
                y_col = st.selectbox("Measure (Metric)", numeric_cols)

            agg_df = df.groupby(x_col, as_index=False)[y_col].sum().sort_values(y_col, ascending=False)

            c1, c2 = st.columns(2)
            with c1:
                fig_bar = px.bar(
                    agg_df,
                    x=x_col,
                    y=y_col,
                    color=x_col,
                    text_auto=".2s",
                    title=f"Total {y_col} by {x_col}",
                    template="plotly_dark"
                )
                fig_bar.update_layout(
                    paper_bgcolor="rgba(15,35,66,0.65)",
                    plot_bgcolor="rgba(10,24,48,0.65)",
                    margin=dict(t=45, b=20, l=10, r=10),
                    showlegend=False
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with c2:
                fig_pie = px.pie(
                    agg_df,
                    names=x_col,
                    values=y_col,
                    hole=0.48,
                    title=f"{y_col} Share Breakdown",
                    template="plotly_dark"
                )
                fig_pie.update_layout(
                    paper_bgcolor="rgba(15,35,66,0.65)",
                    margin=dict(t=45, b=20, l=10, r=10)
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            date_cols = [c for c in df.columns if "date" in c.lower() or "time" in c.lower()]
            if date_cols:
                t_df = df.copy()
                t_df[date_cols[0]] = pd.to_datetime(t_df[date_cols[0]], errors="coerce")
                t_df = t_df.dropna(subset=[date_cols[0]]).sort_values(date_cols[0])
                fig_line = px.line(
                    t_df,
                    x=date_cols[0],
                    y=y_col,
                    markers=True,
                    title=f"{y_col} Trend Over Time",
                    template="plotly_dark"
                )
                fig_line.update_traces(line=dict(color="#00E5FF", width=2.5))
                fig_line.update_layout(
                    paper_bgcolor="rgba(15,35,66,0.65)",
                    plot_bgcolor="rgba(10,24,48,0.65)",
                    margin=dict(t=45, b=20, l=10, r=10)
                )
                st.plotly_chart(fig_line, use_container_width=True)

        with st.expander("🔍 Explore Dataset Preview"):
            st.dataframe(df, use_container_width=True, height=280)

    with tab2:
        if numeric_cols:
            m_col1, m_col2 = st.columns(2)
            with m_col1:
                target_ml = st.selectbox("Select Metric for ML Analysis", numeric_cols, key="ml_metric")
            with m_col2:
                date_candidates = [c for c in df.columns if "date" in c.lower() or "time" in c.lower()]
                forecast_days = st.slider("Forecast Horizon (Days)", 7, 90, 30)

            if date_candidates:
                date_col = st.selectbox("Select Date Column", date_candidates)
                fc_df = forecast_metric(df, date_col, target_ml, forecast_days)
                if fc_df is not None:
                    fig_fc = px.line(
                        fc_df,
                        x=date_col,
                        y=target_ml,
                        color="Type",
                        title=f"{forecast_days}-Day Predictive Forecast: {target_ml}",
                        template="plotly_dark"
                    )
                    fig_fc.update_layout(
                        paper_bgcolor="rgba(15,35,66,0.65)",
                        plot_bgcolor="rgba(10,24,48,0.65)"
                    )
                    st.plotly_chart(fig_fc, use_container_width=True)

            anomalies = detect_anomalies(df, target_ml)
            st.markdown(f"#### 🚨 Anomaly Detection ({len(anomalies)} unusual spikes/drops)")
            if not anomalies.empty:
                st.dataframe(anomalies, use_container_width=True)
            else:
                st.success("No extreme statistical anomalies (|Z| > 2.5) detected in this metric.")

    with tab3:
        if numeric_cols:
            sim_col = st.selectbox("Select Metric to Simulate", numeric_cols, key="sim_col")
            pct_change = st.slider("Projected Growth / Optimization (%)", -50, 150, 20)
            base_total = float(df[sim_col].sum())
            new_total = base_total * (1 + pct_change / 100.0)
            diff_val = new_total - base_total

            s1, s2, s3 = st.columns(3)
            s1.metric("Current Baseline", f"{base_total:,.0f}")
            s2.metric("Projected Total", f"{new_total:,.0f}", f"{pct_change:+}%")
            s3.metric("Net Impact", f"{diff_val:+,.0f}")

    with tab4:
        if "ai_summary" not in st.session_state:
            st.session_state["ai_summary"] = "Click **Generate Executive Insights** to create an AI-powered business briefing."

        b1, b2 = st.columns([1.4, 1.6])
        with b1:
            if st.button("✨ Generate Executive Insights", use_container_width=True):
                if not api_key:
                    st.error("Please enter your Gemini API Key in the sidebar first.")
                else:
                    prompt = (
                        "Act as a senior business intelligence strategist. Analyze this dataset summary and give:\n"
                        "1) 4 sharp executive insights with exact numbers\n"
                        "2) 3 concrete strategic actions\n\n"
                        f"Columns: {list(df.columns)}\n"
                        f"Stats:\n{df.describe().to_string()}"
                    )
                    with st.spinner("Generating executive strategy..."):
                        st.session_state["ai_summary"] = ask_gemini(api_key, prompt)

        with b2:
            pdf_bytes = create_pdf_report(kpi_dict, st.session_state["ai_summary"])
            st.download_button(
                "📥 Download Executive PDF Report",
                data=pdf_bytes,
                file_name="InsightIQ_Executive_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        st.markdown("---")
        st.markdown(st.session_state["ai_summary"])

    with tab5:
        query = st.text_input("Ask a question about your dataset", placeholder="e.g., Which category has the highest total revenue and average cost?")
        if query:
            if not api_key:
                st.error("Please enter your Gemini API Key in the sidebar first.")
            else:
                chat_prompt = (
                    f"Dataset Columns: {list(df.columns)}\n"
                    f"Sample Rows:\n{df.head(15).to_string()}\n"
                    f"Summary Stats:\n{df.describe().to_string()}\n"
                    f"User Question: {query}\n"
                    "Answer clearly and concisely using exact figures from the data."
                )
                with st.spinner("Analyzing data..."):
                    st.markdown(ask_gemini(api_key, chat_prompt))
else:
    st.info("👈 Start by uploading a **CSV / Excel** file in the sidebar or clicking **Load Sample Business Data**.")
