import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import google.generativeai as genai
from ml_engine import auto_clean_data, forecast_metric, detect_anomalies
from report_gen import create_pdf_report

st.set_page_config(page_title="InsightIQ | Automated BI", layout="wide", page_icon="📊")

st.markdown("""
    <style>
    div[data-testid="metric-container"] {
        background-color: #112240;
        border: 1px solid #233554;
        padding: 15px;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

def ask_gemini(key, prompt_text):
    genai.configure(api_key=key)
    for model_name in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]:
        try:
            m = genai.GenerativeModel(model_name)
            return m.generate_content(prompt_text).text
        except Exception:
            continue
    return "⚠️ Gemini API call failed. Please verify your API key in Google AI Studio (usually starts with AIza)."

st.title("📊 InsightIQ: Automated Data Analysis & Business Intelligence")
st.caption("Upload raw business data for automated cleaning, forecasting, anomaly detection, and AI strategy.")

with st.sidebar:
    st.header("⚙️ Control Panel")
    api_key = st.text_input("Gemini API Key", type="password", value=st.secrets.get("GEMINI_API_KEY", ""))
    uploaded_file = st.file_uploader("Upload Dataset (CSV / Excel)", type=["csv", "xlsx"])
    if st.button("Load Sample Business Data"):
        st.session_state["use_sample"] = True

@st.cache_data
def get_sample_data():
    np.random.seed(42)
    dates = pd.date_range(start="2025-01-01", periods=150)
    rev = np.random.randint(15000, 45000, 150)
    rev[25] = 115000
    rev[98] = 120000
    return pd.DataFrame({
        "Date": dates,
        "Region": np.random.choice(["North", "South", "East", "West"], 150),
        "Category": np.random.choice(["Cloud Services", "Hardware", "SaaS Licenses", "Consulting"], 150),
        "Revenue": rev,
        "Cost": np.random.randint(8000, 25000, 150),
        "Units_Sold": np.random.randint(20, 250, 150)
    })

if uploaded_file:
    raw_df = pd.read_csv(uploaded_file) if uploaded_file.name.endswith(".csv") else pd.read_excel(uploaded_file)
    st.session_state["df"] = raw_df
elif st.session_state.get("use_sample") and "df" not in st.session_state:
    st.session_state["df"] = get_sample_data()

if "df" in st.session_state:
    df = st.session_state["df"]
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    missing_pct = (df.isnull().sum().sum() / df.size) * 100
    health_score = round(100 - missing_pct, 1)

    c_top1, c_top2 = st.columns([4, 1])
    with c_top1:
        st.subheader("📌 Executive KPIs")
    with c_top2:
        if st.button("🧹 Auto-Clean Data"):
            st.session_state["df"] = auto_clean_data(df)
            st.rerun()

    kpi_cols = st.columns(4)
    kpi_dict = {
        "Total Records": f"{len(df):,}",
        "Data Health Score": f"{health_score}%"
    }
    kpi_cols[0].metric("Total Records", kpi_dict["Total Records"])
    kpi_cols[1].metric("Data Health Score", kpi_dict["Data Health Score"])

    if len(numeric_cols) >= 1:
        val1 = f"{df[numeric_cols[0]].sum():,.0f}"
        kpi_dict[f"Total {numeric_cols[0]}"] = val1
        kpi_cols[2].metric(f"Total {numeric_cols[0]}", val1)
    if len(numeric_cols) >= 2:
        val2 = f"{df[numeric_cols[1]].mean():,.1f}"
        kpi_dict[f"Avg {numeric_cols[1]}"] = val2
        kpi_cols[3].metric(f"Avg {numeric_cols[1]}", val2)

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 Interactive BI Charts",
        "🔮 ML Forecast & Anomalies",
        "🎛️ What-If Simulator",
        "🤖 AI Summary & PDF",
        "💬 Chat with Data"
    ])

    with tab1:
        if cat_cols and numeric_cols:
            col1, col2 = st.columns(2)
            with col1:
                x_col = st.selectbox("Dimension (Category)", cat_cols)
                y_col = st.selectbox("Measure (Metric)", numeric_cols)
                fig_bar = px.bar(df, x=x_col, y=y_col, color=x_col, title=f"{y_col} across {x_col}", template="plotly_dark")
                st.plotly_chart(fig_bar, use_container_width=True)
            with col2:
                fig_pie = px.pie(df, names=x_col, values=y_col, hole=0.45, title=f"{y_col} Share", template="plotly_dark")
                st.plotly_chart(fig_pie, use_container_width=True)
        with st.expander("🔍 Inspect Raw / Cleaned Dataset"):
            st.dataframe(df, use_container_width=True)

    with tab2:
        if numeric_cols:
            target_ml = st.selectbox("Select Metric for ML Analysis", numeric_cols, key="ml_metric")
            date_candidates = [c for c in df.columns if "date" in c.lower() or "time" in c.lower()]
            if date_candidates:
                date_col = st.selectbox("Select Date Column", date_candidates)
                forecast_days = st.slider("Forecast Horizon (Days)", 7, 90, 30)
                fc_df = forecast_metric(df, date_col, target_ml, forecast_days)
                if fc_df is not None:
                    fig_fc = px.line(fc_df, x=date_col, y=target_ml, color="Type", title=f"{forecast_days}-Day Predictive Forecast: {target_ml}", template="plotly_dark")
                    st.plotly_chart(fig_fc, use_container_width=True)
            anomalies = detect_anomalies(df, target_ml)
            st.subheader(f"🚨 Detected Anomalies ({len(anomalies)} unusual spikes/drops)")
            if not anomalies.empty:
                st.dataframe(anomalies, use_container_width=True)
            else:
                st.success("No extreme statistical anomalies detected in this metric.")

    with tab3:
        if numeric_cols:
            sim_col = st.selectbox("Metric to Simulate", numeric_cols, key="sim_col")
            pct_change = st.slider("Adjust Growth / Efficiency (%)", -50, 150, 20)
            base_total = df[sim_col].sum()
            new_total = base_total * (1 + pct_change / 100)
            c_s1, c_s2 = st.columns(2)
            c_s1.metric("Current Baseline", f"{base_total:,.0f}")
            c_s2.metric("Projected Outcome", f"{new_total:,.0f}", f"{pct_change:+}%")

    with tab4:
        if "ai_summary" not in st.session_state:
            st.session_state["ai_summary"] = "Click the button above to generate AI insights."
        if st.button("✨ Generate Executive Insights"):
            if not api_key:
                st.error("Please enter your Gemini API Key in the sidebar.")
            else:
                prompt = f"Analyze this dataset summary and provide 4 sharp business insights and 3 strategic actions:\nColumns: {list(df.columns)}\nStats:\n{df.describe().to_string()}"
                with st.spinner("Generating executive analysis..."):
                    st.session_state["ai_summary"] = ask_gemini(api_key, prompt)
        st.markdown(st.session_state["ai_summary"])
        pdf_bytes = create_pdf_report(kpi_dict, st.session_state["ai_summary"])
        st.download_button("📥 Download Executive PDF Report", data=pdf_bytes, file_name="InsightIQ_Report.pdf", mime="application/pdf")

    with tab5:
        query = st.text_input("Ask a question about your data (e.g., Which category drives the highest revenue?)")
        if query:
            if not api_key:
                st.error("Please enter your Gemini API Key in the sidebar.")
            else:
                chat_prompt = f"Dataset Columns: {list(df.columns)}\nSample Rows:\n{df.head(15).to_string()}\nSummary:\n{df.describe().to_string()}\nQuestion: {query}\nAnswer directly with exact figures."
                with st.spinner("Analyzing..."):
                    st.write(ask_gemini(api_key, chat_prompt))
else:
    st.info("👈 Start by uploading a CSV/Excel file in the sidebar or clicking 'Load Sample Business Data'.")
