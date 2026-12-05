import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import google.generativeai as genai
from ml_engine import auto_clean_data, forecast_metric, detect_anomalies
from report_gen import create_pdf_report

st.set_page_config(
    page_title="InsightIQ | Executive BI & Analytics",
    layout="wide",
    page_icon="📊",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .stApp {
        background: linear-gradient(180deg, #071120 0%, #050B14 100%);
        color: #EAF2FF;
    }
    .top-banner {
        background: linear-gradient(120deg, #0D1F3C 0%, #112A52 60%, #0B1930 100%);
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 18px;
        box-shadow: 0 14px 32px rgba(0, 0, 0, 0.35);
    }
    .top-tag {
        display: inline-block;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        color: #38BDF8;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.3);
        padding: 3px 10px;
        border-radius: 999px;
        margin-bottom: 8px;
    }
    .top-title {
        font-size: 28px;
        font-weight: 700;
        color: #FFFFFF;
        margin: 0 0 4px 0;
        line-height: 1.2;
    }
    .top-sub {
        font-size: 13.5px;
        color: #9FB5D4;
        margin: 0;
    }
    div[data-testid="metric-container"] {
        background: #0C1B33;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 15px 18px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
    }
    div[data-testid="metric-container"]:hover {
        border-color: rgba(56, 189, 248, 0.55);
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px;
        font-weight: 600;
        border: 1px solid rgba(56, 189, 248, 0.32);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #38BDF8;
    }
    div[data-testid="stExpander"] {
        background: #0C1B33;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 12px;
    }
    </style>
""", unsafe_allow_html=True)

def ask_gemini(key, prompt_text):
    genai.configure(api_key=key.strip())
    available_models = []
    try:
        for m in genai.list_models():
            methods = getattr(m, "supported_generation_methods", []) or []
            if "generateContent" in methods:
                available_models.append(m.name.replace("models/", ""))
    except Exception as e:
        return f"⚠️ API Key / Connection Error: {str(e)}"

    preferred = [
        "gemini-2.5-flash",
        "gemini-2.5-pro",
        "gemini-2.0-flash",
        "gemini-2.0-flash-lite",
        "gemini-flash-latest",
    ]
    ordered_models = [x for x in preferred if x in available_models] + [
        x for x in available_models if x not in preferred
    ]

    if not ordered_models:
        return "⚠️ No Gemini models supporting generateContent were found for this API key."

    errors = []
    for model_name in ordered_models[:5]:
        try:
            model = genai.GenerativeModel(model_name)
            resp = model.generate_content(prompt_text)
            if getattr(resp, "text", None):
                return resp.text
        except Exception as e:
            errors.append(f"{model_name}: {str(e)}")
            continue

    return "⚠️ All available Gemini models failed:\n" + "\n".join(errors[-2:])

st.markdown("""
    <div class="top-banner">
        <div class="top-tag">InsightIQ • Decision Intelligence Platform</div>
        <div class="top-title">Automated Data Analysis & Business Intelligence</div>
        <div class="top-sub">Clean messy spreadsheets, uncover performance drivers, forecast trends, simulate scenarios, and generate executive briefs.</div>
    </div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### ⚙️ Workspace Controls")
    secret_key = ""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""
    api_key = st.text_input("Gemini API Key", type="password", value=secret_key, placeholder="Paste API key...")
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
            st.markdown("### 🎯 Segment Filters")
            filter_col = st.selectbox("Filter Dimension", ["None"] + cat_all)
            if filter_col != "None":
                options = sorted(filtered_df[filter_col].dropna().astype(str).unique().tolist())
                selected_vals = st.multiselect(f"Values in {filter_col}", options, default=options)
                if selected_vals:
                    filtered_df = filtered_df[filtered_df[filter_col].astype(str).isin(selected_vals)]

    df = filtered_df
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    cat_cols = df.select_dtypes(exclude=np.number).columns.tolist()

    missing_pct = (df.isnull().sum().sum() / max(df.size, 1)) * 100
    health_score = round(max(0.0, 100.0 - missing_pct), 1)

    h_left, h_b1, h_b2 = st.columns([4.2, 1.1, 1.2])
    with h_left:
        st.markdown("### 📌 KPI Snapshot")
    with h_b1:
        if st.button("🧹 Auto-Clean", use_container_width=True):
            st.session_state["df"] = auto_clean_data(base_df)
            st.rerun()
    with h_b2:
        csv_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button("⬇️ Export CSV", data=csv_bytes, file_name="InsightIQ_Cleaned.csv", mime="text/csv", use_container_width=True)

    k1, k2, k3, k4 = st.columns(4)
    kpi_dict = {
        "Total Records": f"{len(df):,}",
        "Data Health Score": f"{health_score}%"
    }
    k1.metric("Total Records", kpi_dict["Total Records"], delta=f"{len(df.columns)} fields")
    k2.metric("Data Health Score", kpi_dict["Data Health Score"], delta="Optimal" if health_score == 100 else "Action needed")

    if len(numeric_cols) >= 1:
        val1 = f"{df[numeric_cols[0]].sum():,.0f}"
        kpi_dict[f"Total {numeric_cols[0]}"] = val1
        k3.metric(f"Total {numeric_cols[0]}", val1)

    if "Revenue" in df.columns and "Cost" in df.columns:
        rev_sum = float(df["Revenue"].sum())
        cost_sum = float(df["Cost"].sum())
        margin_pct = ((rev_sum - cost_sum) / rev_sum * 100) if rev_sum != 0 else 0.0
        val2 = f"{rev_sum - cost_sum:,.0f}"
        kpi_dict["Net Profit"] = f"{val2} ({margin_pct:.1f}% margin)"
        k4.metric("Net Profit", val2, delta=f"{margin_pct:.1f}% margin")
    elif len(numeric_cols) >= 2:
        val2 = f"{df[numeric_cols[1]].mean():,.1f}"
        kpi_dict[f"Avg {numeric_cols[1]}"] = val2
        k4.metric(f"Avg {numeric_cols[1]}", val2)

    st.markdown("")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📈 BI Explorer",
        "🔮 Forecast & Anomalies",
        "🎛️ What-If Simulator",
        "🤖 AI Brief & PDF",
        "💬 Ask Your Data"
    ])

    with tab1:
        if cat_cols and numeric_cols:
            s_col1, s_col2 = st.columns(2)
            with s_col1:
                x_col = st.selectbox("Group By (Dimension)", cat_cols)
            with s_col2:
                y_col = st.selectbox("Metric (Measure)", numeric_cols)

            grouped = df.groupby(x_col, as_index=False)[y_col].sum().sort_values(y_col, ascending=False)
            top_item = grouped.iloc[0][x_col]
            top_val = grouped.iloc[0][y_col]
            st.caption(f"Leading segment for **{y_col}**: **{top_item}** ({top_val:,.0f})")

            c1, c2 = st.columns(2)
            with c1:
                fig_bar = px.bar(
                    grouped,
                    x=x_col,
                    y=y_col,
                    color=x_col,
                    text_auto=".2s",
                    title=f"{y_col} by {x_col}",
                    template="plotly_dark"
                )
                fig_bar.update_layout(
                    paper_bgcolor="#0C1B33",
                    plot_bgcolor="#081326",
                    margin=dict(t=45, b=20, l=12, r=12),
                    showlegend=False
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with c2:
                fig_donut = px.pie(
                    grouped,
                    names=x_col,
                    values=y_col,
                    hole=0.52,
                    title=f"{y_col} Contribution Share",
                    template="plotly_dark"
                )
                fig_donut.update_layout(
                    paper_bgcolor="#0C1B33",
                    margin=dict(t=45, b=20, l=12, r=12)
                )
                st.plotly_chart(fig_donut, use_container_width=True)

            date_cols = [c for c in df.columns if "date" in c.lower() or "time" in c.lower()]
            if date_cols:
                t_df = df.copy()
                t_df[date_cols[0]] = pd.to_datetime(t_df[date_cols[0]], errors="coerce")
                t_df = t_df.dropna(subset=[date_cols[0]]).sort_values(date_cols[0])
                fig_trend = px.line(
                    t_df,
                    x=date_cols[0],
                    y=y_col,
                    markers=True,
                    title=f"{y_col} Timeline",
                    template="plotly_dark"
                )
                fig_trend.update_traces(line=dict(color="#38BDF8", width=2.5))
                fig_trend.update_layout(
                    paper_bgcolor="#0C1B33",
                    plot_bgcolor="#081326",
                    margin=dict(t=45, b=20, l=12, r=12)
                )
                st.plotly_chart(fig_trend, use_container_width=True)

        with st.expander("📋 Dataset Table Preview"):
            st.dataframe(df, use_container_width=True, height=280)

    with tab2:
        if numeric_cols:
            m1, m2 = st.columns(2)
            with m1:
                target_ml = st.selectbox("Target Metric", numeric_cols, key="ml_metric")
            with m2:
                forecast_days = st.slider("Forecast Window (Days)", 7, 90, 30)

            date_candidates = [c for c in df.columns if "date" in c.lower() or "time" in c.lower()]
            if date_candidates:
                date_col = st.selectbox("Date Field", date_candidates)
                fc_df = forecast_metric(df, date_col, target_ml, forecast_days)
                if fc_df is not None:
                    fig_fc = px.line(
                        fc_df,
                        x=date_col,
                        y=target_ml,
                        color="Type",
                        title=f"{forecast_days}-Day Forecast: {target_ml}",
                        template="plotly_dark"
                    )
                    fig_fc.update_layout(
                        paper_bgcolor="#0C1B33",
                        plot_bgcolor="#081326",
                        margin=dict(t=45, b=20, l=12, r=12)
                    )
                    st.plotly_chart(fig_fc, use_container_width=True)

            anomalies = detect_anomalies(df, target_ml)
            st.markdown(f"#### 🚨 Outlier & Anomaly Log ({len(anomalies)} detected)")
            if not anomalies.empty:
                st.dataframe(anomalies, use_container_width=True)
            else:
                st.success("No statistical anomalies (|Z| > 2.5) found in this metric.")

    with tab3:
        if numeric_cols:
            sim_col = st.selectbox("Simulated Metric", numeric_cols, key="sim_col")
            pct_change = st.slider("Scenario Adjustment (%)", -50, 150, 20)
            base_total = float(df[sim_col].sum())
            new_total = base_total * (1 + pct_change / 100.0)
            diff_val = new_total - base_total

            s1, s2, s3 = st.columns(3)
            s1.metric("Current Baseline", f"{base_total:,.0f}")
            s2.metric("Simulated Total", f"{new_total:,.0f}", delta=f"{pct_change:+}%")
            s3.metric("Delta Impact", f"{diff_val:+,.0f}")

            sim_df = pd.DataFrame({
                "Scenario": ["Current Baseline", "Simulated Target"],
                "Value": [base_total, new_total]
            })
            fig_sim = px.bar(
                sim_df,
                x="Scenario",
                y="Value",
                color="Scenario",
                text_auto=".2s",
                title=f"Scenario Comparison: {sim_col}",
                template="plotly_dark"
            )
            fig_sim.update_layout(
                paper_bgcolor="#0C1B33",
                plot_bgcolor="#081326",
                margin=dict(t=45, b=20, l=12, r=12),
                showlegend=False
            )
            st.plotly_chart(fig_sim, use_container_width=True)

    with tab4:
        if "ai_summary" not in st.session_state:
            st.session_state["ai_summary"] = "Click **Generate Executive Brief** to produce structured insights from your active dataset."

        b1, b2 = st.columns([1.4, 1.6])
        with b1:
            if st.button("✨ Generate Executive Brief", use_container_width=True):
                if not api_key:
                    st.error("Please add your Gemini API Key in the sidebar.")
                else:
                    prompt = (
                        "You are an executive business analyst. Review the dataset metrics below and provide:\n"
                        "1) 4 concise, high-impact findings citing exact numbers\n"
                        "2) 3 practical next steps for leadership\n\n"
                        f"Columns: {list(df.columns)}\n"
                        f"Summary Statistics:\n{df.describe().to_string()}"
                    )
                    with st.spinner("Synthesizing executive brief..."):
                        st.session_state["ai_summary"] = ask_gemini(api_key, prompt)

        with b2:
            pdf_bytes = create_pdf_report(kpi_dict, st.session_state["ai_summary"])
            st.download_button(
                "📥 Download Executive PDF",
                data=pdf_bytes,
                file_name="InsightIQ_Executive_Brief.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        st.markdown("---")
        st.markdown(st.session_state["ai_summary"])

    with tab5:
        query = st.text_input("Ask a question about the current dataset", placeholder="e.g., Compare average cost and profit across categories")
        if query:
            if not api_key:
                st.error("Please add your Gemini API Key in the sidebar.")
            else:
                chat_prompt = (
                    f"Columns: {list(df.columns)}\n"
                    f"Sample Rows:\n{df.head(15).to_string()}\n"
                    f"Summary Stats:\n{df.describe().to_string()}\n"
                    f"Question: {query}\n"
                    "Respond clearly and concisely using exact figures from the dataset."
                )
                with st.spinner("Analyzing dataset..."):
                    st.markdown(ask_gemini(api_key, chat_prompt))
else:
    st.info("👈 Upload a **CSV / Excel** file in the sidebar or click **Load Sample Business Data** to begin.")
