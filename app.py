import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.express as px
import google.generativeai as genai
from ml_engine import auto_clean_data, forecast_metric, detect_anomalies
from report_gen import create_pdf_report

st.set_page_config(
    page_title="InsightIQ | AI Decision & Diagram Studio",
    layout="wide",
    page_icon="📊",
    initial_sidebar_state="expanded"
)

# Animated GIFs & Stickers (reliable public assets with safe fallbacks)
HERO_GIF_URL = "https://media.giphy.com/media/v1.Y2lkPTc5MGI3Ex1dXJ6c2k3aXZqM2V2ZzR6c3B0a2N6N2Q2dG1qZ3R0a2N6/3o7abB06u9bNzA8luU/giphy.gif"
STICKER_PULSE = "https://media.giphy.com/media/v1.Y2lkPTc5MGI3Ex1dXJ6c2k3aXZqM2V2ZzR6c3B0a2N6N2Q2dG1qZ3R0a2N6/l0HlBO7eyXzSZkJri/giphy.gif"

st.markdown("""
    <style>
    .stApp {
        background: radial-gradient(circle at 15% 10%, #132C52 0%, #071222 50%, #040A14 100%);
        color: #EAF2FF;
    }
    .hero-box {
        background: linear-gradient(125deg, rgba(15, 37, 72, 0.94) 0%, rgba(19, 51, 96, 0.92) 55%, rgba(9, 22, 44, 0.96) 100%);
        border: 1px solid rgba(56, 189, 248, 0.32);
        border-radius: 18px;
        padding: 20px 24px;
        margin-bottom: 18px;
        box-shadow: 0 16px 36px rgba(0, 0, 0, 0.42);
    }
    .sticker-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.38);
        color: #7DD3FC;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
        margin-right: 8px;
        margin-bottom: 8px;
    }
    .sticker-green {
        background: rgba(16, 185, 129, 0.14);
        border-color: rgba(16, 185, 129, 0.4);
        color: #6EE7B7;
    }
    .sticker-amber {
        background: rgba(245, 158, 11, 0.14);
        border-color: rgba(245, 158, 11, 0.4);
        color: #FCD34D;
    }
    .hero-title {
        font-size: 30px;
        font-weight: 800;
        color: #FFFFFF;
        margin: 4px 0 6px 0;
        letter-spacing: -0.3px;
    }
    .hero-sub {
        font-size: 14px;
        color: #B4C8E6;
        margin: 0;
    }
    div[data-testid="metric-container"] {
        background: linear-gradient(160deg, rgba(14, 33, 62, 0.92), rgba(9, 21, 41, 0.95));
        border: 1px solid rgba(125, 211, 252, 0.2);
        border-radius: 15px;
        padding: 15px 18px;
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.3);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-3px);
        border-color: #38BDF8;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 11px;
        font-weight: 600;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #38BDF8;
        box-shadow: 0 0 16px rgba(56, 189, 248, 0.22);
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


def extract_mermaid_code(text):
    cleaned = text.strip()
    if "```mermaid" in cleaned:
        cleaned = cleaned.split("```mermaid", 1)[1]
        if "```" in cleaned:
            cleaned = cleaned.split("```", 1)[0]
    elif "```" in cleaned:
        parts = cleaned.split("```")
        if len(parts) >= 2:
            cleaned = parts[1]
    return cleaned.strip()


def render_mermaid_diagram(mermaid_code, height=430):
    safe_code = mermaid_code.replace("</script>", "<\\/script>")
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <script type="module">
        import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
        mermaid.initialize({{
          startOnLoad: true,
          theme: 'dark',
          themeVariables: {{
            primaryColor: '#13315C',
            primaryTextColor: '#EAF2FF',
            primaryBorderColor: '#38BDF8',
            lineColor: '#38BDF8',
            secondaryColor: '#0C1E38',
            tertiaryColor: '#173A6B'
          }}
        }});
      </script>
      <style>
        body {{
          margin: 0;
          padding: 16px;
          background: #081426;
          color: #EAF2FF;
          font-family: sans-serif;
          display: flex;
          justify-content: center;
          align-items: center;
          min-height: 360px;
          border-radius: 14px;
        }}
        .mermaid {{
          width: 100%;
          text-align: center;
        }}
      </style>
    </head>
    <body>
      <div class="mermaid">
{safe_code}
      </div>
    </body>
    </html>
    """
    components.html(html, height=height, scrolling=True)


# Top Animated Hero Banner
h_col1, h_col2 = st.columns([4.5, 1.2])
with h_col1:
    st.markdown("""
        <div class="hero-box">
            <div>
                <span class="sticker-pill">✨ AI BI STUDIO v2.0</span>
                <span class="sticker-pill sticker-green">📈 LIVE FORECASTING</span>
                <span class="sticker-pill sticker-amber">🧠 AI DIAGRAMS</span>
            </div>
            <div class="hero-title">InsightIQ Interactive Intelligence Hub</div>
            <div class="hero-sub">Dynamic data cleaning, interactive charts, predictive ML models, what-if simulations, and AI-generated visual diagrams.</div>
        </div>
    """, unsafe_allow_html=True)

with h_col2:
    st.markdown("##### 🎞️ Live Engine")
    try:
        st.image(HERO_GIF_URL, use_container_width=True)
    except Exception:
        st.info("⚡ AI Engine Ready")

with st.sidebar:
    st.markdown("### ⚙️ Control Center")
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

    st.markdown("---")
    st.markdown("##### 🧩 Quick Stickers")
    st.caption("🎯 Filter data • 🧹 Auto-clean • 🔮 Forecast • 🧠 Diagram")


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
    cat_all = [c for c in base_df.select_dtypes(exclude=np.number).columns.tolist() if "date" not in c.lower()]

    filtered_df = base_df.copy()
    with st.sidebar:
        if cat_all:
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

    # Interactive Sticker Strip
    status_badge = "✅ HEALTHY DATASET" if health_score >= 95 else "🧹 CLEANING RECOMMENDED"
    badge_class = "sticker-green" if health_score >= 95 else "sticker-amber"
    st.markdown(
        f"""
        <div style="margin-bottom: 10px;">
            <span class="sticker-pill {badge_class}">{status_badge} ({health_score}%)</span>
            <span class="sticker-pill">📊 {len(df):,} ACTIVE ROWS</span>
            <span class="sticker-pill">🧩 {len(df.columns)} COLUMNS</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    h_left, h_b1, h_b2 = st.columns([4.2, 1.1, 1.2])
    with h_left:
        st.markdown("### 📌 Executive KPI Overview")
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
    k2.metric("Data Health Score", kpi_dict["Data Health Score"], delta="Optimal" if health_score == 100 else "Needs Cleaning")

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

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📈 BI Explorer",
        "🔮 Forecast & Anomalies",
        "🎛️ What-If Simulator",
        "🧠 AI Diagram Studio",
        "🤖 AI Brief & PDF",
        "💬 Ask Your Data"
    ])

    with tab1:
        if cat_cols and numeric_cols:
            s_
