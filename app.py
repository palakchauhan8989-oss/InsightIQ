import io
import base64
import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.express as px
import google.generativeai as genai
from PIL import Image, ImageDraw, ImageFilter
from ml_engine import auto_clean_data, forecast_metric, detect_anomalies
from report_gen import create_pdf_report

st.set_page_config(
    page_title="InsightIQ | AI Decision & Diagram Studio",
    layout="wide",
    page_icon="📊",
    initial_sidebar_state="expanded"
)


@st.cache_data(show_spinner=False)
def build_project_gif_bytes(theme_name: str) -> bytes:
    """Generates a real multi-frame animated GIF in memory using PIL & NumPy."""
    width, height = 480, 270
    num_frames = 16
    frames = []

    if theme_name == "Growth Stream":
        c1, c2, c3 = (56, 189, 248), (244, 114, 182), (52, 211, 153)
    elif theme_name == "Neural Nodes & Pulse":
        c1, c2, c3 = (129, 140, 248), (56, 189, 248), (251, 191, 36)
    else:
        c1, c2, c3 = (45, 212, 191), (244, 114, 182), (96, 165, 250)

    rng = np.random.default_rng(2026)
    nodes = [
        (
            float(rng.uniform(30, width - 30)),
            float(rng.uniform(30, height - 30)),
            float(rng.uniform(-4.0, 4.0)),
            float(rng.uniform(-4.0, 4.0)),
            int(rng.integers(5, 10)),
        )
        for _ in range(16)
    ]

    for f in range(num_frames):
        phase = (f / num_frames) * 2 * np.pi
        img = Image.new("RGB", (width, height), (7, 19, 40))
        draw = ImageDraw.Draw(img, "RGBA")

        # Animated bar structures
        bar_count = 12
        bar_w = 22
        gap = 14
        start_x = (width - (bar_count * (bar_w + gap))) // 2
        for b in range(bar_count):
            val = 0.25 + 0.75 * (0.5 + 0.5 * np.sin(phase + b * 0.6))
            bh = int(val * 110)
            bx = start_x + b * (bar_w + gap)
            by = height - 26 - bh
            col = c1 if b % 3 == 0 else (c2 if b % 3 == 1 else c3)
            draw.rounded_rectangle([bx, by, bx + bar_w, height - 26], radius=5, fill=(*col, 145))

        # Animated wave line
        wave_pts = []
        for x in range(0, width + 12, 12):
            y = int(height * 0.35 + np.sin(x * 0.02 + phase) * 26 + np.cos(x * 0.03 - phase) * 10)
            wave_pts.append((x, y))
        if len(wave_pts) > 1:
            draw.line(wave_pts, fill=(*c3, 220), width=3)

        # Moving connected nodes
        curr_pts = []
        for nx, ny, nvx, nvy, nr in nodes:
            px = (nx + nvx * f) % width
            py = (ny + nvy * f) % height
            curr_pts.append((px, py, nr))

        for i in range(len(curr_pts)):
            x1, y1, r1 = curr_pts[i]
            for j in range(i + 1, len(curr_pts)):
                x2, y2, _ = curr_pts[j]
                if np.hypot(x1 - x2, y1 - y2) < 105:
                    draw.line([(x1, y1), (x2, y2)], fill=(125, 211, 252, 95), width=2)
            col = c1 if i % 2 == 0 else c2
            draw.ellipse([x1 - r1, y1 - r1, x1 + r1, y1 + r1], fill=(*col, 230))

        img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
        frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))

    buf = io.BytesIO()
    frames[0].save(
        buf,
        format="GIF",
        save_all=True,
        append_images=frames[1:],
        duration=85,
        loop=0,
        optimize=False,
    )
    return buf.getvalue()


def apply_live_motion_backdrop(motion_mode: str, gif_theme: str, custom_url: str, strength: float):
    s = max(0.25, min(1.0, float(strength)))
    gif_bytes = build_project_gif_bytes(gif_theme)
    gif_b64 = base64.b64encode(gif_bytes).decode("ascii")
    active_url = custom_url.strip() if custom_url.strip() else f"data:image/gif;base64,{gif_b64}"

    # Pure CSS animated lines, structures, scanning beams & subtle vibration (100% reliable)
    st.markdown(
        f"""
        <style>
        @keyframes pulseGlow {{
            0%, 100% {{ opacity: {0.35 * s}; transform: scale(1); }}
            50% {{ opacity: {0.75 * s}; transform: scale(1.03); }}
        }}
        @keyframes lineSweep {{
            0% {{ background-position: 0% 0%, 0% 0%, 0% 100%; }}
            50% {{ background-position: 100% 60%, 80% 40%, 100% 0%; }}
            100% {{ background-position: 0% 0%, 0% 0%, 0% 100%; }}
        }}
        @keyframes microVibrate {{
            0%, 100% {{ transform: translate(0px, 0px); }}
            25% {{ transform: translate(1.2px, -1.0px); }}
            50% {{ transform: translate(-1.2px, 1.0px); }}
            75% {{ transform: translate(1.0px, 1.2px); }}
        }}
        @keyframes spinStructure {{
            0% {{ transform: rotate(0deg) scale(1); }}
            50% {{ transform: rotate(180deg) scale(1.06); }}
            100% {{ transform: rotate(360deg) scale(1); }}
        }}

        [data-testid="stAppViewContainer"],
        .stApp,
        [data-testid="stHeader"],
        section.main {{
            background-color: #050c1a !important;
        }}

        /* Full-screen animated lines, grid structures & motion waves */
        .insightiq-motion-layer {{
            position: fixed;
            inset: 0;
            z-index: 1;
            pointer-events: none;
            overflow: hidden;
            background:
                radial-gradient(circle at 18% 22%, rgba(56, 189, 248, {0.26 * s}), transparent 38%),
                radial-gradient(circle at 82% 28%, rgba(244, 114, 182, {0.24 * s}), transparent 40%),
                radial-gradient(circle at 52% 78%, rgba(52, 211, 153, {0.20 * s}), transparent 42%),
                repeating-linear-gradient(
                    90deg,
                    rgba(56, 189, 248, {0.09 * s}) 0px,
                    rgba(56, 189, 248, {0.09 * s}) 1px,
                    transparent 1px,
                    transparent 64px
                ),
                repeating-linear-gradient(
                    0deg,
                    rgba(244, 114, 182, {0.07 * s}) 0px,
                    rgba(244, 114, 182, {0.07 * s}) 1px,
                    transparent 1px,
                    transparent 64px
                );
            background-size: 160% 160%, 160% 160%, 160% 160%, 128px 100%, 100% 128px;
            animation: lineSweep 14s ease-in-out infinite, microVibrate 0.35s linear infinite;
        }}

        /* Animated geometric structures & vibrating nodes in background */
        .motion-ring {{
            position: fixed;
            border-radius: 50%;
            border: 1.5px dashed rgba(125, 211, 252, {0.32 * s});
            pointer-events: none;
            z-index: 1;
            animation: spinStructure 26s linear infinite, microVibrate 0.4s ease-in-out infinite;
        }}
        .motion-ring-1 {{
            width: 340px;
            height: 340px;
            top: 14%;
            right: 8%;
            border-color: rgba(56, 189, 248, {0.34 * s});
        }}
        .motion-ring-2 {{
            width: 240px;
            height: 240px;
            bottom: 12%;
            left: 22%;
            border-color: rgba(244, 114, 182, {0.32 * s});
            animation-direction: reverse;
        }}
        .motion-bar-beam {{
            position: fixed;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, transparent, rgba(56, 189, 248, {0.55 * s}), rgba(244, 114, 182, {0.55 * s}), transparent);
            pointer-events: none;
            z-index: 1;
            animation: pulseGlow 3.2s ease-in-out infinite, microVibrate 0.25s linear infinite;
        }}
        .beam-top {{ top: 24%; }}
        .beam-mid {{ top: 56%; animation-delay: 1.1s; }}
        .beam-bot {{ top: 82%; animation-delay: 2.0s; }}

        /* Keep foreground content crisp, highlighted & above background motion */
        [data-testid="stAppViewContainer"] > .main,
        [data-testid="stSidebar"],
        [data-testid="stHeader"] {{
            position: relative;
            z-index: 5 !important;
        }}

        [data-testid="stSidebar"] {{
            background: rgba(6, 15, 32, 0.86) !important;
            backdrop-filter: blur(14px);
            border-right: 1px solid rgba(125, 211, 252, 0.28);
        }}

        .hero-box {{
            background: linear-gradient(125deg, rgba(14, 38, 76, 0.84) 0%, rgba(22, 58, 110, 0.78) 55%, rgba(9, 22, 46, 0.88) 100%);
            backdrop-filter: blur(12px);
            border: 1.5px solid rgba(125, 211, 252, 0.52);
            border-radius: 22px;
            padding: 20px 24px;
            margin-bottom: 16px;
            box-shadow: 0 16px 38px rgba(0, 0, 0, 0.45), 0 0 24px rgba(56, 189, 248, 0.14);
        }}

        .sticker-pill {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(56, 189, 248, 0.18);
            border: 1px solid rgba(56, 189, 248, 0.46);
            color: #7DD3FC;
            padding: 4px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 700;
            margin-right: 8px;
            margin-bottom: 6px;
        }}
        .sticker-pink {{
            background: rgba(244, 114, 182, 0.18);
            border-color: rgba(244, 114, 182, 0.48);
            color: #F9A8D4;
        }}
        .sticker-green {{
            background: rgba(52, 211, 153, 0.18);
            border-color: rgba(52, 211, 153, 0.48);
            color: #6EE7B7;
        }}
        .sticker-amber {{
            background: rgba(251, 191, 36, 0.18);
            border-color: rgba(251, 191, 36, 0.48);
            color: #FCD34D;
        }}

        .hero-title {{
            font-size: 29px;
            font-weight: 800;
            color: #FFFFFF;
            margin: 4px 0 6px 0;
            letter-spacing: -0.3px;
        }}
        .hero-sub {{
            font-size: 13.8px;
            color: #DCEAFB;
            margin: 0;
        }}

        div[data-testid="metric-container"] {{
            background: linear-gradient(160deg, rgba(13, 33, 64, 0.86), rgba(8, 20, 40, 0.90));
            backdrop-filter: blur(12px);
            border: 1.5px solid rgba(125, 211, 252, 0.38);
            border-radius: 16px;
            padding: 15px 18px;
            box-shadow: 0 10px 24px rgba(0, 0, 0, 0.35), 0 0 14px rgba(56, 189, 248, 0.08);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }}
        div[data-testid="metric-container"]:hover {{
            transform: translateY(-3px);
            border-color: #38BDF8;
        }}

        .stButton > button, .stDownloadButton > button {{
            border-radius: 12px;
            font-weight: 600;
            background: rgba(14, 36, 72, 0.88);
            color: #FFFFFF;
            border: 1px solid rgba(56, 189, 248, 0.45);
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: #38BDF8;
            box-shadow: 0 0 16px rgba(56, 189, 248, 0.28);
        }}
        </style>

        <div class="insightiq-motion-layer"></div>
        <div class="motion-ring motion-ring-1"></div>
        <div class="motion-ring motion-ring-2"></div>
        <div class="motion-bar-beam beam-top"></div>
        <div class="motion-bar-beam beam-mid"></div>
        <div class="motion-bar-beam beam-bot"></div>
        """,
        unsafe_allow_html=True,
    )
    return gif_bytes, active_url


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
          background: rgba(8, 20, 38, 0.90);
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


with st.sidebar:
    st.markdown("### ⚙️ Control Center")
    motion_mode = st.selectbox(
        "🎞️ Motion Backdrop Mode",
        ["Live Lines + Structures + GIF", "Animated GIF Focus", "Subtle Motion"],
        index=0
    )
    gif_theme = st.selectbox(
        "✨ Animated GIF Theme",
        ["Growth Stream", "Neural Nodes & Pulse", "Analytics Bars & Waves"],
        index=0
    )
    custom_url = st.text_input(
        "Custom GIF / Image URL (Optional)",
        placeholder="Paste URL or leave blank for built-in GIF"
    )
    strength = st.slider("🌟 Motion & Glow Intensity", 0.3, 1.0, 0.95, step=0.05)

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
    st.markdown("##### 💖 Studio Stickers")
    st.caption("⚡ Live Lines • 🌀 Structures • 🎞️ GIF • 🧠 AI Diagrams")

gif_bytes, active_url = apply_live_motion_backdrop(motion_mode, gif_theme, custom_url, strength)

h_left, h_right = st.columns([4.1, 1.5])
with h_left:
    st.markdown(
        """
        <div class="hero-box">
            <div>
                <span class="sticker-pill">✨ INSIGHTIQ STUDIO</span>
                <span class="sticker-pill sticker-pink">💖 LIVE MOTION & GIF</span>
                <span class="sticker-pill sticker-green">📈 SMART FORECAST</span>
                <span class="sticker-pill sticker-amber">🧠 AI DIAGRAMS</span>
            </div>
            <div class="hero-title">InsightIQ Interactive Intelligence Hub</div>
            <div class="hero-sub">Highlighted BI workspace over live moving lines, vibrating structures, and animated project GIFs.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with h_right:
    st.markdown("**🎞️ Live Project GIF**")
    if custom_url.strip():
        st.image(custom_url.strip(), use_container_width=True)
    else:
        st.image(gif_bytes, use_container_width=True)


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

    status_badge = "✅ HEALTHY DATASET" if health_score >= 95 else "🧹 CLEANING RECOMMENDED"
    badge_class = "sticker-green" if health_score >= 95 else "sticker-amber"
    st.markdown(
        f"""
        <div style="margin-bottom: 10px;">
            <span class="sticker-pill {badge_class}">{status_badge} ({health_score}%)</span>
            <span class="sticker-pill">📊 {len(df):,} ACTIVE ROWS</span>
            <span class="sticker-pill sticker-pink">🧩 {len(df.columns)} COLUMNS</span>
        </div>
        """,
        unsafe_allow_html=True,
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
            s_col1, s_col2 = st.columns(2)
            with s_col1:
                x_col = st.selectbox("Group By (Dimension)", cat_cols)
            with s_col2:
                y_col = st.selectbox("Metric (Measure)", numeric_cols)

            grouped = df.groupby(x_col, as_index=False)[y_col].sum().sort_values(y_col, ascending=False)
            top_item = grouped.iloc[0][x_col]
            top_val = grouped.iloc[0][y_col]
            st.success(f"🏆 Top Performer for **{y_col}**: **{top_item}** with **{top_val:,.0f}**")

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
                    paper_bgcolor="rgba(10, 26, 52, 0.85)",
                    plot_bgcolor="rgba(6, 16, 34, 0.85)",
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
                    title=f"{y_col} Share Breakdown",
                    template="plotly_dark"
                )
                fig_donut.update_layout(
                    paper_bgcolor="rgba(10, 26, 52, 0.85)",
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
                    title=f"{y_col} Trend Timeline",
                    template="plotly_dark"
                )
                fig_trend.update_traces(line=dict(color="#38BDF8", width=2.5))
                fig_trend.update_layout(
                    paper_bgcolor="rgba(10, 26, 52, 0.85)",
                    plot_bgcolor="rgba(6, 16, 34, 0.85)",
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
                        title=f"{forecast_days}-Day Predictive Forecast: {target_ml}",
                        template="plotly_dark"
                    )
                    fig_fc.update_layout(
                        paper_bgcolor="rgba(10, 26, 52, 0.85)",
                        plot_bgcolor="rgba(6, 16, 34, 0.85)",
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
                paper_bgcolor="rgba(10, 26, 52, 0.85)",
                plot_bgcolor="rgba(6, 16, 34, 0.85)",
                margin=dict(t=45, b=20, l=12, r=12),
                showlegend=False
            )
            st.plotly_chart(fig_sim, use_container_width=True)

    with tab4:
        st.markdown("#### 🧠 AI-Generated Visual Diagram Studio")
        st.caption("Generate interactive flowcharts, value-driver trees, or decision workflows tailored to your active dataset.")

        d_col1, d_col2 = st.columns([2, 1.5])
        with d_col1:
            diagram_type = st.selectbox(
                "Diagram Style",
                [
                    "Business Value & KPI Driver Flowchart",
                    "Data Pipeline & Decision Workflow",
                    "Growth Strategy & Action Mindmap"
                ]
            )
        with d_col2:
            custom_focus = st.text_input("Custom Focus (Optional)", placeholder="e.g., Revenue & Cost optimization")

        if st.button("🎨 Generate AI Diagram", use_container_width=True):
            if not api_key:
                st.error("Please add your Gemini API Key in the sidebar to generate AI diagrams.")
            else:
                diag_prompt = (
                    f"Create a clean, valid Mermaid.js diagram ({diagram_type}) based on this dataset.\n"
                    f"Focus: {custom_focus or 'Overall business performance'}\n"
                    f"Columns: {list(df.columns)}\n"
                    f"Key KPIs: {kpi_dict}\n"
                    "Rules: Output ONLY a ```mermaid code block. Use simple alphanumeric node IDs and short labels without special quotes or parentheses inside node labels."
                )
                with st.spinner("Designing diagram with AI..."):
                    raw_diag = ask_gemini(api_key, diag_prompt)
                    st.session_state["mermaid_code"] = extract_mermaid_code(raw_diag)

        default_mermaid = """flowchart TD
    A[Raw Business Data] --> B[Auto-Clean & Health Check]
    B --> C[KPI & Segment Explorer]
    B --> D[ML Forecast & Anomaly Alert]
    C --> E[What-If Scenario Simulator]
    D --> F[Executive AI Brief & PDF]
    E --> F"""

        active_mermaid = st.session_state.get("mermaid_code", default_mermaid)
        render_mermaid_diagram(active_mermaid, height=420)

        with st.expander("🧾 View / Edit Mermaid Diagram Code"):
            edited_mmd = st.text_area("Mermaid Code", value=active_mermaid, height=160)
            if edited_mmd != active_mermaid:
                st.session_state["mermaid_code"] = edited_mmd
                st.rerun()
            st.download_button(
                "⬇️ Download Diagram (.mmd)",
                data=edited_mmd.encode("utf-8"),
                file_name="InsightIQ_Diagram.mmd",
                mime="text/plain"
            )

    with tab5:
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

    with tab6:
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
