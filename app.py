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


def render_full_background_motion(motion_style: str, intensity: float):
    opacity_val = max(0.35, min(1.0, float(intensity)))
    speed_mult = 1.45 if motion_style == "Vibrant Aurora & Waves" else (0.75 if motion_style == "Soft Dreamy Motion" else 1.05)

    bg_html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        html, body {{
          margin: 0;
          padding: 0;
          width: 100%;
          height: 100%;
          overflow: hidden;
          background: #040b18;
        }}
        canvas {{
          display: block;
          width: 100vw;
          height: 100vh;
        }}
      </style>
    </head>
    <body>
      <canvas id="bgCanvas"></canvas>
      <script>
        const canvas = document.getElementById('bgCanvas');
        const ctx = canvas.getContext('2d');
        let w, h, dpr;

        function resize() {{
          dpr = window.devicePixelRatio || 1;
          w = window.innerWidth;
          h = window.innerHeight;
          canvas.width = w * dpr;
          canvas.height = h * dpr;
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        }}
        resize();
        window.addEventListener('resize', resize);

        const styleMode = "{motion_style}";
        const speed = {speed_mult};
        const alphaScale = {opacity_val};

        const colors = styleMode === "Soft Dreamy Motion"
          ? ["#7dd3fc", "#f9a8d4", "#a5f3fc", "#ddd6fe"]
          : ["#38bdf8", "#ec4899", "#2dd4bf", "#818cf8"];

        const particles = Array.from({{ length: 64 }}, (_, i) => ({{
          x: Math.random() * 1920,
          y: Math.random() * 1080,
          vx: (Math.random() - 0.5) * 0.65 * speed,
          vy: (Math.random() - 0.5) * 0.65 * speed,
          r: 1.8 + Math.random() * 3.2,
          c: colors[i % colors.length],
          twinkle: Math.random() * Math.PI * 2
        }}));

        let t = 0;
        function draw() {{
          t += 0.015 * speed;
          ctx.clearRect(0, 0, w, h);

          // Base deep-space navy gradient
          const baseGrad = ctx.createLinearGradient(0, 0, w, h);
          baseGrad.addColorStop(0, "#061226");
          baseGrad.addColorStop(0.5, "#091933");
          baseGrad.addColorStop(1, "#050d1c");
          ctx.fillStyle = baseGrad;
          ctx.fillRect(0, 0, w, h);

          // Flowing aurora blobs across full screen
          const blobs = [
            {{
              x: w * (0.24 + 0.14 * Math.sin(t * 0.55)),
              y: h * (0.26 + 0.12 * Math.cos(t * 0.45)),
              r: Math.max(w, h) * 0.34,
              c: `rgba(56, 189, 248, ${{0.22 * alphaScale}})`
            }},
            {{
              x: w * (0.76 + 0.14 * Math.cos(t * 0.48)),
              y: h * (0.62 + 0.14 * Math.sin(t * 0.42)),
              r: Math.max(w, h) * 0.36,
              c: `rgba(236, 72, 153, ${{0.18 * alphaScale}})`
            }},
            {{
              x: w * (0.52 + 0.12 * Math.sin(t * 0.38 + 1.4)),
              y: h * (0.45 + 0.10 * Math.cos(t * 0.35)),
              r: Math.max(w, h) * 0.30,
              c: `rgba(45, 212, 191, ${{0.16 * alphaScale}})`
            }}
          ];

          for (const b of blobs) {{
            const rg = ctx.createRadialGradient(b.x, b.y, 12, b.x, b.y, b.r);
            rg.addColorStop(0, b.c);
            rg.addColorStop(1, "rgba(0,0,0,0)");
            ctx.fillStyle = rg;
            ctx.beginPath();
            ctx.arc(b.x, b.y, b.r, 0, Math.PI * 2);
            ctx.fill();
          }}

          // Multi-layer sweeping waves across the whole viewport
          for (let layer = 0; layer < 4; layer++) {{
            ctx.beginPath();
            const yBase = h * (0.22 + layer * 0.19);
            for (let x = 0; x <= w + 20; x += 20) {{
              const y = yBase
                + Math.sin(x * 0.0045 + t * (0.9 + layer * 0.22) + layer * 1.2) * (34 + layer * 8)
                + Math.cos(x * 0.009 - t * 0.65) * 14;
              if (x === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            }}
            ctx.strokeStyle = layer % 2 === 0
              ? `rgba(125, 211, 252, ${{0.22 * alphaScale}})`
              : `rgba(244, 114, 182, ${{0.18 * alphaScale}})`;
            ctx.lineWidth = 2.0;
            ctx.stroke();
          }}

          // Connected glowing particles & constellation lines
          for (let i = 0; i < particles.length; i++) {{
            const p = particles[i];
            p.x += p.vx;
            p.y += p.vy;
            p.twinkle += 0.04 * speed;

            if (p.x < -25) p.x = w + 25;
            if (p.x > w + 25) p.x = -25;
            if (p.y < -25) p.y = h + 25;
            if (p.y > h + 25) p.y = -25;

            for (let j = i + 1; j < particles.length; j++) {{
              const q = particles[j];
              const dist = Math.hypot(p.x - q.x, p.y - q.y);
              if (dist < 140) {{
                ctx.strokeStyle = `rgba(147, 197, 253, ${{(1 - dist / 140) * 0.22 * alphaScale}})`;
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(p.x, p.y);
                ctx.lineTo(q.x, q.y);
                ctx.stroke();
              }}
            }}

            const rad = p.r + Math.sin(p.twinkle) * 0.9;
            ctx.fillStyle = p.c;
            ctx.globalAlpha = Math.min(0.95, 0.72 * alphaScale);
            ctx.beginPath();
            ctx.arc(p.x, p.y, rad, 0, Math.PI * 2);
            ctx.fill();
            ctx.globalAlpha = 1;
          }}

          requestAnimationFrame(draw);
        }}
        draw();
      </script>
    </body>
    </html>
    """

    parent_script = f"""
    <script>
      (function() {{
        const doc = window.parent.document;
        let frame = doc.getElementById("insightiq-bg-frame");
        if (!frame) {{
          frame = doc.createElement("iframe");
          frame.id = "insightiq-bg-frame";
          frame.style.position = "fixed";
          frame.style.top = "0";
          frame.style.left = "0";
          frame.style.width = "100vw";
          frame.style.height = "100vh";
          frame.style.border = "none";
          frame.style.zIndex = "0";
          frame.style.pointerEvents = "none";
          doc.body.prepend(frame);
        }}
        frame.srcdoc = {repr(bg_html)};
      }})();
    </script>
    """
    components.html(parent_script, height=0, width=0)


st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"], .stApp, [data-testid="stHeader"] {
        background: transparent !important;
    }
    .main .block-container {
        position: relative;
        z-index: 1;
    }
    [data-testid="stSidebar"] {
        background: rgba(6, 15, 30, 0.74) !important;
        backdrop-filter: blur(14px);
        border-right: 1px solid rgba(125, 211, 252, 0.22);
    }
    .hero-box {
        background: linear-gradient(125deg, rgba(13, 35, 68, 0.62) 0%, rgba(22, 54, 102, 0.56) 55%, rgba(9, 22, 44, 0.66) 100%);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(125, 211, 252, 0.34);
        border-radius: 22px;
        padding: 22px 26px;
        margin-bottom: 18px;
        box-shadow: 0 16px 38px rgba(0, 0, 0, 0.35);
    }
    .sticker-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        background: rgba(56, 189, 248, 0.16);
        border: 1px solid rgba(56, 189, 248, 0.4);
        color: #7DD3FC;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
        margin-right: 8px;
        margin-bottom: 6px;
    }
    .sticker-pink {
        background: rgba(244, 114, 182, 0.16);
        border-color: rgba(244, 114, 182, 0.42);
        color: #F9A8D4;
    }
    .sticker-green {
        background: rgba(52, 211, 153, 0.16);
        border-color: rgba(52, 211, 153, 0.42);
        color: #6EE7B7;
    }
    .sticker-amber {
        background: rgba(251, 191, 36, 0.16);
        border-color: rgba(251, 191, 36, 0.42);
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
        color: #D2E3F8;
        margin: 0;
    }
    div[data-testid="metric-container"] {
        background: rgba(10, 26, 50, 0.62);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(125, 211, 252, 0.25);
        border-radius: 16px;
        padding: 15px 18px;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.28);
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    div[data-testid="metric-container"]:hover {
        transform: translateY(-3px);
        border-color: #38BDF8;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 12px;
        font-weight: 600;
        border: 1px solid rgba(56, 189, 248, 0.35);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color: #38BDF8;
        box-shadow: 0 0 16px rgba(56, 189, 248, 0.24);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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
          background: rgba(8, 20, 38, 0.85);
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
    motion_style = st.selectbox(
        "🎞️ Full-Screen Background",
        ["Vibrant Aurora & Waves", "Soft Dreamy Motion", "Balanced Analytics"],
        index=0
    )
    motion_intensity = st.slider("✨ Background Brightness", 0.35, 1.0, 0.9, step=0.05)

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
    st.caption("✨ Live BG Canvas • 📊 Smart BI • 🧠 AI Diagrams • 📄 PDF")

render_full_background_motion(motion_style, motion_intensity)

st.markdown(
    """
    <div class="hero-box">
        <div>
            <span class="sticker-pill">✨ INSIGHTIQ STUDIO</span>
            <span class="sticker-pill sticker-pink">💖 LIVE FULL-SCREEN BACKDROP</span>
            <span class="sticker-pill sticker-green">📈 SMART FORECAST</span>
            <span class="sticker-pill sticker-amber">🧠 AI DIAGRAMS</span>
        </div>
        <div class="hero-title">InsightIQ Interactive Intelligence Hub</div>
        <div class="hero-sub">Live animated waves, glowing nodes, and aurora motion flowing behind glassy BI cards while you analyze data.</div>
    </div>
    """,
    unsafe_allow_html=True,
)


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
                    paper_bgcolor="rgba(10, 26, 50, 0.65)",
                    plot_bgcolor="rgba(6, 16, 32, 0.65)",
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
                    paper_bgcolor="rgba(10, 26, 50, 0.65)",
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
                    paper_bgcolor="rgba(10, 26, 50, 0.65)",
                    plot_bgcolor="rgba(6, 16, 32, 0.65)",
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
                        paper_bgcolor="rgba(10, 26, 50, 0.65)",
                        plot_bgcolor="rgba(6, 16, 32, 0.65)",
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
                paper_bgcolor="rgba(10, 26, 50, 0.65)",
                plot_bgcolor="rgba(6, 16, 32, 0.65)",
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
