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
    # Full-viewport animated background canvas + SVG waves (100% reliable, never breaks)
    opacity_val = max(0.25, min(0.95, float(intensity)))
    speed_mult = 1.6 if motion_style == "Energetic Data Flow" else (0.75 if motion_style == "Calm Pastel Waves" else 1.1)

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
          background: #050d1c;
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

        const palette = styleMode === "Calm Pastel Waves"
          ? ["#7dd3fc", "#f9a8d4", "#6ee7b7", "#c4b5fd"]
          : ["#38bdf8", "#818cf8", "#2dd4bf", "#f472b6"];

        const nodes = Array.from({{ length: 46 }}, (_, i) => ({{
          x: Math.random() * 1920,
          y: Math.random() * 1080,
          vx: (Math.random() - 0.5) * 0.7 * speed,
          vy: (Math.random() - 0.5) * 0.7 * speed,
          r: 2.2 + Math.random() * 3.4,
          color: palette[i % palette.length],
          pulse: Math.random() * Math.PI * 2
        }}));

        const bars = Array.from({{ length: 18 }}, (_, i) => ({{
          idx: i,
          base: 0.25 + Math.random() * 0.55,
          phase: i * 0.45
        }}));

        let t = 0;
        function draw() {{
          t += 0.016 * speed;
          ctx.clearRect(0, 0, w, h);

          // Rich dark-navy gradient wash
          const grad = ctx.createLinearGradient(0, 0, w, h);
          grad.addColorStop(0, "rgba(10, 26, 54, 0.92)");
          grad.addColorStop(0.5, "rgba(7, 17, 36, 0.88)");
          grad.addColorStop(1, "rgba(15, 23, 48, 0.94)");
          ctx.fillStyle = grad;
          ctx.fillRect(0, 0, w, h);

          // Soft glowing orbs
          const orbs = [
            {{ x: w * (0.22 + 0.06 * Math.sin(t * 0.6)), y: h * (0.28 + 0.05 * Math.cos(t * 0.5)), r: Math.min(w, h) * 0.28, c: "rgba(56, 189, 248, 0.14)" }},
            {{ x: w * (0.78 + 0.06 * Math.cos(t * 0.5)), y: h * (0.68 + 0.06 * Math.sin(t * 0.45)), r: Math.min(w, h) * 0.32, c: "rgba(244, 114, 182, 0.12)" }},
            {{ x: w * 0.5, y: h * (0.48 + 0.05 * Math.sin(t * 0.4)), r: Math.min(w, h) * 0.25, c: "rgba(45, 212, 191, 0.10)" }}
          ];
          for (const o of orbs) {{
            const rg = ctx.createRadialGradient(o.x, o.y, 10, o.x, o.y, o.r);
            rg.addColorStop(0, o.c);
            rg.addColorStop(1, "rgba(0,0,0,0)");
            ctx.fillStyle = rg;
            ctx.beginPath();
            ctx.arc(o.x, o.y, o.r, 0, Math.PI * 2);
            ctx.fill();
          }}

          // Animated BI trend waves in background
          for (let waveIdx = 0; waveIdx < 2; waveIdx++) {{
            ctx.beginPath();
            for (let x = 0; x <= w; x += 24) {{
              const y = h * (0.62 + waveIdx * 0.14)
                + Math.sin(x * 0.0055 + t * (1.2 + waveIdx * 0.35) + waveIdx) * (26 + waveIdx * 10)
                + Math.cos(x * 0.012 - t * 0.8) * 10;
              if (x === 0) ctx.moveTo(x, y);
              else ctx.lineTo(x, y);
            }}
            ctx.strokeStyle = waveIdx === 0
              ? `rgba(56, 189, 248, ${{0.22 * alphaScale}})`
              : `rgba(244, 114, 182, ${{0.18 * alphaScale}})`;
            ctx.lineWidth = 2.2;
            ctx.stroke();
          }}

          // Subtle animated bar-chart silhouette along bottom
          const barAreaW = w * 0.86;
          const startX = w * 0.07;
          const slotW = barAreaW / bars.length;
          for (const b of bars) {{
            const amp = (0.35 + 0.65 * (0.5 + 0.5 * Math.sin(t * 1.8 + b.phase))) * b.base * (h * 0.22);
            const bx = startX + b.idx * slotW + slotW * 0.2;
            const bw = slotW * 0.55;
            const by = h - amp - 12;
            ctx.fillStyle = `rgba(125, 211, 252, ${{0.11 * alphaScale}})`;
            ctx.beginPath();
            ctx.roundRect(bx, by, bw, amp, 6);
            ctx.fill();
          }}

          // Connected data nodes & neural lines
          for (let i = 0; i < nodes.length; i++) {{
            const n = nodes[i];
            n.x += n.vx;
            n.y += n.vy;
            n.pulse += 0.04 * speed;
            if (n.x < -20) n.x = w + 20;
            if (n.x > w + 20) n.x = -20;
            if (n.y < -20) n.y = h + 20;
            if (n.y > h + 20) n.y = -20;

            for (let j = i + 1; j < nodes.length; j++) {{
              const m = nodes[j];
              const dx = n.x - m.x;
              const dy = n.y - m.y;
              const dist = Math.hypot(dx, dy);
              if (dist < 145) {{
                const lineAlpha = (1 - dist / 145) * 0.22 * alphaScale;
                ctx.strokeStyle = `rgba(125, 211, 252, ${{lineAlpha}})`;
                ctx.lineWidth = 1;
                ctx.beginPath();
                ctx.moveTo(n.x, n.y);
                ctx.lineTo(m.x, m.y);
                ctx.stroke();
              }}
            }}

            const glowR = n.r + Math.sin(n.pulse) * 1.1;
            ctx.fillStyle = n.color;
            ctx.globalAlpha = Math.min(1, 0.65 * alphaScale);
            ctx.beginPath();
            ctx.arc(n.x, n.y, glowR, 0, Math.PI * 2);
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

    # Inject fixed full-screen iframe into parent Streamlit document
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
        const srcDoc = {repr(bg_html)};
        frame.srcdoc = srcDoc;
      }})();
    </script>
    """
    components.html(parent_script, height=0, width=0)


def render_mini_motion_widget(widget_type: str, height: int = 115):
    if widget_type == "data_stream":
        inner = """
        <canvas id="c1"></canvas>
        <script>
          const c = document.getElementById('c1'), ctx = c.getContext('2d');
          c.width = c.parentElement.clientWidth || 260; c.height = c.parentElement.clientHeight || 110;
          let p = 0;
          function loop(){
            p += 0.04; ctx.clearRect(0,0,c.width,c.height);
            ctx.fillStyle = 'rgba(8,22,44,0.85)'; ctx.fillRect(0,0,c.width,c.height);
            [0,1,2].forEach((row, idx) => {
              const y = 26 + idx*28;
              ctx.strokeStyle = 'rgba(56,189,248,0.25)'; ctx.beginPath(); ctx.moveTo(12,y); ctx.lineTo(c.width-12,y); ctx.stroke();
              const x = 12 + ((p*45 + idx*70) % Math.max(40, c.width-24));
              ctx.fillStyle = idx===0 ? '#38bdf8' : (idx===1 ? '#f472b6' : '#34d399');
              ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI*2); ctx.fill();
            });
            requestAnimationFrame(loop);
          } loop();
        </script>
        """
    elif widget_type == "growth_bars":
        inner = """
        <canvas id="c2"></canvas>
        <script>
          const c = document.getElementById('c2'), ctx = c.getContext('2d');
          c.width = c.parentElement.clientWidth || 220; c.height = c.parentElement.clientHeight || 110;
          let t = 0;
          function loop(){
            t += 0.05; ctx.clearRect(0,0,c.width,c.height);
            ctx.fillStyle = 'rgba(8,22,44,0.85)'; ctx.fillRect(0,0,c.width,c.height);
            const cols = 8, gap = 8, bw = (c.width - 24 - gap*(cols-1))/cols;
            for(let i=0;i<cols;i++){
              const hBar = 18 + (0.5 + 0.5*Math.sin(t + i*0.7)) * (c.height - 34);
              ctx.fillStyle = i%2===0 ? '#38bdf8' : '#f472b6';
              ctx.beginPath(); ctx.roundRect(12 + i*(bw+gap), c.height - 10 - hBar, bw, hBar, 5); ctx.fill();
            }
            requestAnimationFrame(loop);
          } loop();
        </script>
        """
    else:
        inner = """
        <canvas id="c3"></canvas>
        <script>
          const c = document.getElementById('c3'), ctx = c.getContext('2d');
          c.width = c.parentElement.clientWidth || 220; c.height = c.parentElement.clientHeight || 110;
          let t = 0;
          function loop(){
            t += 0.035; ctx.clearRect(0,0,c.width,c.height);
            ctx.fillStyle = 'rgba(8,22,44,0.85)'; ctx.fillRect(0,0,c.width,c.height);
            ctx.strokeStyle = '#6ee7b7'; ctx.lineWidth = 2.5; ctx.beginPath();
            for(let x=10; x<c.width-10; x+=6){
              const y = c.height/2 + Math.sin(x*0.04 + t)*18 + Math.cos(x*0.02 - t)*8;
              if(x===10) ctx.moveTo(x,y); else ctx.lineTo(x,y);
            }
            ctx.stroke();
            requestAnimationFrame(loop);
          } loop();
        </script>
        """

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <style>
        html, body {{ margin:0; padding:0; width:100%; height:100%; overflow:hidden; background:#08162c; border-radius:12px; }}
      </style>
    </head>
    <body>{inner}</body>
    </html>
    """
    components.html(html, height=height)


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
        background: rgba(7, 18, 36, 0.88) !important;
        backdrop-filter: blur(12px);
        border-right: 1px solid rgba(125, 211, 252, 0.2);
    }
    .hero-box {
        background: linear-gradient(125deg, rgba(15, 39, 76, 0.78) 0%, rgba(23, 58, 108, 0.74) 55%, rgba(9, 23, 46, 0.84) 100%);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(125, 211, 252, 0.34);
        border-radius: 20px;
        padding: 20px 24px;
        margin-bottom: 14px;
        box-shadow: 0 16px 38px rgba(0, 0, 0, 0.42);
    }
    .motion-strip {
        background: linear-gradient(90deg, rgba(12, 30, 58, 0.78), rgba(19, 47, 88, 0.76), rgba(12, 30, 58, 0.78));
        backdrop-filter: blur(10px);
        border: 1px solid rgba(125, 211, 252, 0.25);
        border-radius: 16px;
        padding: 12px 16px;
        margin-bottom: 16px;
        box-shadow: 0 10px 24px rgba(0, 0, 0, 0.3);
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
        font-size: 29px;
        font-weight: 800;
        color: #FFFFFF;
        margin: 4px 0 6px 0;
        letter-spacing: -0.3px;
    }
    .hero-sub {
        font-size: 13.8px;
        color: #C7DAF2;
        margin: 0;
    }
    div[data-testid="metric-container"] {
        background: rgba(11, 28, 54, 0.78);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(125, 211, 252, 0.24);
        border-radius: 16px;
        padding: 15px 18px;
        box-shadow: 0 8px 22px rgba(0, 0, 0, 0.3);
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
        box-shadow: 0 0 16px rgba(56, 189, 248, 0.25);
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


with st.sidebar:
    st.markdown("### ⚙️ Control Center")
    motion_style = st.selectbox(
        "🎞️ Background Motion Theme",
        ["Energetic Data Flow", "Calm Pastel Waves", "Balanced Analytics"],
        index=0
    )
    motion_intensity = st.slider("✨ Motion Glow Strength", 0.3, 1.0, 0.85, step=0.05)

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
    st.caption("✨ Live Canvas BG • 📊 Smart BI • 🧠 AI Diagrams • 📄 PDF")

render_full_background_motion(motion_style, motion_intensity)

# Top Hero + Live Mini Animation Card
h_col1, h_col2 = st.columns([4.3, 1.4])
with h_col1:
    st.markdown(
        """
        <div class="hero-box">
            <div>
                <span class="sticker-pill">✨ INSIGHTIQ STUDIO</span>
                <span class="sticker-pill sticker-pink">💖 LIVE FULL-SCREEN MOTION</span>
                <span class="sticker-pill sticker-green">📈 SMART FORECAST</span>
                <span class="sticker-pill sticker-amber">🧠 AI DIAGRAMS</span>
            </div>
            <div class="hero-title">InsightIQ Interactive Intelligence Hub</div>
            <div class="hero-sub">Continuous animated data waves & neural nodes behind glassmorphic BI cards, ML forecasting, what-if simulator, and AI diagrams.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with h_col2:
    st.markdown("**🎞️ Live Pulse**")
    render_mini_motion_widget("growth_bars", height=118)

# Project-Related Live Motion Reel Strip (3 smooth animated modules)
st.markdown('<div class="motion-strip">', unsafe_allow_html=True)
st.markdown("**🎬 Live Project Motion Reel — Data Pipeline • Metric Growth • Trend Forecast**")
r1, r2, r3 = st.columns(3)
with r1:
    render_mini_motion_widget("data_stream", height=96)
    st.caption("⚡ Pipeline Node Stream")
with r2:
    render_mini_motion_widget("growth_bars", height=96)
    st.caption("📊 Dynamic KPI Bars")
with r3:
    render_mini_motion_widget("trend_wave", height=96)
    st.caption("🔮 Predictive Trend Wave")
st.markdown("</div>", unsafe_allow_html=True)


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
                    paper_bgcolor="rgba(11, 28, 54, 0.78)",
                    plot_bgcolor="rgba(7, 18, 36, 0.78)",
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
                    paper_bgcolor="rgba(11, 28, 54, 0.78)",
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
                    paper_bgcolor="rgba(11, 28, 54, 0.78)",
                    plot_bgcolor="rgba(7, 18, 36, 0.78)",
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
                        paper_bgcolor="rgba(11, 28, 54, 0.78)",
                        plot_bgcolor="rgba(7, 18, 36, 0.78)",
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
                paper_bgcolor="rgba(11, 28, 54, 0.78)",
                plot_bgcolor="rgba(7, 18, 36, 0.78)",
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
