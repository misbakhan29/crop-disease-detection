import streamlit as st
from PIL import Image
import tensorflow as tf
import numpy as np
import os
import io
import tempfile
import datetime
import requests
import matplotlib.pyplot as plt
import pandas as pd
from fpdf import FPDF
from gtts import gTTS
from gradcam import make_gradcam_heatmap, overlay_heatmap

# ─────────────────────────────────────────────
#  PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="AI Crop Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
html, body, [class*="css"] { font-family: 'Segoe UI', sans-serif; }
.block-container { padding: 1.5rem 2rem; }

.top-banner {
    background: linear-gradient(135deg, #1b5e20 0%, #4caf50 60%, #a5d6a7 100%);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    color: white;
    margin-bottom: 1.5rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.15);
}
.top-banner h1 { font-size: 2.4rem; margin: 0; font-weight: 800; }
.top-banner p  { font-size: 1rem; margin: 0.3rem 0 0; opacity: 0.9; }

.card {
    background: white;
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    margin-bottom: 1rem;
    border-left: 5px solid #4caf50;
}
.card-red   { border-left-color: #e53935; }
.card-amber { border-left-color: #fb8c00; }
.card-blue  { border-left-color: #1e88e5; }

.metric-row { display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1rem; }
.metric-box {
    flex: 1; min-width: 130px;
    background: #f1f8e9;
    border-radius: 12px;
    padding: 1rem;
    text-align: center;
    border: 1px solid #c8e6c9;
}
.metric-box .val { font-size: 2rem; font-weight: 800; color: #2e7d32; }
.metric-box .lbl { font-size: 0.78rem; color: #555; margin-top: 2px; }

.sev-bar-wrap { background: #eee; border-radius: 50px; height: 14px; margin: 6px 0; }
.sev-bar      { height: 14px; border-radius: 50px; }

.badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 50px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-left: 6px;
}
.badge-green  { background: #c8e6c9; color: #1b5e20; }
.badge-red    { background: #ffcdd2; color: #b71c1c; }
.badge-amber  { background: #ffe0b2; color: #e65100; }

section[data-testid="stSidebar"] { background: #f9fbe7; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []

# ─────────────────────────────────────────────
#  MODEL
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("plant_disease_model.h5")

model = load_model()

# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────
CLASS_NAMES = [
    "Pepper_Bacterial_spot",
    "Pepper_Healthy",
    "Potato_Early_blight",
    "Potato_Late_blight",
    "Tomato_Early_blight",
    "Tomato_Healthy",
    "Tomato_Late_blight",
]

TREATMENT = {
    "Pepper_Bacterial_spot": "Apply copper-based bactericide. Remove infected leaves. Avoid overhead irrigation.",
    "Pepper_Healthy":        "No treatment needed. Keep monitoring regularly.",
    "Potato_Early_blight":   "Apply chlorothalonil or mancozeb fungicide. Rotate crops annually.",
    "Potato_Late_blight":    "Remove and destroy infected plants immediately. Apply metalaxyl fungicide.",
    "Tomato_Early_blight":   "Remove infected lower leaves. Spray with copper fungicide every 7-10 days.",
    "Tomato_Healthy":        "No treatment needed. Maintain good field hygiene.",
    "Tomato_Late_blight":    "Use copper-based fungicide. Avoid overhead watering. Ensure good air circulation.",
}

COST_ESTIMATE = {
    "Pepper_Bacterial_spot": "Rs. 300-600 per acre (copper bactericide)",
    "Pepper_Healthy":        "No cost needed",
    "Potato_Early_blight":   "Rs. 400-700 per acre (mancozeb fungicide)",
    "Potato_Late_blight":    "Rs. 700-1,200 per acre (metalaxyl)",
    "Tomato_Early_blight":   "Rs. 350-650 per acre (copper fungicide)",
    "Tomato_Healthy":        "No cost needed",
    "Tomato_Late_blight":    "Rs. 600-1,000 per acre (copper fungicide)",
}

CROP_ICON = {"Pepper": "🌶️", "Potato": "🥔", "Tomato": "🍅"}

TEXT = {
    "English": {
        "disease": "Disease Detected", "confidence": "Confidence",
        "treatment": "Recommended Treatment", "warning": "⚠️ Low confidence — please consult an agronomist.",
        "severity": "Severity", "cost": "Estimated Treatment Cost",
    },
    "Hindi": {
        "disease": "रोग", "confidence": "विश्वास स्तर",
        "treatment": "उपचार", "warning": "⚠️ कम विश्वास — कृपया विशेषज्ञ से सलाह लें।",
        "severity": "गंभीरता", "cost": "अनुमानित लागत",
    },
    "Kannada": {
        "disease": "ರೋಗ", "confidence": "ವಿಶ್ವಾಸ ಮಟ್ಟ",
        "treatment": "ಚಿಕಿತ್ಸೆ", "warning": "⚠️ ವಿಶ್ವಾಸ ಕಡಿಮೆ — ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "severity": "ತೀವ್ರತೆ", "cost": "ಅಂದಾಜು ವೆಚ್ಚ",
    },
    "Telugu": {
        "disease": "రోగం", "confidence": "నమ్మకం",
        "treatment": "చికిత్స", "warning": "⚠️ నమ్మకం తక్కువ — నిపుణుడిని సంప్రదించండి.",
        "severity": "తీవ్రత", "cost": "అంచనా వ్యయం",
    },
    "Tamil": {
        "disease": "நோய்", "confidence": "நம்பிக்கை",
        "treatment": "சிகிச்சை", "warning": "⚠️ நம்பிக்கை குறைவு — நிபுணரை அணுகவும்.",
        "severity": "தீவிரம்", "cost": "மதிப்பீட்டு செலவு",
    },
}

LANG_CODE = {
    "English": "en", "Hindi": "hi",
    "Kannada": "kn", "Telugu": "te", "Tamil": "ta",
}

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────

def get_severity(confidence, disease):
    if "Healthy" in disease:
        return "Healthy", "#4caf50", 100
    if confidence >= 0.85:
        return "Severe", "#e53935", int(confidence * 100)
    elif confidence >= 0.65:
        return "Moderate", "#fb8c00", int(confidence * 100)
    else:
        return "Mild", "#fdd835", int(confidence * 100)


def get_weather(city):
    try:
        r = requests.get(f"https://wttr.in/{city}?format=j1", timeout=5)
        if r.status_code == 200:
            cur = r.json()["current_condition"][0]
            return {
                "temp_c":    cur["temp_C"],
                "humidity":  cur["humidity"],
                "desc":      cur["weatherDesc"][0]["value"],
                "wind_kmph": cur["windspeedKmph"],
            }
    except Exception:
        pass
    return None


def preprocess(img):
    arr = np.array(img.resize((224, 224))) / 255.0
    return np.expand_dims(arr, axis=0)


def predict_image(arr):
    preds = model.predict(arr, verbose=0)
    idx   = int(np.argmax(preds))
    return CLASS_NAMES[idx], float(np.max(preds)), preds[0]


def voice_output(text_str, lang_code="en"):
    tts = gTTS(text=text_str, lang=lang_code, slow=False)
    buf = io.BytesIO()
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


def generate_pdf(disease, confidence, treatment, cost, severity, img, city="N/A", weather=None):
    pdf = FPDF()
    pdf.add_page()

    # Header bar
    pdf.set_fill_color(27, 94, 32)
    pdf.rect(0, 0, 210, 30, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.set_xy(0, 8)
    pdf.cell(210, 12, "AI Crop Disease Detection Report", align="C")

    pdf.set_text_color(0, 0, 0)
    pdf.set_xy(10, 35)
    pdf.set_font("Helvetica", size=10)
    pdf.cell(0, 6, f"Date: {datetime.datetime.now().strftime('%d %b %Y  %H:%M')}", ln=True)
    pdf.cell(0, 6, f"Location: {city}", ln=True)
    pdf.ln(4)

    # Leaf image — use tempfile so it works on Windows, Mac, and Linux
    tmp = io.BytesIO()
    img.resize((300, 300)).save(tmp, format="JPEG")
    tmp.seek(0)
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tf_img:
        tf_img.write(tmp.read())
        tmp_path = tf_img.name
    pdf.image(tmp_path, x=10, y=pdf.get_y(), w=80)
    pdf.set_xy(100, pdf.get_y())

    # Results
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Diagnosis Summary", ln=True)
    pdf.set_font("Helvetica", size=11)
    for label, val in [
        ("Disease",    disease),
        ("Confidence", f"{confidence*100:.1f}%"),
        ("Severity",   severity),
        ("Est. Cost",  cost),
    ]:
        pdf.set_xy(100, pdf.get_y())
        pdf.cell(0, 7, f"{label} : {val}", ln=True)

    pdf.set_y(max(pdf.get_y(), 120))
    pdf.ln(4)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Recommended Treatment", ln=True)
    pdf.set_font("Helvetica", size=11)
    pdf.multi_cell(0, 7, treatment)

    if weather:
        pdf.ln(4)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Local Weather Conditions", ln=True)
        pdf.set_font("Helvetica", size=11)
        pdf.cell(0, 7, f"Temperature : {weather['temp_c']} C", ln=True)
        pdf.cell(0, 7, f"Humidity    : {weather['humidity']}%", ln=True)
        pdf.cell(0, 7, f"Condition   : {weather['desc']}", ln=True)

    pdf.ln(6)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 6, "Generated by AI Crop Disease Detector | For advisory use only.", align="C")

    return bytes(pdf.output())


def render_confidence_chart(probs):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    colors = ["#4caf50" if p == max(probs) else "#b0bec5" for p in probs]
    bars = ax.barh(CLASS_NAMES, probs * 100, color=colors, edgecolor="white", height=0.6)
    ax.set_xlabel("Confidence (%)")
    ax.set_xlim(0, 110)
    ax.set_facecolor("#f9fbe7")
    fig.patch.set_facecolor("#f9fbe7")
    ax.spines[["top", "right", "left"]].set_visible(False)
    for bar, p in zip(bars, probs):
        ax.text(p * 100 + 1, bar.get_y() + bar.get_height() / 2,
                f"{p*100:.1f}%", va="center", fontsize=8.5)
    plt.tight_layout()
    return fig

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    lang           = st.selectbox("🌐 Language", list(TEXT.keys()))
    city           = st.text_input("📍 Your City (for weather)", placeholder="e.g. Bengaluru")
    enable_voice   = st.toggle("🔊 Voice Output", value=False)
    enable_gradcam = st.toggle("🔬 Show Grad-CAM Heatmap", value=True)

    st.divider()
    st.markdown("### 📊 Session Analytics")
    total    = len(st.session_state.history)
    diseased = sum(1 for h in st.session_state.history if "Healthy" not in h["disease"])
    st.metric("Total Scans", total)
    st.metric("Diseased Detections", diseased)
    if total:
        st.metric("Healthy Rate", f"{((total - diseased) / total * 100):.0f}%")

    if st.button("🗑️ Clear History"):
        st.session_state.history = []
        st.rerun()

    st.divider()
    model_size = os.path.getsize("plant_disease_model.h5") / 1e6
    st.caption(f"🧠 Model: {model_size:.2f} MB")
    st.caption("Crops supported: Pepper 🌶️  Potato 🥔  Tomato 🍅")

# ─────────────────────────────────────────────
#  HEADER BANNER
# ─────────────────────────────────────────────
st.markdown("""
<div class="top-banner">
  <h1>🌿 AI Crop Disease Detector</h1>
  <p>Upload a leaf image or use your camera — get an instant AI diagnosis, treatment plan, weather risk alert, and a downloadable PDF report.</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  WEATHER BANNER
# ─────────────────────────────────────────────
weather_data = None
if city.strip():
    weather_data = get_weather(city.strip())
    if weather_data:
        hum      = int(weather_data["humidity"])
        hum_warn = hum > 70
        warn_badge = '<span class="badge badge-red">⚠️ High humidity — blight risk elevated!</span>' if hum_warn else ""
        st.markdown(f"""
        <div class="card {'card-red' if hum_warn else 'card-blue'}">
          <b>🌤️ Weather in {city.strip().title()}</b> — {weather_data['desc']}<br>
          🌡️ <b>{weather_data['temp_c']}°C</b> &nbsp;|&nbsp;
          💧 Humidity: <b>{hum}%</b> &nbsp;|&nbsp;
          💨 Wind: <b>{weather_data['wind_kmph']} km/h</b>
          {warn_badge}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.warning("⚠️ Could not fetch weather. Check city name or internet connection.")

# ─────────────────────────────────────────────
#  TABS
# ─────────────────────────────────────────────
tab_scan, tab_batch, tab_history, tab_analytics = st.tabs([
    "🔍 Scan", "📦 Batch Upload", "📋 History", "📊 Analytics"
])

# ══════════════════════════════════════════════
#  TAB 1 — SINGLE SCAN
# ══════════════════════════════════════════════
with tab_scan:
    input_method = st.radio(
        "Input method", ["📁 Upload Image", "📷 Use Camera"],
        horizontal=True, label_visibility="collapsed"
    )

    img_pil = None

    if input_method == "📁 Upload Image":
        demo_col, upload_col = st.columns([1, 3])
        with demo_col:
            if st.button("🎯 Load Demo Image"):
                try:
                    img_pil = Image.open("demo/tomato.jpg").convert("RGB")
                    st.success("Demo loaded!")
                except FileNotFoundError:
                    st.error("demo/tomato.jpg not found.")
        with upload_col:
            uploaded = st.file_uploader(
                "Upload a leaf image", type=["jpg", "jpeg", "png"],
                label_visibility="collapsed"
            )
            if uploaded:
                img_pil = Image.open(uploaded).convert("RGB")
    else:
        cam_snap = st.camera_input("Take a photo of the leaf")
        if cam_snap:
            img_pil = Image.open(cam_snap).convert("RGB")

    # ── ANALYSIS ──
    if img_pil is not None:
        arr = preprocess(img_pil)
        disease, confidence, all_probs = predict_image(arr)

        crop      = disease.split("_")[0]
        icon      = CROP_ICON.get(crop, "🌱")
        sev_label, sev_color, sev_pct = get_severity(confidence, disease)
        is_healthy = "Healthy" in disease
        lbl        = TEXT[lang]

        col_img, col_res = st.columns([1, 1.3], gap="large")

        with col_img:
            st.image(img_pil, caption="Uploaded Leaf", use_container_width=True)
            if enable_gradcam:
                try:
                    heatmap     = make_gradcam_heatmap(arr, model, "Conv_1")
                    cam_overlay = overlay_heatmap(heatmap, np.array(img_pil.resize((224, 224))))
                    st.image(cam_overlay, caption="🔬 Grad-CAM — Model Attention", use_container_width=True)
                except Exception as e:
                    st.caption(f"Grad-CAM unavailable: {e}")

        with col_res:
            badge_cls = "badge-green" if is_healthy else ("badge-red" if sev_label == "Severe" else "badge-amber")
            st.markdown(f"""
            <div class="card {'card-red' if not is_healthy else ''}">
              <div style="font-size:1rem;color:#555;">{lbl['disease']}</div>
              <div style="font-size:1.6rem;font-weight:800;">{icon} {disease.replace('_',' ')}</div>
              <span class="badge {badge_cls}">{sev_label}</span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="metric-row">
              <div class="metric-box">
                <div class="val">{confidence*100:.1f}%</div>
                <div class="lbl">{lbl['confidence']}</div>
              </div>
              <div class="metric-box">
                <div class="val" style="color:{'#e53935' if not is_healthy else '#2e7d32'};">{sev_label}</div>
                <div class="lbl">{lbl['severity']}</div>
              </div>
            </div>
            <div class="sev-bar-wrap">
              <div class="sev-bar" style="width:{sev_pct}%;background:{sev_color};"></div>
            </div>
            """, unsafe_allow_html=True)

            if confidence < 0.6:
                st.warning(lbl["warning"])

            st.markdown(f"""
            <div class="card card-blue" style="margin-top:0.8rem;">
              <b>💊 {lbl['treatment']}</b><br>
              <span style="font-size:0.95rem;">{TREATMENT[disease]}</span>
            </div>
            <div class="card card-amber">
              <b>💰 {lbl['cost']}</b><br>
              <span style="font-size:0.95rem;">{COST_ESTIMATE[disease]}</span>
            </div>
            """, unsafe_allow_html=True)

            query    = f"agricultural+supply+store+near+{city.strip().replace(' ','+') or 'me'}"
            maps_url = f"https://www.google.com/maps/search/{query}"
            st.markdown(f"🏪 [Find Nearby Agri Stores on Google Maps]({maps_url})")

        # Confidence chart
        st.markdown("#### 📈 Confidence Across All Classes")
        fig = render_confidence_chart(all_probs)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        # Side-by-side original vs heatmap (download quality)
        if enable_gradcam:
            try:
                fig2, axes = plt.subplots(1, 2, figsize=(10, 4))
                axes[0].imshow(img_pil.resize((224, 224)))
                axes[0].set_title("Original Leaf", fontsize=13)
                axes[0].axis("off")
                heatmap2    = make_gradcam_heatmap(arr, model, "Conv_1")
                cam_overlay2 = overlay_heatmap(heatmap2, np.array(img_pil.resize((224, 224))))
                axes[1].imshow(cam_overlay2)
                axes[1].set_title("Grad-CAM Attention", fontsize=13)
                axes[1].axis("off")
                plt.suptitle(f"{disease.replace('_',' ')}  |  {confidence*100:.1f}% confidence", fontsize=11)
                plt.tight_layout()
                st.markdown("#### 🔬 Side-by-Side Comparison")
                st.pyplot(fig2, use_container_width=True)
                plt.close(fig2)
            except Exception:
                pass

        # Voice output
        if enable_voice:
            speak = (
                f"Disease detected: {disease.replace('_', ' ')}. "
                f"Confidence: {confidence*100:.0f} percent. "
                f"Severity: {sev_label}. "
                f"Treatment: {TREATMENT[disease]}"
            )
            try:
                audio_bytes = voice_output(speak, LANG_CODE.get(lang, "en"))
                st.audio(audio_bytes, format="audio/mp3")
            except Exception as e:
                st.caption(f"Voice unavailable: {e}")

        # PDF Download
        st.markdown("#### 📄 Download Report")
        pdf_bytes = generate_pdf(
            disease, confidence, TREATMENT[disease],
            COST_ESTIMATE[disease], sev_label, img_pil,
            city or "N/A", weather_data
        )
        st.download_button(
            label="⬇️ Download PDF Report",
            data=pdf_bytes,
            file_name=f"crop_report_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

        # Save to history
        record = {
            "time":       datetime.datetime.now().strftime("%d %b %Y %H:%M"),
            "disease":    disease,
            "confidence": f"{confidence*100:.1f}%",
            "severity":   sev_label,
            "treatment":  TREATMENT[disease],
        }
        if not st.session_state.history or st.session_state.history[-1].get("time") != record["time"]:
            st.session_state.history.append(record)

# ══════════════════════════════════════════════
#  TAB 2 — BATCH UPLOAD
# ══════════════════════════════════════════════
with tab_batch:
    st.markdown("### 📦 Batch Leaf Scanner")
    st.caption("Upload multiple images at once — get a full summary table and CSV export.")

    files = st.file_uploader(
        "Upload multiple leaf images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="batch_uploader",
    )

    if files:
        results = []
        prog    = st.progress(0, text="Scanning images…")

        for i, f in enumerate(files):
            img_b = Image.open(f).convert("RGB")
            arr_b = preprocess(img_b)
            dis_b, conf_b, _ = predict_image(arr_b)
            sev_b, _, _      = get_severity(conf_b, dis_b)
            results.append({
                "File":       f.name,
                "Disease":    dis_b.replace("_", " "),
                "Confidence": f"{conf_b*100:.1f}%",
                "Severity":   sev_b,
                "Treatment":  TREATMENT[dis_b],
                "Est. Cost":  COST_ESTIMATE[dis_b],
            })
            prog.progress((i + 1) / len(files), text=f"Scanning {i+1}/{len(files)}…")

        prog.empty()
        df = pd.DataFrame(results)
        st.dataframe(df, use_container_width=True, hide_index=True)

        csv = df.to_csv(index=False).encode()
        st.download_button(
            "⬇️ Download CSV Summary", data=csv,
            file_name="batch_scan_results.csv", mime="text/csv",
            use_container_width=True,
        )

        st.markdown("#### Scanned Images")
        cols = st.columns(min(len(files), 4))
        for i, f in enumerate(files):
            f.seek(0)
            img_t = Image.open(f).convert("RGB")
            cols[i % 4].image(img_t, caption=results[i]["Disease"], use_container_width=True)
    else:
        st.info("Upload multiple images above to batch-scan them all at once.")

# ══════════════════════════════════════════════
#  TAB 3 — HISTORY
# ══════════════════════════════════════════════
with tab_history:
    st.markdown("### 📋 Scan History (this session)")
    if st.session_state.history:
        df_h = pd.DataFrame(st.session_state.history[::-1])
        st.dataframe(df_h, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download History CSV",
            data=df_h.to_csv(index=False).encode(),
            file_name="scan_history.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.info("No scans yet. Go to the **Scan** tab and analyse a leaf!")

# ══════════════════════════════════════════════
#  TAB 4 — ANALYTICS
# ══════════════════════════════════════════════
with tab_analytics:
    st.markdown("### 📊 Session Analytics")
    hist = st.session_state.history

    if len(hist) < 1:
        st.info("Scan at least one image to see analytics.")
    else:
        df_a = pd.DataFrame(hist)
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Disease Distribution")
            counts = df_a["disease"].value_counts()
            colors_pie = ["#4caf50" if "Healthy" in d else "#e53935" for d in counts.index]
            fig1, ax1 = plt.subplots(figsize=(5, 4))
            ax1.pie(counts, labels=[c.replace("_", " ") for c in counts.index],
                    autopct="%1.0f%%", colors=colors_pie, startangle=140)
            fig1.patch.set_facecolor("#f9fbe7")
            st.pyplot(fig1)
            plt.close(fig1)

        with col2:
            st.markdown("#### Severity Breakdown")
            sev_counts  = df_a["severity"].value_counts()
            sev_colors  = {"Healthy": "#4caf50", "Mild": "#fdd835",
                           "Moderate": "#fb8c00", "Severe": "#e53935"}
            fig2, ax2 = plt.subplots(figsize=(5, 4))
            ax2.bar(sev_counts.index, sev_counts.values,
                    color=[sev_colors.get(s, "#999") for s in sev_counts.index],
                    edgecolor="white", width=0.5)
            ax2.set_facecolor("#f9fbe7")
            fig2.patch.set_facecolor("#f9fbe7")
            ax2.spines[["top", "right"]].set_visible(False)
            ax2.set_ylabel("Count")
            st.pyplot(fig2)
            plt.close(fig2)

        st.markdown("#### Confidence Trend (scan order)")
        df_a["conf_num"] = df_a["confidence"].str.replace("%", "").astype(float)
        fig3, ax3 = plt.subplots(figsize=(10, 3))
        ax3.plot(range(1, len(df_a)+1), df_a["conf_num"],
                 marker="o", color="#4caf50", linewidth=2)
        ax3.axhline(60, color="#e53935", linestyle="--", linewidth=1, label="60% threshold")
        ax3.set_xlabel("Scan #")
        ax3.set_ylabel("Confidence (%)")
        ax3.set_facecolor("#f9fbe7")
        fig3.patch.set_facecolor("#f9fbe7")
        ax3.spines[["top", "right"]].set_visible(False)
        ax3.legend()
        st.pyplot(fig3)
        plt.close(fig3)

# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="text-align:center;color:#888;font-size:0.82rem;">
  🌿 AI Crop Disease Detector &nbsp;|&nbsp; Built with Streamlit & TensorFlow &nbsp;|&nbsp; For advisory use only.
</div>
""", unsafe_allow_html=True)