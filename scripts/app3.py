# app.py
import streamlit as st
import plotly.graph_objects as go
from inference_multi import predict_audio
import json
from fpdf import FPDF
import tempfile
import os
import numpy as np
import librosa

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="InstruNetAI",
    page_icon="🎵",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
    font-family: 'Sans-serif';
}
.glass-container {
    background: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 20px;
    padding: 20px;
    margin-bottom: 20px;
    backdrop-filter: blur(10px);
    color: white;
}
@keyframes slideIn {
    from {opacity:0; transform: translateY(-30px);}
    to {opacity:1; transform: translateY(0);}
}
.header-title {
    font-size: 3rem;
    font-weight: 800;
    text-align: center;
    animation: slideIn 1s ease-out;
}
.header-subtitle {
    text-align: center;
    font-size: 1.2rem;
    color: #d1d1d1;
    margin-bottom: 40px;
    animation: slideIn 1.5s ease-out;
}
.stButton>button {
    background-color: #ff9800 !important;
    color: black !important;
    font-weight: 700;
    border-radius: 12px;
}
.result-banner {
    background: #0f8a3c;
    font-size: 1.8rem;
    text-align: center;
    padding: 20px;
    border-radius: 20px;
    margin-bottom: 25px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<div class="header-title">🎵 InstruNetAI</div>', unsafe_allow_html=True)
st.markdown('<div class="header-subtitle">Musical Instrument Recognition from Audio</div>', unsafe_allow_html=True)

# ---------------- TOP SECTION ----------------
left_col, right_col = st.columns(2)

with left_col:
    st.markdown('<div class="glass-container">', unsafe_allow_html=True)
    st.subheader("🎧 Upload Audio")
    uploaded_file = st.file_uploader("Supported formats: WAV, MP3", type=["wav", "mp3"])
    st.markdown('</div>', unsafe_allow_html=True)

with right_col:
    st.markdown('<div class="glass-container">', unsafe_allow_html=True)
    st.subheader("📝 How it works")
    st.markdown("""
    - 🎶 Audio → spectrogram  
    - 🤖 CNN-based model inference  
    - 🎷 Threshold-based instrument detection
    """)
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- PREDICTION ----------------
if uploaded_file:
    threshold = st.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.5,
        step=0.05,
        help="Only instruments above this confidence are shown"
    )

    if st.button("Predict Instrument(s)"):
        with st.spinner("Running inference..."):
            try:
                # Save uploaded file temporarily
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(uploaded_file.getbuffer())
                    temp_path = tmp.name

                # --- Predict instruments ---
                predicted, probs = predict_audio(temp_path)

                # --- Load audio for waveform visualization ---
                y, sr = librosa.load(temp_path, sr=None)
                duration = len(y) / sr
                times = np.linspace(0, duration, num=len(y))
                amplitude = np.abs(y)

            except Exception as e:
                st.error(f"Inference failed: {e}")
                predicted, probs = {}, {}
                y, times, amplitude = np.array([]), np.array([]), np.array([])

            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)

        # ---------------- RESULTS ----------------
        if not probs:
            st.warning("Model did not return valid predictions.")
        else:
            # Sort probabilities
            sorted_probs = sorted(probs.items(), key=lambda x: x[1], reverse=True)
            top_instrument, top_conf = sorted_probs[0]

            # Filter instruments above threshold
            filtered = {k: float(v) for k, v in probs.items() if float(v) >= threshold}
            if top_instrument not in filtered:
                filtered[top_instrument] = float(top_conf)

            # Result Banner
            st.markdown(
                f'<div class="result-banner">Detected: {", ".join(filtered.keys())}</div>',
                unsafe_allow_html=True
            )

            # ---------------- Instrument Probabilities ----------------
            st.subheader("📊 Instrument Probabilities (All Instruments)")
            all_instruments = list(probs.keys())
            all_confidences = [float(probs[k]) for k in all_instruments]

            fig_prob = go.Figure(go.Bar(
                x=all_instruments,
                y=all_confidences,
                marker_color='mediumpurple'
            ))
            fig_prob.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white',
                yaxis=dict(title='Probability'),
                xaxis=dict(title='Instrument')
            )
            st.plotly_chart(fig_prob, use_container_width=True)

            # ---------------- Waveform ----------------
            if len(y) > 0:
                st.subheader("🔊 Audio Waveform / Intensity Over Time")
                fig_wave = go.Figure()
                fig_wave.add_trace(go.Scatter(
                    x=times,
                    y=amplitude,
                    mode='lines',
                    line=dict(color='orange'),
                    name='Amplitude'
                ))
                fig_wave.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='white',
                    yaxis=dict(title='Amplitude'),
                    xaxis=dict(title='Time (s)')
                )
                st.plotly_chart(fig_wave, use_container_width=True)

            # ---------------- EXPORT ----------------
            st.subheader("💾 Export Options")
            col1, col2 = st.columns(2)

            with col1:
                json_data = json.dumps(
                    {"predicted": list(filtered.keys()), "probabilities": probs},
                    indent=4
                )
                st.download_button(
                    "⬇️ Export JSON",
                    data=json_data,
                    file_name="InstruNetAI_prediction.json",
                    mime="application/json"
                )

            with col2:
                pdf = FPDF()
                pdf.add_page()
                pdf.set_font("Arial", 'B', 16)
                pdf.cell(0, 10, "InstruNetAI Prediction Report", ln=True, align="C")
                pdf.ln(10)
                pdf.set_font("Arial", size=12)
                pdf.multi_cell(
                    0, 8,
                    "Detected Instruments (Above Threshold):\n" +
                    "\n".join([f"{k}: {v:.2f}" for k, v in filtered.items()]) +
                    "\n\nAll Instrument Probabilities:\n" +
                    "\n".join([f"{k}: {float(v):.2f}" for k, v in probs.items()])
                )

                pdf_bytes = pdf.output(dest="S").encode("latin1")
                st.download_button(
                    "⬇️ Export PDF",
                    data=pdf_bytes,
                    file_name="InstruNetAI_prediction.pdf",
                    mime="application/pdf"
                )
