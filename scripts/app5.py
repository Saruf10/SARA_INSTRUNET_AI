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

# ---------------- SESSION STATE ----------------
if "history" not in st.session_state:
    st.session_state.history = []

if "colors" not in st.session_state:
    st.session_state.colors = ['#FF5733', '#33FF57', '#3357FF', '#F333FF', '#FFC300', '#33FFF3']

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stApp {background: linear-gradient(135deg, #0f2027, #203a43, #2c5364); color: white; font-family: Arial;}
.glass-card {background: rgba(255,255,255,0.08); border-radius: 20px; padding: 20px; margin-bottom: 20px;
backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.2);}
.result-banner {background: #0f8a3c; font-size: 1.8rem; text-align: center; padding: 20px;
border-radius: 20px; margin-bottom: 25px; font-weight: bold;}
.multi-banner {background: #ff5722; font-size: 1.6rem; text-align: center; padding: 15px;
border-radius: 15px; margin-bottom: 20px;}
.badge {display: inline-block; padding: 6px 12px; border-radius: 12px; margin: 4px;
font-weight: bold; color: white;}
.stButton>button {background-color: #ff9800 !important; color: black !important;
font-weight: 700; border-radius: 12px;}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
tab = st.sidebar.radio("Navigation", ["Home", "Prediction", "History"])

# ---------------- FUNCTIONS ----------------
def process_audio(file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        tmp.write(file.getbuffer())
        path = tmp.name

    predicted, probs = predict_audio(path)
    filtered = {k: float(v) for k, v in probs.items() if float(v) > 0.01}
    is_multi = len(filtered) > 1

    y, sr = librosa.load(path, sr=None)
    times = np.linspace(0, len(y)/sr, num=len(y))
    amplitude = np.abs(y)

    os.remove(path)
    return filtered, is_multi, times, amplitude, probs

# ---------------- HOME ----------------
if tab == "Home":
    st.markdown('<div class="glass-card"><h1 style="text-align:center;">🎵 InstruNetAI</h1></div>', unsafe_allow_html=True)
    st.markdown("""
    **InstruNetAI** is a multi-label musical instrument recognition system  
    capable of detecting overlapping instruments from a single audio input.
    """)
    st.markdown("""
    **Pipeline**
    - Audio → Spectrogram  
    - CNN-based Multi-Label Model  
    - Probability-based Instrument Detection  
    - Interactive Visualization & PDF Reports
    """)

# ---------------- PREDICTION ----------------
elif tab == "Prediction":
    st.markdown('<div class="glass-card"><h2>🎧 Upload Audio</h2></div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload audio (WAV / MP3)", type=["wav", "mp3"])
    if uploaded_file:
        st.audio(uploaded_file)

    uploaded_file2 = st.file_uploader("Optional comparison audio", type=["wav", "mp3"])
    if uploaded_file2:
        st.audio(uploaded_file2)

    if uploaded_file and st.button("Predict Instrument(s)"):
        filtered, is_multi, times, amp, probs = process_audio(uploaded_file)
        st.session_state.history.append(uploaded_file)

        if uploaded_file2:
            filtered2, _, times2, amp2, _ = process_audio(uploaded_file2)
            st.session_state.history.append(uploaded_file2)
        else:
            filtered2 = None

        if is_multi:
            st.markdown('<div class="multi-banner">🎶 Multi-Instrument Audio Detected</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="result-banner">Detected: {list(filtered.keys())[0]}</div>', unsafe_allow_html=True)

        tab1, tab2 = st.tabs(["🔊 Waveform", "📊 Probabilities & Export"])

        # -------- WAVEFORM --------
        with tab1:
            fig_wave = go.Figure()
            fig_wave.add_trace(go.Scatter(x=times, y=amp, mode='lines', name="Amplitude"))
            for i, (inst, conf) in enumerate(filtered.items()):
                fig_wave.add_trace(go.Scatter(
                    x=times,
                    y=amp * conf,
                    fill='tozeroy',
                    name=f"{inst} intensity",
                    fillcolor=st.session_state.colors[i % len(st.session_state.colors)]
                ))
            fig_wave.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_wave, use_container_width=True)
            fig_wave.write_image("waveform_main.png")

            if uploaded_file2:
                fig_wave2 = go.Figure()
                fig_wave2.add_trace(go.Scatter(x=times2, y=amp2, mode='lines', name="Amplitude"))
                fig_wave2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig_wave2, use_container_width=True)
                fig_wave2.write_image("waveform_compare.png")

        # -------- PROBABILITY + PDF --------
        with tab2:
            for i, (inst, conf) in enumerate(filtered.items()):
                st.markdown(
                    f'<div class="badge" style="background:{st.session_state.colors[i]};">'
                    f'{inst}: {conf:.2f}</div>',
                    unsafe_allow_html=True
                )

            pdf = FPDF()
            pdf.set_auto_page_break(auto=True, margin=15)
            pdf.add_page()

            pdf.set_font("Arial", 'B', 16)
            pdf.cell(0, 10, "InstruNetAI Prediction Report", ln=True, align="C")
            pdf.ln(5)

            pdf.set_font("Arial", size=12)
            pdf.multi_cell(
                0, 8,
                f"Multi-Instrument Audio: {'Yes' if is_multi else 'No'}\n\n" +
                "\n".join([f"{k}: {v:.2f}" for k, v in filtered.items()])
            )

            pdf.ln(5)
            pdf.cell(0, 8, "Primary Audio Waveform", ln=True)
            pdf.image("waveform_main.png", w=180)
            pdf.ln(10)

            if uploaded_file2:
                pdf.cell(0, 8, "Comparison Audio Waveform", ln=True)
                pdf.image("waveform_compare.png", w=180)

            pdf_bytes = pdf.output(dest="S").encode("latin1")

            st.download_button(
                "⬇️ Export PDF Report",
                data=pdf_bytes,
                file_name="InstruNetAI_prediction.pdf",
                mime="application/pdf"
            )

# ---------------- HISTORY ----------------
elif tab == "History":
    st.markdown('<div class="glass-card"><h2>📂 Uploaded Audio History</h2></div>', unsafe_allow_html=True)
    if st.session_state.history:
        for f in reversed(st.session_state.history):
            st.write(f.name)
            st.audio(f)
    else:
        st.info("No audio uploaded yet.")