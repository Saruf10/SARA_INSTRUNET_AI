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
.stApp {background: linear-gradient(135deg, #0f2027, #203a43, #2c5364); color: white; font-family: 'Arial, sans-serif';}
.glass-card {background: rgba(255,255,255,0.08); border-radius: 20px; padding: 20px; margin-bottom: 20px; backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.2);}
.result-banner {background: #0f8a3c; font-size: 1.8rem; text-align: center; padding: 20px; border-radius: 20px; margin-bottom: 25px; font-weight: bold; box-shadow: 0 0 15px #0f8a3c;}
.multi-banner {background: #ff5722; font-size: 1.6rem; text-align: center; padding: 15px; border-radius: 15px; margin-bottom: 20px; box-shadow: 0 0 15px #ff5722;}
.stButton>button {background-color: #ff9800 !important; color: black !important; font-weight: 700; border-radius: 12px; padding: 10px 20px; transition: 0.3s;}
.stButton>button:hover {transform: scale(1.05); background-color: #ffc107 !important;}
.badge {display: inline-block; padding: 6px 12px; border-radius: 12px; margin-right: 6px; margin-bottom: 6px; font-weight: bold; color: white;}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR NAVIGATION ----------------
tab = st.sidebar.radio("Navigation", ["Home", "Prediction", "History"])

# ---------------- FUNCTIONS ----------------
def process_audio(file):
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(file.getbuffer())
            temp_path = tmp.name

        predicted, probs = predict_audio(temp_path)
        filtered = {k: float(v) for k, v in probs.items() if float(v) > 0.01}
        is_multi = len(filtered) > 1

        y, sr = librosa.load(temp_path, sr=None)
        duration = len(y)/sr
        times = np.linspace(0, duration, num=len(y))
        amplitude = np.abs(y)

        return filtered, is_multi, y, sr, times, amplitude, probs

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)

# ---------------- HOME TAB ----------------
if tab == "Home":
    st.markdown('<div class="glass-card"><h1 style="text-align:center;">🎵 InstruNetAI</h1></div>', unsafe_allow_html=True)
    st.subheader("What is InstruNetAI?")
    st.markdown("""
    InstruNetAI is an advanced **multi-instrument audio recognition system**.  
    It detects one or more instruments in an audio file and visualizes their intensity over time.
    """)
    st.subheader("How It Works")
    st.markdown("""
    1. 🎶 **Audio → Spectrogram**  
    2. 🤖 **CNN-based Model Inference**  
    3. 🎷 **Multi-Instrument Detection & Probabilities**  
    4. 💾 **Export JSON / PDF Reports**  
    """)

    # Interactive example: Dummy audio waveform
    st.subheader("Interactive Example Waveform")
    demo_duration = 2.0
    demo_times = np.linspace(0, demo_duration, 200)
    demo_amplitude = np.sin(2*np.pi*2*demo_times) + 0.5*np.sin(2*np.pi*5*demo_times)
    fig_demo = go.Figure()
    fig_demo.add_trace(go.Scatter(x=demo_times, y=demo_amplitude, mode='lines', line=dict(color='orange')))
    fig_demo.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                           font_color='white', yaxis=dict(title='Amplitude'), xaxis=dict(title='Time (s)'))
    st.plotly_chart(fig_demo, use_container_width=True)

# ---------------- PREDICTION TAB ----------------
elif tab == "Prediction":
    st.markdown('<div class="glass-card"><h2>🎧 Upload Audio</h2></div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Supported formats: WAV, MP3", type=["wav", "mp3"], key="pred_audio")
    if uploaded_file is not None:
        st.subheader("▶️ Listen Before Predicting")
        st.audio(uploaded_file, format='audio/wav')

    uploaded_file2 = st.file_uploader("Second audio for comparison (Optional)", type=["wav", "mp3"], key="comp_audio")
    if uploaded_file2 is not None:
        st.audio(uploaded_file2, format='audio/wav')

    if uploaded_file and st.button("Predict Instrument(s)"):
        # Process main audio
        filtered, is_multi, y, sr, times, amplitude, probs = process_audio(uploaded_file)
        # Add to history
        st.session_state.history.append(uploaded_file)

        # Process comparison audio
        if uploaded_file2:
            filtered2, is_multi2, y2, sr2, times2, amplitude2, probs2 = process_audio(uploaded_file2)
            st.session_state.history.append(uploaded_file2)
        else:
            filtered2, is_multi2, y2, sr2, times2, amplitude2, probs2 = None, None, None, None, None, None, None

        # ---------------- RESULTS ----------------
        if not filtered:
            st.warning("No instrument detected.")
        else:
            if is_multi:
                st.markdown('<div class="multi-banner">🎶 Multi-Instrument Audio Detected</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="result-banner">Detected: {list(filtered.keys())[0]}</div>', unsafe_allow_html=True)

            tab1, tab2 = st.tabs(["🔊 Waveform", "📊 Probabilities & Export"])
            # Waveform Tab
            with tab1:
                st.subheader("Waveform / Instrument Intensity")
                fig_wave = go.Figure()
                fig_wave.add_trace(go.Scatter(x=times, y=amplitude, mode='lines', line=dict(color='white'), name='Amplitude'))
                for i, (inst, conf) in enumerate(filtered.items()):
                    fig_wave.add_trace(go.Scatter(
                        x=times,
                        y=amplitude*conf,
                        fill='tozeroy', mode='none',
                        fillcolor=st.session_state['colors'][i % len(st.session_state['colors'])],
                        name=f"{inst} intensity"
                    ))
                fig_wave.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                                       font_color='white', yaxis=dict(title='Amplitude / Intensity'),
                                       xaxis=dict(title='Time (s)'), legend=dict(bgcolor='rgba(0,0,0,0)'))
                st.plotly_chart(fig_wave, use_container_width=True)

                # Comparison waveform
                if uploaded_file2:
                    st.subheader("Comparison Audio Waveform")
                    fig_wave2 = go.Figure()
                    fig_wave2.add_trace(go.Scatter(x=times2, y=amplitude2, mode='lines', line=dict(color='white'), name='Amplitude'))
                    for i, (inst, conf) in enumerate(filtered2.items()):
                        fig_wave2.add_trace(go.Scatter(
                            x=times2,
                            y=amplitude2*conf,
                            fill='tozeroy', mode='none',
                            fillcolor=st.session_state['colors'][i % len(st.session_state['colors'])],
                            name=f"{inst} intensity"
                        ))
                    fig_wave2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                                            font_color='white', yaxis=dict(title='Amplitude / Intensity'),
                                            xaxis=dict(title='Time (s)'), legend=dict(bgcolor='rgba(0,0,0,0)'))
                    st.plotly_chart(fig_wave2, use_container_width=True)

            # Probabilities & Export Tab
            with tab2:
                st.subheader("Instrument Probabilities")
                for i, (inst, conf) in enumerate(filtered.items()):
                    st.markdown(f'<div class="badge" style="background:{st.session_state["colors"][i % len(st.session_state["colors"])]};width:{conf*100}%">{inst}: {conf:.2f}</div>', unsafe_allow_html=True)

                if uploaded_file2:
                    st.subheader("Comparison Audio Probabilities")
                    for i, (inst, conf) in enumerate(filtered2.items()):
                        st.markdown(f'<div class="badge" style="background:{st.session_state["colors"][i % len(st.session_state["colors"])]};width:{conf*100}%">{inst}: {conf:.2f}</div>', unsafe_allow_html=True)

                col1, col2 = st.columns(2)
                with col1:
                    json_data = json.dumps({"multi_instrument": is_multi, "predictions": filtered}, indent=4)
                    st.download_button("⬇️ Export JSON", data=json_data, file_name="InstruNetAI_prediction.json", mime="application/json")
                with col2:
                    fig_wave.write_image("waveform.png")
                    pdf = FPDF()
                    pdf.add_page()
                    pdf.set_font("Arial", 'B', 16)
                    pdf.cell(0, 10, "InstruNetAI Prediction Report", ln=True, align="C")
                    pdf.ln(10)
                    pdf.set_font("Arial", size=12)
                    multi_text = "Yes" if is_multi else "No"
                    pdf.multi_cell(0, 8, f"Multi-Instrument Audio: {multi_text}\n\nDetected Instruments:\n" +
                                        "\n".join([f"{k}: {v:.2f}" for k, v in filtered.items()]) +
                                        "\n\nAll Instrument Probabilities:\n" +
                                        "\n".join([f"{k}: {float(v):.2f}" for k, v in probs.items()]))
                    pdf.image("waveform.png", x=10, y=90, w=180)
                    pdf_bytes = pdf.output(dest="S").encode("latin1")
                    st.download_button("⬇️ Export PDF with Waveform", data=pdf_bytes, file_name="InstruNetAI_prediction.pdf", mime="application/pdf")

# ---------------- HISTORY TAB ----------------
elif tab == "History":
    st.markdown('<div class="glass-card"><h2>📂 Previously Uploaded Audio</h2></div>', unsafe_allow_html=True)
    if st.session_state.history:
        for idx, file in enumerate(reversed(st.session_state.history)):
            st.write(f"File: {file.name}")
            st.audio(file, format='audio/wav')
            if st.button(f"Predict this audio again", key=f"history_{idx}"):
                st.session_state['pred_file'] = file
                st.experimental_rerun()
    else:
        st.info("No previous audio files in this session.")

