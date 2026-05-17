# app.py
import streamlit as st
import pandas as pd
from inference_multi import predict_audio
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="InstruNetAI",
    page_icon="🎶",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
/* Main background */
.stApp {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
    color: white;
}

/* Title */
.main-title {
    font-size: 3rem;
    font-weight: 800;
    text-align: center;
    color: #f9f9f9;
    margin-bottom: 0.2em;
}

/* Subtitle */
.subtitle {
    text-align: center;
    font-size: 1.1rem;
    color: #d1d1d1;
    margin-bottom: 2em;
}

/* Card style */
.card {
    background: rgba(255, 255, 255, 0.08);
    padding: 25px;
    border-radius: 18px;
    margin-bottom: 20px;
}

/* Button */
div.stButton > button {
    background-color: #ff9800;
    color: black;
    border-radius: 12px;
    font-size: 16px;
    font-weight: 600;
    padding: 0.6em 1.2em;
    border: none;
}
div.stButton > button:hover {
    background-color: #ffc107;
    color: black;
}

/* Success / warning text */
.success-text {
    font-size: 1.2rem;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown('<div class="main-title">🎵 InstruNetAI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">AI-powered Musical Instrument Recognition from Audio</div>',
    unsafe_allow_html=True
)

# ---------------- LAYOUT ----------------
left_col, right_col = st.columns([1, 1])

# ---------------- LEFT: UPLOAD ----------------
with left_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🎧 Upload Audio")
    uploaded_file = st.file_uploader(
        "Supported formats: WAV, MP3",
        type=["wav", "mp3"]
    )
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- RIGHT: INFO ----------------
with right_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🎼 How it works")
    st.write(
        """
        - Audio is converted into a spectrogram  
        - A **CNN-based multi-label model** analyzes the sound  
        - Multiple instruments can be detected simultaneously  
        """
    )
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- PROCESSING ----------------
if uploaded_file is not None:
    temp_file_path = "temp_audio_file.wav"
    with open(temp_file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("🔊 Audio Preview")
    st.audio(temp_file_path)
    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("🎯 Predict Instrument(s)"):
        with st.spinner("Running inference..."):
            try:
                predicted, probs = predict_audio(temp_file_path)

                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.subheader("🎶 Prediction Results")

                if predicted:
                    st.success("Detected: " + ", ".join(predicted))
                else:
                    st.warning("No instrument detected above threshold.")

                probs_df = pd.DataFrame(
                    list(probs.items()),
                    columns=["Instrument", "Probability"]
                )
                probs_df["Probability"] = probs_df["Probability"].astype(float)

                st.subheader("📊 Confidence Scores")
                st.bar_chart(probs_df.set_index("Instrument"))

                st.markdown('</div>', unsafe_allow_html=True)

            except Exception as e:
                st.error(f"❌ Error during prediction: {e}")

else:
    st.info("👆 Upload an audio file to begin.")
