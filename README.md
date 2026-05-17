# InstruNetAI: Multi-Label Musical Instrument Recognition

InstruNetAI is a deep learning project that detects one or more instruments from an audio clip using a CNN-based multi-label classifier trained on mel spectrogram features.

## Features
- Multi-label instrument prediction from WAV/MP3 audio
- Streamlit web interface for interactive inference
- Confidence visualization for each instrument class
- Training, evaluation, and inference scripts

## Project Structure
- `scripts/` - Streamlit apps, training, evaluation, and inference code
- `outputs/models/` - Trained model artifact used for inference
- `outputs/label_mapping.pkl` - Class label mapping for predictions
- `requirements.txt` - Python dependencies

## Setup
```powershell
cd SARA_INSTRUNET_AI
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the App
```powershell
streamlit run scripts\app.py
```

Alternative UI:
```powershell
streamlit run scripts\ui_app.py
```

## Notes
- Large datasets are intentionally excluded from this repo.
- If you retrain the model, place updated artifacts in `outputs/models/` and `outputs/label_mapping.pkl`.

## Tech Stack
Python, TensorFlow/Keras, Librosa, NumPy, Pandas, Scikit-learn, Streamlit, Plotly
