# Trackshift (NeuroTrack & ASD Prediction)

## 📌 Project Overview
Trackshift is a comprehensive multi-modal system designed to assist in neuro-developmental monitoring and attention tracking. The project consists of two core modules:
1.  **NeuroTrack / NeuroFocus**: A real-time attention monitoring system that uses computer vision to track user focus levels via webcam, streaming data to a modern dashboard.
2.  **ASD Predictive Model**: A machine learning tool that analyzes audio samples to detect early signs of Autism Spectrum Disorder (ASD) and depression.

## 🏗️ Architecture

The system follows a distributed micro-service architecture:

*   **Frontend (Dashboard)**: A React-based Single Page Application (SPA) that visualizes real-time data, generates reports, and manages user sessions.
*   **Attention Monitor Service**: A Python-based FastAPI backend that captures video feed, processes physiological cues (eye gaze, head pose), and pushes metrics to the frontend via WebSockets.
*   **ASD Analysis Tool**: A standalone Streamlit application that handles audio file processing, feature extraction (MFCCs, spectral features), and classification using a pre-trained ML model.

## 🔄 Data Flow

### 1. NeuroFocus (Attention Monitoring)
1.  **Input**: Webcam video feed is captured by the `ConnectionManager` in the Python backend.
2.  **Processing**: `OpenCV` and `Haar Cascades` detect faces and eyes. Geometric analysis calculates an "Attention Score" (0.0 - 1.0) based on:
    *   Eye visibility and alignment.
    *   Face position and orientation relative to the screen.
3.  **Transport**: JSON data containing the score and status (e.g., "Highly Focused", "Distracted") is broadcasted via **WebSockets** (`ws://localhost:8001/monitor/stream`).
4.  **Visualization**: The React frontend subscribes to the socket, updating real-time charts (`Recharts`) and MJPEG video previews.

### 2. ASD Prediction
1.  **Input**: User uploads a `.wav` file through the Streamlit UI.
2.  **Extraction**: `Librosa` extracts high-dimensional audio features (MFCCs, Chroma, Mel Spectrogram, Spectral Contrast).
3.  **Inference**: A pre-trained `Scikit-learn` classifier (`.pkl` model) processes the features.
4.  **Output**: The model outputs a binary prediction (ASD/Depression vs. Control) and a confidence probability score.

## 🛠️ Tech Stack

### Frontend
*   **Framework**: React (Vite)
*   **Language**: TypeScript
*   **Styling**: TailwindCSS
*   **Visualization**: Recharts
*   **Export**: jsPDF (for generating focus reports)

### Backend (Focus Monitor)
*   **Server**: FastAPI (Python)
*   **Concurrency**: AsyncIO, WebSockets
*   **Computer Vision**: OpenCV, MediaPipe (referenced in env), Haar Cascades
*   **Data Processing**: NumPy

### Backend (ASD Model)
*   **App Framework**: Streamlit
*   **Audio Processing**: Librosa
*   **Machine Learning**: Scikit-learn, Joblib
*   **Scientific Computing**: Pandas, NumPy, SciPy

## 📂 Project Layout

```
root/
├── neurotrack-frontend/          # React Dashboard
│   ├── src/                      # UI Components and Logic
│   ├── package.json              # Frontend dependencies
│   └── vite.config.ts            # Build configuration
│
├── neuro focus - Copy2/          # Attention Monitor Service
│   ├── attention_monitor_service.py # Core FastAPI/WebSocket server
│   ├── attention_monitor.py      # Standalone desktop script version
│   ├── data/                     # Haar Cascades and resources
│   └── requirements.txt          # Python dependencies
│
└── ASD_Predictive_Model_Project - Copy (2)/ # Audio Analysis Tool
    ├── audio_predict_app.py      # Streamlit Entry Point
    ├── audio_asd_model.pkl       # Pre-trained ML Model
    ├── requirements.txt          # Model dependencies
    └── src/                      # Training scripts and utilities
```

## 🌍 Real-World Use Cases

1.  **Remote Education**: Teachers can monitor the aggregate attention levels of a remote classroom to adjust pacing when students become distracted.
2.  **Therapeutic Assessment**: Clinicians can use specific audio samples to screen for biomarkers associated with ASD, aiding in early diagnosis.
3.  **Productivity Tracking**: Individuals can track their deep work sessions, receiving alerts when their focus drifts to improve studying habits.
4.  **Telehealth**: Non-invasive monitoring of patient engagement during virtual therapy sessions.

## 🚀 Getting Started

### Prerequisites
*   Node.js (v18+)
*   Python (v3.9+)

### 1. Start the Attention Service
```bash
cd "neuro focus - Copy2"
pip install -r requirements.txt
uvicorn attention_monitor_service:app --host 0.0.0.0 --port 8001
```

### 2. Start the Frontend
```bash
cd neurotrack-frontend
npm install
npm run dev
```

### 3. Run ASD Prediction Tool
```bash
cd "ASD_Predictive_Model_Project - Copy (2)"
pip install -r requirements.txt
streamlit run audio_predict_app.py
```
