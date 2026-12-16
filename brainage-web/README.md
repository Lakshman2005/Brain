# 🧠 BrainAge-AI

### Brain Age Estimation Using 3D ResNet-18 + Squeeze-and-Excitation Attention
**Mohan Babu University · Department of AIML**

BrainAge-AI is a high-fidelity, full-stack medical AI platform designed to automate brain age estimation from T1-weighted MRI scans. By leveraging state-of-the-art Deep Learning (3D ResNet-18) and SE-Attention mechanisms, the platform identifies discrepancy between chronological and biological brain age, providing clinically relevant insights into neurological health.

---

## 🚀 Key Features

- **Automated Prediction Pipeline**: Simulate full MRI preprocessing including reorientation, skull-stripping (HD-BET), and Z-score normalization.
- **Explainable AI (XAI)**: SE-Attention logic identifies salient brain regions (Hippocampus, Prefrontal cortex, etc.) influencing the prediction.
- **Interactive Dashboard**: Real-time analytics tracking Mean Brain Age Gap (BAG), prediction distribution, and model benchmark comparisons.
- **Live Prediction History**: Persisted prediction records retrieved via Flask REST API.
- **Neuroscience Aesthetics**: Dark-mode-first glassmorphism design with interactive SVG gauges and Chart.js visualizations.
- **Comprehensive Research**: Built-in literature survey of 20+ papers and architectural breakdown.

---

## 🛠️ Tech Stack

- **Frontend**: Vanilla HTML5, CSS3 (Modern Flex/Grid), JavaScript (ES6+), Chart.js 4.4.0.
- **Backend**: Flask 3.0.3, Flask-CORS (RESTful Architecture).
- **Processing**: NumPy, SciPy (Realistic Inference Simulation).
- **Database**: JSON-based persistent storage.

---

## 🏗️ Project Structure

```text
brainage-web/
├── index.html          # Main SPA (Single Page Application)
├── style.css           # Premium Design System (Healthcare/Neuro theme)
├── app.js              # Frontend Logic & API Integration
├── README.md           # Documentation
└── backend/
    ├── app.py          # Flask REST API Entry Point
    ├── model.py        # 3D ResNet-18 Simulation Engine
    ├── database.py     # JSON Database Handler
    ├── requirements.txt # Python Dependencies
    └── data/           # Persistent JSON storage
```

---

## 🚦 How to Run the Project

### 1. Prerequisites
Ensure you have **Python 3.8+** installed on your system.

### 2. Setup the Backend
Open a terminal in the `backend` directory and install dependencies:

```powershell
cd backend
pip install -r requirements.txt
```

Run the Flask server:
```powershell
python app.py
```
*The API will be available at `http://localhost:5000/api`*

### 3. Setup the Frontend
Open a **new terminal** in the root `brainage-web` directory. Since it's a static site, you can use any HTTP server. Using Python:

```powershell
python -m http.server 8765
```

### 4. Access the Application
Open your browser and navigate to:
**[http://localhost:8765](http://localhost:8765)**

---

## 👥 Project Team

**Dept. of AIML, Mohan Babu University, Tirupati, India**
- **Dr. J. Avanija** (Mentor)
- **Gajula SreeTeja**
- **Molakala Yukthika**
- **Kurapati Bhavya Sree**
- **KS Manas Kumar**

---

## 📄 Disclaimer
This platform is a **research prototype** and is intended for academic evaluation only. It is not a certified medical device and should not be used for clinical diagnosis without professional medical oversight.
