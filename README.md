![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-DeepLearning-red)
![Spring Boot](https://img.shields.io/badge/Spring_Boot-Java-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![NASA](https://img.shields.io/badge/NASA-C--MAPSS-lightgrey)
![Machine Learning](https://img.shields.io/badge/Machine-Learning-orange)
![Conda](https://img.shields.io/badge/Conda-Environment-success)

# ✈️ Aerospace Remaining Useful Life Prediction System

Predictive maintenance platform that estimates aircraft engine Remaining Useful Life (RUL) using multiple machine learning and deep learning models trained on NASA's C-MAPSS turbofan engine degradation dataset.

---

# ⭐ Project Highlights

- ✈️ Trained predictive maintenance models using NASA's C-MAPSS turbofan engine dataset
- 🤖 Supports five prediction models (LSTM, GRU, SimpleRNN, Random Forest, Linear Regression)
- ⚙️ Developed a Spring Boot REST API for maintenance predictions
- 📊 Built an interactive Streamlit dashboard for model comparison
- 🔧 Generates priority-based maintenance recommendations
- 📈 Predicts Remaining Useful Life (RUL) for aircraft engines
- 🍎 Optimized model training using Apple Silicon (MPS)
- 📦 Supports both Conda and pip environments

---

# 🚀 Project Overview

This project predicts the Remaining Useful Life (RUL) of aircraft turbofan engines by analyzing operational settings and sensor telemetry collected throughout an engine's lifecycle.

The application simulates a real-world predictive maintenance workflow by:

- Forecasting engine degradation
- Estimating remaining operational cycles
- Comparing multiple machine learning models
- Generating maintenance recommendations
- Assigning maintenance priorities
- Delivering predictions through a Spring Boot REST API and Streamlit dashboard

The objective is to demonstrate how machine learning can support predictive maintenance planning, reduce unexpected failures, and improve fleet reliability.

---

# 🤖 Supported Prediction Models

| Model | Category |
|--------|----------|
| LSTM | Deep Learning |
| GRU | Deep Learning |
| SimpleRNN | Deep Learning |
| Random Forest | Ensemble Learning |
| Linear Regression | Statistical Learning |

The dashboard allows users to switch between prediction models and compare their outputs.

---

# 📊 Dataset

**NASA C-MAPSS Turbofan Engine Degradation Dataset**

Dataset includes:

- Operational settings
- Engine sensor measurements
- Engine cycle history
- Simulated degradation patterns

This dataset is widely used for predictive maintenance and Remaining Useful Life (RUL) forecasting research.

---

# 🏗️ System Architecture

```mermaid
flowchart TD
    A["NASA C-MAPSS Dataset"] --> B["Data Preprocessing"]
    B --> C["Train ML/DL Models"]
    C --> D["Saved Model"]

    D --> E["Spring Boot REST API"]
    E --> F["Streamlit Dashboard"]
    F --> G["Remaining Useful Life Prediction"]

    G --> H["Maintenance Recommendation"]
    H --> I["Priority Assignment"]
```

---

# ⚙️ Technology Stack

### Machine Learning

- Python
- PyTorch
- Scikit-Learn
- NumPy
- Pandas

### Backend

- Java
- Spring Boot
- Maven

### Dashboard

- Streamlit

### Development

- Git
- GitHub
- VS Code

---

# 🔧 Key Features

- Multi-model prediction system
- Predictive maintenance recommendations
- Priority-based work order generation
- Interactive dashboard
- REST API integration
- JSON maintenance alert generation
- Real-time prediction workflow
- Model comparison dashboard

---

# 📈 Model Outputs

The system generates:

- Remaining Useful Life (RUL)
- Maintenance Priority
- Recommended Maintenance Action
- Maintenance Category
- Timestamped Prediction Results

The dashboard allows side-by-side comparison of multiple machine learning and deep learning models.

---

# 📄 Example Output

```json
{
  "asset_id": "ENGINE_1",
  "predicted_rul": 129.75,
  "maintenance_type": "Predictive",
  "priority": "LOW",
  "recommended_action": "Continue monitoring"
}
```

---

# 📸 Dashboard Screenshots

## 🚀 Interactive Dashboard

Interactive Streamlit dashboard allowing users to select prediction models, generate Remaining Useful Life (RUL) forecasts, review fleet metrics, and visualize maintenance priorities.

<img width="1470" height="956" alt="RandomForest" src="https://github.com/user-attachments/assets/a68bda91-d9ed-4e51-a611-22f640bdf9cb" />
<img width="1470" height="956" alt="LinearRegression" src="https://github.com/user-attachments/assets/3979db42-2790-40f2-b825-66227f200456" />
<img width="1470" height="956" alt="SimpleRnn" src="https://github.com/user-attachments/assets/24ba0372-a840-41d8-98d0-1fe5bc3b21c8" />
<img width="1470" height="956" alt="GRU" src="https://github.com/user-attachments/assets/10073ddb-78f5-4625-9636-b52c1c15923f" />
<img width="1470" height="956" alt="LSTM" src="https://github.com/user-attachments/assets/2db884bf-f64a-4af4-a197-e6ca9ae633cf" />



---

## 📈 Fleet Predictions

Displays predicted Remaining Useful Life (RUL), maintenance priorities, recommended maintenance actions, and timestamped prediction results.

<img width="1470" height="956" alt="LSTM" src="https://github.com/user-attachments/assets/dc55b4a5-6353-4031-baee-05b20c2d24f0" />


---

## 🚨 Maintenance Priority Filtering

Filter prediction results by maintenance priority to quickly identify aircraft engines requiring immediate maintenance attention.


<img width="1470" height="956" alt="Screenshot 2026-12-03 at 8 31 22 PM" src="https://github.com/user-attachments/assets/98809357-e46c-4127-8ad0-efdf23cca1e5" />

---

# 🚀 Environment Setup

## Prerequisites

- Python 3.11
- Conda (Miniconda or Anaconda)

---

## Clone Repository

```bash
git clone https://github.com/loveLaceLogic/aerospace-rul-prediction.git
cd aerospace-rul-prediction
```

---

## Create Conda Environment

```bash
conda env create -f environment.yml
```

---

## Activate Environment

```bash
conda activate aerospace-rul
```

---

## Train Models

```bash
python -m scripts.train
```

---

## Launch Dashboard

```bash
streamlit run dashboard/app.py
```

---

# 🚀 Future Improvements

- Deploy dashboard to the cloud
- Add XGBoost and LightGBM prediction models
- Integrate live maintenance scheduling
- Containerize using Docker
- Add CI/CD with GitHub Actions
- Support additional NASA C-MAPSS datasets
