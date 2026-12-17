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
- 🤖 Compares five prediction models (LSTM, GRU, SimpleRNN, Random Forest, Linear Regression) on NASA's held-out test set
- 🏆 Best model: GRU, test RMSE 15.22 cycles on FD001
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

This project uses the **FD001** subset: 100 training engines and 100 test engines, one operating condition, one fault mode (HPC degradation).

---

# 🧪 Methodology

- **Input:** the most recent 30 cycles of 3 operational settings + 21 sensors
- **Target:** RUL in cycles, capped at 130 (standard for C-MAPSS: early-life degradation is not observable)
- **Validation:** split **by engine** (80 train / 20 validation), so no engine appears on both sides
- **Scaling:** fitted on training engines only, then reused for validation, test and inference
- **Test:** each of the 100 test engines' last 30 cycles, compared with NASA's `RUL_FD001.txt`
- **Metrics:** RMSE (cycles) and the asymmetric NASA/PHM08 score, which penalises late predictions more than early ones. True RUL is capped at 130 for scoring, which affects 8 of the 100 test engines (GRU RMSE without the cap: 15.92)

---

# 📊 Results

FD001 test set, 100 engines. Lower is better.

| Model | Validation RMSE | Test RMSE | NASA Score | Late by >20 cycles |
|-------|-----------------|-----------|------------|--------------------|
| GRU | 14.25 | **15.22** | 517.9 | **7 / 100** |
| LinearRegression | 19.08 | 16.02 | **466.2** | 14 / 100 |
| SimpleRNN | 15.27 | 16.19 | 522.0 | 12 / 100 |
| RandomForest | 18.42 | 17.18 | 753.7 | 18 / 100 |
| LSTM | 16.61 | 17.21 | 523.3 | 20 / 100 |

**Takeaways**

- **GRU** has the lowest test RMSE (15.22 cycles) and the fewest dangerously late predictions (7 of 100 engines).
- **Linear Regression** is within 1 cycle of the best RMSE and has the best NASA score, so the deep models add only a modest gain on FD001.
- **RMSE alone hides risk:** the LSTM and GRU differ by 2 cycles in RMSE, but the LSTM overestimates remaining life by more than 20 cycles on nearly three times as many engines. For maintenance, a late prediction is the costly kind of error.

**Maintenance priority rules** (defined once in `src/maintenance.py`):

| Predicted RUL | Priority | Action |
|---------------|----------|--------|
| < 30 cycles | HIGH | Immediate maintenance required |
| 30–74 cycles | MEDIUM | Schedule maintenance soon |
| ≥ 75 cycles | LOW | Continue monitoring |

**Known limitations:** predictions are point estimates with no uncertainty interval; the model is trained on a single operating condition (FD001) and should not be trusted on FD002–FD004 without retraining; alert thresholds are illustrative, not derived from maintenance cost data.

---
# 🔍 Audit Fixture

The `audit_fixture/` folder is a small, reproducible test of whether an AI agent can catch evaluation mistakes in an RUL project. It uses real errors from this project's own history:

- **Leaking split:** all 100 engines appeared in both train and validation
- **Mislabeled alerts:** 17,731 asset IDs for 100 real engines
- **Clean control:** the corrected version, to check for false alarms

Check every piece of evidence with `python -m scripts.check_fixture`.

Proposed as a scenario for IBM's open-source AssetOpsBench: [issue #753](https://github.com/ibm-opensource/AssetOpsBench/issues/753)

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
- Batch prediction workflow (one alert per engine)
- Model comparison dashboard

---

# 📈 Model Outputs

The system generates:

- Remaining Useful Life (RUL)
- Maintenance Priority
- Recommended Maintenance Action
- Maintenance Category
- Timestamped Prediction Results

The dashboard lets users switch between machine learning and deep learning models to view each one's predictions.

---

# 📄 Example Output

```json
{
  "asset_id": "ENGINE_1",
  "cycles_observed": 31,
  "predicted_rul": 119.06,
  "maintenance_type": "Predictive",
  "priority": "LOW",
  "recommended_action": "Continue monitoring",
  "model": "LSTM"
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
python -m scripts.train                # all five models
python -m scripts.train --model LSTM   # or just one
```

---

## Evaluate on the Test Set

```bash
python -m scripts.evaluate
```

---

## Generate Maintenance Alerts

```bash
python -m src.infer_and_generate_workorders --model LSTM
```

---

## Start the API

In a new terminal with the environment activated:

```bash
cd backend/rul-api
./mvnw spring-boot:run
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
- Add prediction uncertainty (e.g. MC dropout or quantile regression)
- Add CI/CD with GitHub Actions
- Support additional NASA C-MAPSS datasets
