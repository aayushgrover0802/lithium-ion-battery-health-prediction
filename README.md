# Battery Health Classification System

## Overview

This project predicts the health condition of Lithium-Ion batteries using Machine Learning.

The system uses battery discharge cycle data from the NASA Battery Dataset and classifies batteries into:

* Healthy
* Degrading
* Replace Soon

The project includes:

* Feature Extraction Pipeline
* Random Forest Machine Learning Model
* FastAPI Backend
* SQLite Prediction Logging
* Streamlit Frontend

---
 
## Dataset

Dataset Source:

NASA Lithium-Ion Battery Aging Dataset

Only discharge cycles were used because battery capacity information is available in discharge records.

Total samples after feature extraction:

2794

---

## Feature Engineering

The following features were extracted from each discharge cycle:

### Raw Features

* Cycle Number
* Mean Voltage
* Voltage Standard Deviation
* Mean Current
* Mean Temperature

### Engineered Features

#### Power

Power = Mean Voltage × Mean Current

#### Thermal Stress

Thermal Stress = Mean Temperature × Mean Current

#### Voltage Stability

Voltage Stability = Mean Voltage / Voltage Standard Deviation

---

## Battery Health Labels

State of Health (SOH) was calculated as:

SOH = Capacity / Initial Capacity × 100

Battery condition labels:

| SOH Range | Label        |
| --------- | ------------ |
| ≥ 90%     | Healthy      |
| 75% – 90% | Degrading    |
| < 75%     | Replace Soon |

---

## Machine Learning Model

Algorithm:

Random Forest Classifier

Training/Test Split:

80% / 20%

Performance:

Accuracy: 96.78%

Classification Results:

* Healthy F1 Score: 0.99
* Degrading F1 Score: 0.91
* Replace Soon F1 Score: 0.96

---

## API Endpoints

### Health Check

GET /health

Returns API status.

### Prediction

POST /predict

Input:

{
"cycle_number": 50,
"mean_voltage": 3.47,
"voltage_std": 0.28,
"mean_current": 0.95,
"mean_temperature": 8.2
}

Output:

{
"prediction": "Healthy",
"confidence": 0.96
}

### History

GET /history

Returns recent prediction records stored in SQLite.

---

## Database

SQLite database:

predictions.db

Stores:

* Timestamp
* Input Features
* Prediction
* Confidence

---

## Frontend

A Streamlit frontend is provided for user interaction.

Features:

* Battery Health Prediction
* Confidence Display
* Engineered Feature Display
* Prediction History

---

## Running the Project

### Install Dependencies

pip install -r requirements.txt

### Start FastAPI Server

uvicorn api:app --reload

### Start Streamlit Frontend

streamlit run app.py

---

## Project Structure

Battery_Project/

├── data/

├── extract_features.py

├── battery_features.csv

├── train.py

├── model.pkl

├── label_encoder.pkl

├── api.py

├── app.py

├── predictions.db

├── requirements.txt

└── README.md

---

## Author

Aayush Grover

Mechatronics Engineering

Thapar Institute of Engineering and Technology
