from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np
import joblib
import logging
import sqlite3
from datetime import datetime



logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)



def init_db():

    conn = sqlite3.connect("predictions.db")

    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        cycle_number INTEGER,
        mean_voltage REAL,
        voltage_std REAL,
        mean_current REAL,
        mean_temperature REAL,
        prediction TEXT,
        confidence REAL
    )
    """)

    conn.commit()
    conn.close()

    logger.info("Database initialized")


init_db()



try:

    model = joblib.load("model.pkl")
    label_encoder = joblib.load("label_encoder.pkl")

    logger.info("Model loaded successfully")

except Exception as e:

    logger.error(f"Error loading model: {e}")
    raise e



app = FastAPI(
    title="Battery Health Classification API",
    version="1.0.0",
    description="Battery Health Prediction using Random Forest"
)



class BatteryInput(BaseModel):

    cycle_number: int = Field(
        ...,
        gt=0,
        description="Battery cycle number"
    )

    mean_voltage: float = Field(
        ...,
        gt=0,
        description="Mean voltage"
    )

    voltage_std: float = Field(
        ...,
        gt=0,
        description="Voltage standard deviation"
    )

    mean_current: float = Field(
        ...,
        description="Mean current"
    )

    mean_temperature: float = Field(
        ...,
        description="Mean temperature"
    )



@app.get("/health")
def health_check():

    return {
        "status": "ok",
        "message": "Battery Health API is running"
    }



@app.post("/predict")
def predict(data: BatteryInput):

    try:

       

        mean_current_abs = abs(
            data.mean_current
        )

        power = (
            data.mean_voltage *
            mean_current_abs
        )

        thermal_stress = (
            data.mean_temperature *
            mean_current_abs
        )

        voltage_stability = (
            data.mean_voltage /
            (data.voltage_std + 1e-6)
        )

        

        features = np.array([[
            data.cycle_number,
            data.mean_voltage,
            data.voltage_std,
            mean_current_abs,
            data.mean_temperature,
            power,
            thermal_stress,
            voltage_stability
        ]])

        

        prediction = model.predict(
            features
        )[0]

        prediction_label = (
            label_encoder.inverse_transform(
                [prediction]
            )[0]
        )

        

        probabilities = model.predict_proba(
            features
        )[0]

        confidence = float(
            np.max(probabilities)
        )

        

        conn = sqlite3.connect(
            "predictions.db"
        )

        cursor = conn.cursor()

        cursor.execute("""
        INSERT INTO predictions (
            timestamp,
            cycle_number,
            mean_voltage,
            voltage_std,
            mean_current,
            mean_temperature,
            prediction,
            confidence
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            datetime.now().isoformat(),
            data.cycle_number,
            data.mean_voltage,
            data.voltage_std,
            data.mean_current,
            data.mean_temperature,
            prediction_label,
            confidence
        ))

        conn.commit()
        conn.close()

        logger.info(
            f"Prediction: {prediction_label} "
            f"({confidence:.4f})"
        )

        

        return {

            "prediction":
                prediction_label,

            "confidence":
                round(confidence, 4),

            "engineered_features": {

                "power":
                    round(power, 4),

                "thermal_stress":
                    round(
                        thermal_stress,
                        4
                    ),

                "voltage_stability":
                    round(
                        voltage_stability,
                        4
                    )
            }
        }

    except Exception as e:

        logger.error(
            f"Prediction Error: {e}"
        )

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )



@app.get("/history")
def get_history():

    try:

        conn = sqlite3.connect(
            "predictions.db"
        )

        conn.row_factory = sqlite3.Row

        cursor = conn.cursor()

        cursor.execute("""
        SELECT *
        FROM predictions
        ORDER BY id DESC
        LIMIT 20
        """)

        rows = cursor.fetchall()

        conn.close()

        return [
            dict(row)
            for row in rows
        ]

    except Exception as e:

        logger.error(
            f"History Error: {e}"
        )

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )