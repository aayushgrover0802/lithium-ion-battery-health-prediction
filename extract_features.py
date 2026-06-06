import pandas as pd
import numpy as np
import os


METADATA_FILE = "/home/aayush/Lithium_Ion/cleaned_dataset/metadata.csv"
DATA_FOLDER = "/home/aayush/Lithium_Ion/cleaned_dataset/data"
OUTPUT_FILE = "battery_features.csv"


metadata = pd.read_csv(METADATA_FILE)


metadata["Capacity"] = pd.to_numeric(
    metadata["Capacity"],
    errors="coerce"
)

# Discharge Cycles
metadata = metadata[
    metadata["type"].str.lower() == "discharge"
].copy()

print(f"Total discharge cycles: {len(metadata)}")

# =====================================================
# CREATE CYCLE NUMBER
# =====================================================

metadata["cycle_number"] = (
    metadata.groupby("battery_id")
    .cumcount() + 1
)


initial_capacity = {}

for battery in metadata["battery_id"].unique():

    battery_caps = (
        metadata[
            metadata["battery_id"] == battery
        ]["Capacity"]
        .dropna()
    )

    if len(battery_caps) == 0:
        continue

    initial_capacity[battery] = float(
        battery_caps.iloc[0]
    )

print(f"Found {len(initial_capacity)} batteries")

# =====================================================
# FEATURE EXTRACTION
# =====================================================

feature_rows = []

processed = 0
failed = 0

for _, row in metadata.iterrows():

    try:

        battery_id = row["battery_id"]
        filename = row["filename"]

        # Skip if no initial capacity
        if battery_id not in initial_capacity:
            continue

        file_path = os.path.join(
            DATA_FOLDER,
            filename
        )

        if not os.path.exists(file_path):
            print(f"Missing file: {filename}")
            failed += 1
            continue

        df = pd.read_csv(file_path)

       

        numeric_cols = [
            "Voltage_measured",
            "Current_measured",
            "Temperature_measured"
        ]

        for col in numeric_cols:

            if col not in df.columns:
                raise Exception(
                    f"Column {col} missing"
                )

            df[col] = pd.to_numeric(
                df[col],
                errors="coerce"
            )

        # Remove NaNs
        df = df.dropna(
            subset=numeric_cols
        )

        if len(df) == 0:
            raise Exception(
                "Empty dataframe after cleaning"
            )

        # -----------------------------------
        # Raw Features
        # -----------------------------------

        mean_voltage = (
            df["Voltage_measured"]
            .mean()
        )

        voltage_std = (
            df["Voltage_measured"]
            .std()
        )

        mean_current = abs(
            df["Current_measured"]
            .mean()
        )

        mean_temperature = (
            df["Temperature_measured"]
            .mean()
        )

        # -----------------------------------
        # Engineered Features
        # -----------------------------------

        power = (
            mean_voltage *
            mean_current
        )

        thermal_stress = (
            mean_temperature *
            mean_current
        )

        voltage_stability = (
            mean_voltage /
            (voltage_std + 1e-6)
        )

        

        capacity = float(
            row["Capacity"]
        )

        cap0 = float(
            initial_capacity[battery_id]
        )

        soh = (
            capacity /
            cap0
        ) * 100

        # -----------------------------------
        # Classification Label
        # -----------------------------------

        if soh >= 90:
            battery_condition = "Healthy"

        elif soh >= 75:
            battery_condition = "Degrading"

        else:
            battery_condition = "Replace Soon"

        

        feature_rows.append({

            "battery_id":
                battery_id,

            "cycle_number":
                row["cycle_number"],

            "mean_voltage":
                mean_voltage,

            "voltage_std":
                voltage_std,

            "mean_current":
                mean_current,

            "mean_temperature":
                mean_temperature,

            "power":
                power,

            "thermal_stress":
                thermal_stress,

            "voltage_stability":
                voltage_stability,

            "soh":
                soh,

            "battery_condition":
                battery_condition
        })

        processed += 1

    except Exception as e:

        failed += 1

        print(
            f"Error processing "
            f"{row['filename']}: {e}"
        )

# =====================================================
# SAVE DATASET
# =====================================================

features_df = pd.DataFrame(
    feature_rows
)

features_df.to_csv(
    OUTPUT_FILE,
    index=False
)

# =====================================================
# SUMMARY
# =====================================================

print("\n===================================")
print("FEATURE EXTRACTION COMPLETE")
print("===================================")

print(f"Processed : {processed}")
print(f"Failed    : {failed}")

print("\nDataset Shape:")
print(features_df.shape)

print("\nColumns:")
print(features_df.columns.tolist())

print("\nClass Distribution:")

if len(features_df) > 0:
    print(
        features_df[
            "battery_condition"
        ].value_counts()
    )

print(
    f"\nSaved to: {OUTPUT_FILE}"
)

import pandas as pd
df = pd.read_csv("battery_features.csv")
