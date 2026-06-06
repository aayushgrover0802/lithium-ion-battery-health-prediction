import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)



df = pd.read_csv("battery_features.csv")

print("Dataset Shape:", df.shape)



df = df.drop(columns=["battery_id", "soh"])



FEATURES = [
    "cycle_number",
    "mean_voltage",
    "voltage_std",
    "mean_current",
    "mean_temperature",
    "power",
    "thermal_stress",
    "voltage_stability"
]

TARGET = "battery_condition"

X = df[FEATURES]

y = df[TARGET]



label_encoder = LabelEncoder()

y_encoded = label_encoder.fit_transform(y)

print("\nClass Mapping:")

for i, cls in enumerate(label_encoder.classes_):
    print(f"{i} -> {cls}")



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.2,
    random_state=42,
    stratify=y_encoded
)

print("\nTrain Shape:", X_train.shape)
print("Test Shape :", X_test.shape)


# MODEL
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    random_state=42,
    class_weight="balanced"
)
print("\nTraining Model...")
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\n===================================")
print("MODEL RESULTS")
print("===================================")

print(f"\nAccuracy: {accuracy:.4f}")

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=label_encoder.classes_
    )
)

print("\nConfusion Matrix:\n")

print(
    confusion_matrix(
        y_test,
        y_pred
    )
)



importance_df = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:\n")

print(importance_df)



joblib.dump(
    model,
    "model.pkl"
)

joblib.dump(
    label_encoder,
    "label_encoder.pkl"
)

print("\nSaved:")
print("model.pkl")
print("label_encoder.pkl")