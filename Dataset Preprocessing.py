import pandas as pd
import numpy as np
import glob
import os

base_path = "NASA Battery Dataset"
metadata_path = os.path.join(base_path, "metadata.csv")
data_path = os.path.join(base_path, "data")

metadata = pd.read_csv(metadata_path)

metadata["Capacity"] = pd.to_numeric(metadata["Capacity"], errors="coerce")

metadata = metadata[metadata["type"] == "discharge"]

initial_capacity = metadata["Capacity"].iloc[0]

files = sorted(glob.glob(os.path.join(data_path, "*.csv")))

dataset = []
cycle_counter = 0

for file in files:

    df = pd.read_csv(file)

    if "Voltage_measured" not in df.columns:
        continue

    if "Time" not in df.columns or "Current_measured" not in df.columns:
        continue

    df["dt"] = df["Time"].diff().fillna(0)

    C_nom = 2.0

    df["SOC"] = 100 - (df["Current_measured"].cumsum() * df["dt"] / 3600) / C_nom * 100

    features = {}

    features["cycle"] = cycle_counter
    cycle_counter += 1

    features["voltage_mean"] = df["Voltage_measured"].mean()
    features["voltage_max"] = df["Voltage_measured"].max()
    features["voltage_min"] = df["Voltage_measured"].min()
    features["voltage_std"] = df["Voltage_measured"].std()

    features["voltage_drop"] = features["voltage_max"] - features["voltage_min"]

    features["current_mean"] = df["Current_measured"].mean()
    features["current_std"] = df["Current_measured"].std()

    features["temperature_mean"] = df["Temperature_measured"].mean()
    features["temperature_max"] = df["Temperature_measured"].max()

    if "Voltage_load" in df.columns:
        features["voltage_load_mean"] = df["Voltage_load"].mean()
    else:
        features["voltage_load_mean"] = np.nan

    if "Current_load" in df.columns:
        features["current_load_mean"] = df["Current_load"].mean()
    else:
        features["current_load_mean"] = np.nan

    temp_change = df["Temperature_measured"].max() - df["Temperature_measured"].min()
    time_span = df["Time"].max() - df["Time"].min()

    if time_span != 0:
        features["temp_gradient"] = temp_change / time_span
    else:
        features["temp_gradient"] = 0

        features["SOC_mean"] = df["SOC"].mean()

    if cycle_counter - 1 < len(metadata):
        capacity = metadata.iloc[cycle_counter - 1]["Capacity"]
        features["SOH"] = (capacity / initial_capacity) * 100
    else:
        features["SOH"] = np.nan

    dataset.append(features)

dataset = pd.DataFrame(dataset)

dataset.to_csv("battery_ml_dataset.csv", index=False)

print(dataset.head())
print("\nTotal usable cycles:", len(dataset))