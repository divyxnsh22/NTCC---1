# =============================================================
# Week 2: Dataset Acquisition, EDA, and Preprocessing
# Real-Time Satellite Signal Quality Monitoring Using IoT Sensors
# and Anomaly Detection
# =============================================================
# This script is meant to be run cell by cell in Google Colab.
# Each section below can be copied into its own Colab cell.
# =============================================================


# -------------------------------------------------------------
# CELL 1: Install and import libraries
# -------------------------------------------------------------
!pip install kaggle --quiet

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import ast

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 5)


# -------------------------------------------------------------
# CELL 2: Download the NASA SMAP/MSL dataset from Kaggle
# -------------------------------------------------------------
# You need a Kaggle API key for this step.
# Go to kaggle.com -> Account -> Create New API Token
# This downloads a file called kaggle.json
# Upload that file when prompted below.

from google.colab import files
print("Upload your kaggle.json file now")
files.upload()

!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

!kaggle datasets download -d patrickfleith/nasa-anomaly-detection-dataset-smap-msl
!unzip -q nasa-anomaly-detection-dataset-smap-msl.zip -d smap_msl_data


# -------------------------------------------------------------
# CELL 3: Explore the folder structure
# -------------------------------------------------------------
for root, dirs, fnames in os.walk("smap_msl_data"):
    print(root)
    for f in fnames[:5]:
        print("   ", f)


# -------------------------------------------------------------
# CELL 4: Load the labeled anomalies file
# -------------------------------------------------------------
# This CSV tells you which channels have anomalies and where

labels_path = "smap_msl_data/labeled_anomalies.csv"
labels_df = pd.read_csv(labels_path)

print("Shape:", labels_df.shape)
print("\nColumns:", labels_df.columns.tolist())
labels_df.head(10)


# -------------------------------------------------------------
# CELL 5: Basic exploration of the labels file
# -------------------------------------------------------------
print("Spacecraft types:\n", labels_df["spacecraft"].value_counts())
print("\nMissing values:\n", labels_df.isnull().sum())
print("\nAnomaly class distribution:\n", labels_df["class"].value_counts())


# -------------------------------------------------------------
# CELL 6: Pick one channel to explore in depth
# -------------------------------------------------------------
# Each row in labels_df corresponds to one telemetry channel
# chan_id column tells you which .npy file to load

sample_row = labels_df.iloc[0]
chan_id = sample_row["chan_id"]
spacecraft = sample_row["spacecraft"]
anomaly_sequences = ast.literal_eval(sample_row["anomaly_sequences"])

print("Channel:", chan_id)
print("Spacecraft:", spacecraft)
print("Anomaly sequences (start, end):", anomaly_sequences)


# -------------------------------------------------------------
# CELL 7: Load the actual telemetry data for that channel
# -------------------------------------------------------------
# Telemetry arrays are stored as .npy files inside train/ and test/ folders

test_path = f"smap_msl_data/data/test/{chan_id}.npy"
data = np.load(test_path)

print("Data shape:", data.shape)
# First column is usually the telemetry signal, remaining columns are
# one-hot encoded command features

telemetry_signal = data[:, 0]
print("Telemetry signal length:", len(telemetry_signal))


# -------------------------------------------------------------
# CELL 8: Plot the telemetry signal with anomalies highlighted
# -------------------------------------------------------------
plt.figure(figsize=(14, 5))
plt.plot(telemetry_signal, label="Telemetry signal", color="black", linewidth=0.8)

for start, end in anomaly_sequences:
    plt.axvspan(start, end, color="red", alpha=0.3, label="Anomaly region")

plt.title(f"Telemetry Signal for Channel {chan_id} ({spacecraft})")
plt.xlabel("Time step")
plt.ylabel("Signal value")
plt.legend()
plt.show()


# -------------------------------------------------------------
# CELL 9: Check for missing values in the raw signal
# -------------------------------------------------------------
print("Missing values in telemetry signal:", np.isnan(telemetry_signal).sum())
print("Min value:", np.nanmin(telemetry_signal))
print("Max value:", np.nanmax(telemetry_signal))
print("Mean value:", np.nanmean(telemetry_signal))


# -------------------------------------------------------------
# CELL 10: Distribution plot of the telemetry signal
# -------------------------------------------------------------
plt.figure(figsize=(8, 4))
sns.histplot(telemetry_signal, bins=50, kde=True, color="steelblue")
plt.title(f"Distribution of Telemetry Values - Channel {chan_id}")
plt.xlabel("Signal value")
plt.show()


# -------------------------------------------------------------
# CELL 11: Build a clean DataFrame for this channel
# -------------------------------------------------------------
df = pd.DataFrame({
    "timestep": np.arange(len(telemetry_signal)),
    "signal": telemetry_signal
})

# Mark which rows are inside an anomaly window, using the ground truth
df["is_anomaly"] = 0
for start, end in anomaly_sequences:
    df.loc[(df["timestep"] >= start) & (df["timestep"] <= end), "is_anomaly"] = 1

print(df["is_anomaly"].value_counts())
df.head()


# -------------------------------------------------------------
# CELL 12: Handle missing values (forward fill)
# -------------------------------------------------------------
df["signal"] = df["signal"].fillna(method="ffill")
df["signal"] = df["signal"].fillna(method="bfill")  # in case first values are NaN

print("Remaining missing values:", df["signal"].isnull().sum())


# -------------------------------------------------------------
# CELL 13: Normalize the signal using StandardScaler
# -------------------------------------------------------------
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
df["signal_scaled"] = scaler.fit_transform(df[["signal"]])

df[["signal", "signal_scaled"]].describe()


# -------------------------------------------------------------
# CELL 14: Simulate an IoT sensor stream using a sliding window
# -------------------------------------------------------------
# This mimics how a real IoT sensor would send data in small batches
# instead of all at once

def create_sliding_windows(series, window_size=64, stride=1):
    windows = []
    for i in range(0, len(series) - window_size, stride):
        windows.append(series[i:i + window_size])
    return np.array(windows)

window_size = 64
stride = 1

windows = create_sliding_windows(df["signal_scaled"].values, window_size, stride)
print("Number of windows generated:", windows.shape[0])
print("Each window shape:", windows.shape[1])


# -------------------------------------------------------------
# CELL 15: Visualize a few simulated "IoT stream" windows
# -------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
for i, idx in enumerate([0, 500, 1000]):
    if idx < len(windows):
        axes[i].plot(windows[idx], color="darkorange")
        axes[i].set_title(f"Simulated IoT Stream Window #{idx}")
plt.tight_layout()
plt.show()


# -------------------------------------------------------------
# CELL 16: Save the cleaned dataset for Week 3
# -------------------------------------------------------------
df.to_csv("cleaned_telemetry_channel.csv", index=False)
np.save("iot_stream_windows.npy", windows)

print("Saved cleaned_telemetry_channel.csv and iot_stream_windows.npy")
print("These will be used directly in Week 3 for anomaly detection modeling.")


# -------------------------------------------------------------
# CELL 17: (Optional) Repeat the process for multiple channels
# -------------------------------------------------------------
# If your mentor wants more than one channel analyzed, loop through
# a few rows of labels_df and repeat cells 6 to 16 for each chan_id.
# This is optional for Week 2 but strengthens your EDA section.

channels_to_check = labels_df["chan_id"].head(5).tolist()
print("Other channels you can explore:", channels_to_check)
