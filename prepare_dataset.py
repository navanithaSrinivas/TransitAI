
import pandas as pd
import os

# File paths
DATA_DIR = "Dataset/live_data"

INPUT_FILE = os.path.join(
    DATA_DIR, "bmtc_trip_updates.csv"
)

OUTPUT_FILE = os.path.join(
    DATA_DIR, "bmtc_ml_dataset.csv"
)

# Load collected trip updates
df = pd.read_csv(INPUT_FILE)

# Convert columns to numeric values
df["arrival_time"] = pd.to_numeric(
    df["arrival_time"], errors="coerce"
)

df["arrival_delay"] = pd.to_numeric(
    df["arrival_delay"], errors="coerce"
)

df["stop_sequence"] = pd.to_numeric(
    df["stop_sequence"], errors="coerce"
)

# Convert Unix arrival timestamps to IST
df["arrival_datetime"] = pd.to_datetime(
    df["arrival_time"],
    unit="s",
    errors="coerce",
    utc=True
).dt.tz_convert("Asia/Kolkata")

# Extract time-based features
df["arrival_hour"] = df["arrival_datetime"].dt.hour
df["day_of_week"] = df["arrival_datetime"].dt.dayofweek
df["month"] = df["arrival_datetime"].dt.month

# Convert delay from seconds to minutes
df["delay_minutes"] = df["arrival_delay"] / 60

# Keep records with usable prediction targets
ml_df = df.dropna(
    subset=[
        "route_id",
        "stop_id",
        "stop_sequence",
        "arrival_datetime",
        "delay_minutes"
    ]
).copy()

# Save prepared dataset
ml_df.to_csv(OUTPUT_FILE, index=False)

print("\n========== TRANSITAI ML DATASET ==========")
print("Original records:", len(df))
print("Records with available delays:", len(ml_df))
print("Unique trips:", ml_df["trip_id"].nunique())
print("Unique routes:", ml_df["route_id"].nunique())
print("Unique stops:", ml_df["stop_id"].nunique())

print("\nAverage delay:",
      round(ml_df["delay_minutes"].mean(), 2), "minutes")

print("\nSaved to:", OUTPUT_FILE)
print("\n========== COMPLETE ==========")
