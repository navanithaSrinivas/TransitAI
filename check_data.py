
import pandas as pd

df = pd.read_csv("Dataset/live_data/bmtc_ml_dataset.csv")

df["collected_at"] = pd.to_datetime(
    df["collected_at"], utc=True
)

print("\n========== COLLECTION COVERAGE ==========")

print("First collection:",
      df["collected_at"].min())

print("Last collection:",
      df["collected_at"].max())

print("Unique collection times:",
      df["collected_at"].nunique())

print("Unique collection dates:",
      df["collected_at"].dt.date.nunique())

print("\nRecords per collection time:")
print(
    df.groupby("collected_at").size()
      .sort_index()
      .to_string()
)

print("\nDelay distribution:")
print(df["delay_minutes"].describe())

print("\n========== COMPLETE ==========")
print("\nTotal collection snapshots:",
      df["collected_at"].nunique())

print("\nRecords per snapshot:")
print(
    df.groupby("collected_at").size()
)

print("\nUnique collection dates:")
print(
    df["collected_at"].dt.date.nunique()
)

print("\nCollection time range:")
print(
    df["collected_at"].max()
    - df["collected_at"].min()
)