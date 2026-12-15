
import pandas as pd

df = pd.read_csv(
    "Dataset/live_data/bmtc_ml_dataset.csv"
)

snapshots = sorted(df["collected_at"].unique())

train = df[df["collected_at"] < snapshots[-1]].copy()
test = df[df["collected_at"] == snapshots[-1]].copy()

train_pairs = set(
    zip(train["trip_id"], train["stop_id"])
)

test["pair"] = list(
    zip(test["trip_id"], test["stop_id"])
)

unseen_test = test[
    ~test["pair"].isin(train_pairs)
].copy()

print("\n========== STRICT VALIDATION ==========")

print("Original training records:", len(train))
print("Original testing records:", len(test))

print("Previously seen test pairs:",
      len(test) - len(unseen_test))

print("Completely unseen test records:",
      len(unseen_test))

print("\nUnseen trips:",
      unseen_test["trip_id"].nunique())

print("Unseen routes:",
      unseen_test["route_id"].nunique())

print("Unseen stops:",
      unseen_test["stop_id"].nunique())

print("\n========== COMPLETE ==========")
