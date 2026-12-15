
import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ---------------- PATHS ----------------

DATA_FILE = "Dataset/live_data/bmtc_ml_dataset.csv"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


# ---------------- LOAD DATA ----------------

df = pd.read_csv(DATA_FILE)

df["collected_at"] = pd.to_datetime(
    df["collected_at"], utc=True
)

df["delay_minutes"] = pd.to_numeric(
    df["delay_minutes"], errors="coerce"
)

df = df.dropna(
    subset=["collected_at", "delay_minutes"]
)

df = df.sort_values("collected_at").reset_index(drop=True)


# ---------------- FEATURES ----------------

features = [
    "route_id",
    "stop_id",
    "stop_sequence",
    "arrival_hour",
    "day_of_week",
    "month"
]

target = "delay_minutes"

X = df[features].copy()
y = df[target].copy()

categorical_features = ["route_id", "stop_id"]

numeric_features = [
    "stop_sequence",
    "arrival_hour",
    "day_of_week",
    "month"
]


# ---------------- CHRONOLOGICAL SPLIT ----------------

snapshots = sorted(df["collected_at"].unique())

if len(snapshots) < 3:
    raise ValueError(
        "At least 3 collection snapshots are required."
    )

test_snapshot = snapshots[-1]

train_mask = df["collected_at"] < test_snapshot
test_mask = df["collected_at"] == test_snapshot
train_pairs = set(
    zip(
        df.loc[train_mask, "trip_id"],
        df.loc[train_mask, "stop_id"]
    )
)

test_pairs = list(
    zip(
        df.loc[test_mask, "trip_id"],
        df.loc[test_mask, "stop_id"]
    )
)

unseen_mask = [
    pair not in train_pairs
    for pair in test_pairs
]

test_mask = test_mask.copy()
test_mask.loc[test_mask] = unseen_mask

X_train = X.loc[train_mask]
X_test = X.loc[test_mask]

y_train = y.loc[train_mask]
y_test = y.loc[test_mask]

if len(X_train) == 0 or len(X_test) == 0:
    raise ValueError("Training or testing data is empty.")

print("\n========== DATA SPLIT ==========")
print("Total records:", len(df))
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Unseen test trip-stop pairs:", len(X_test))
print("Training snapshots:", len(snapshots) - 1)
print("Testing snapshot:", test_snapshot)


# ---------------- PREPROCESSING ----------------

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            SimpleImputer(strategy="median"),
            numeric_features
        )
    ]
)


# ---------------- MODELS ----------------

models = {
    "Baseline": DummyRegressor(strategy="mean"),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=8,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )
}


# ---------------- TRAIN AND EVALUATE ----------------

results = []
trained_models = {}

for name, model in models.items():

    print(f"\nTraining: {name}")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(
        y_test, predictions
    )

    rmse = mean_squared_error(
        y_test, predictions
    ) ** 0.5

    r2 = r2_score(
        y_test, predictions
    )

    results.append({
        "Model": name,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 3)
    })

    trained_models[name] = pipeline

    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2:", round(r2, 3))


# ---------------- RESULTS ----------------

results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(MODEL_DIR, "model_comparison.csv"),
    index=False
)


# ---------------- SAVE MODELS ----------------

joblib.dump(
    trained_models,
    os.path.join(MODEL_DIR, "bmtc_delay_models.pkl")
)

print("\nModels saved successfully.")
print("Results saved to models/model_comparison.csv")

print("\n========== TRAINING COMPLETE ==========")
