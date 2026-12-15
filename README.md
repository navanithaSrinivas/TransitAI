# 🚌 TransitAI – Bengaluru Public Transport Analytics & Live BMTC Tracking

TransitAI is an AI-powered public transport analytics application designed to explore Bengaluru's BMTC network, monitor live bus positions, analyse routes, and investigate bus delay prediction using Machine Learning.

Built using Python and Streamlit, the application combines static GTFS transit data, community-provided GTFS-Realtime feeds, interactive maps, data visualisation, and machine learning models in one platform.

## 🚀 Features

### 1. Overview Dashboard
- Explore the Bengaluru BMTC transport network.
- View important dataset statistics.
- Access key application modules through an interactive dashboard.

### 2. BMTC Dataset Analysis
- Analyse routes, stops, trips, and transit data.
- Explore transport network statistics.
- Visualise dataset insights using interactive charts.

### 3. BMTC Route Explorer
- Explore individual BMTC routes.
- View route paths and bus stops on an interactive map.
- Search for stops and inspect stop details.
- Identify nearby stops.
- Download route-related data as CSV files.

### 4. Live BMTC Bus Tracking
- View available live bus GPS positions on an interactive map.
- Inspect bus and trip information.
- Filter and analyse vehicle information.
- View provider-reported trip updates and arrival estimates.
- Monitor GPS data freshness.
- Identify potential GPS anomalies and route deviations.
- Export live tracking information as CSV files.

### 5. Machine Learning-Based Delay Prediction
- Explore delay estimation using machine learning.
- Compare Linear Regression, Decision Tree, and Random Forest models.
- Visualise model performance and prediction results.
- Examine feature importance and prediction errors.

**Important:** The current model evaluation is experimental. The available dataset contains only a small number of snapshots, and the models have not demonstrated reliable generalisation to unseen trip-stop combinations. Predictions should not be treated as verified future arrival times.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Streamlit |
| Data Processing | Pandas, NumPy |
| Data Visualisation | Plotly |
| Interactive Maps | Folium |
| Machine Learning | Scikit-learn |
| Model Storage | Joblib |
| Transit Data | GTFS, GTFS-Realtime |
| Version Control | Git, GitHub |

## 📂 Project Structure

```text
Public_Transport_Delay_Prediction/
│
├── Dataset/
│   ├── bmtc_gtfs/
│   ├── gtfs_data/
│   └── live_data/
│
├── models/
│   ├── bmtc_delay_models.pkl
│   ├── decision_tree.pkl
│   └── linear_regression.pkl
│
├── notebooks/
│   └── 01_Data_Inspection.ipynb
│
├── screenshots/
│   ├── actual_vs_predicted.png
│   ├── feature_importance.png
│   └── model_comparison.png
│
├── app.py
├── check_data.py
├── collect_live_data.py
├── prepare_dataset.py
├── train_model.py
├── validate_split.py
└── README.md
```

## ⚙️ Installation and Setup

### Prerequisites
- Python 3.10 or later
- Git
- Visual Studio Code (recommended)

### 1. Clone the repository

```bash
git clone https://github.com/navanithaSrinivas/TransitAI.git
```

### 2. Navigate to the project directory

```bash
cd TransitAI
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows:

```powershell
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install streamlit pandas numpy plotly folium streamlit-folium requests scikit-learn joblib
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

## 📸 Application Screenshots

## 📸 Application Screenshots

### 1. Overview Dashboard

![TransitAI Overview](screenshots/overview.png)

### 2. BMTC Dataset Analysis

![BMTC Dataset Analysis](screenshots/dataset_analysis.png)

### 3. BMTC Route Explorer

![BMTC Route Explorer](screenshots/route_explorer.png)

### 4. Live BMTC Tracking

![Live BMTC Tracking](screenshots/live_tracking.png)

### 5. Delay Prediction

![Delay Prediction](screenshots/delay_prediction.png)

## 📊 Machine Learning Model Analysis

### Actual vs Predicted Values

![Actual vs Predicted](screenshots/actual_vs_predicted.png)

### Model Comparison

![Model Comparison](screenshots/model_comparison.png)

### Feature Importance

![Feature Importance](screenshots/feature_importance.png)
### Model Evaluation

**Actual vs Predicted Values**

![Actual vs Predicted](screenshots/actual_vs_predicted.png)

**Model Comparison**

![Model Comparison](screenshots/model_comparison.png)

**Feature Importance**

![Feature Importance](screenshots/feature_importance.png)

## 📊 Data Sources

- Static Bengaluru GTFS data: [Bengaluru GTFS community feed](https://maps.reclaim.city/gtfs/bengaluru.zip)
- Community-provided live vehicle positions: [Vehicle Positions](https://maps.reclaim.city/bengaluru/rt/vehicle_positions.json)
- Community-provided trip updates: [Trip Updates](https://maps.reclaim.city/bengaluru/rt/trip_updates.json)

Live tracking depends on the availability and accuracy of these third-party community feeds. They are not represented as official BMTC-hosted feeds.

## ⚠️ Limitations

- Live bus tracking depends on third-party feed availability.
- GPS anomaly detection and route deviation checks are approximate.
- Delay prediction is experimental and requires more historical BMTC observations for reliable evaluation.
- Some large raw GTFS files and generated live datasets are excluded from this GitHub repository.
- The application may require additional dataset files depending on the feature being used.

## 🔮 Future Enhancements

- Collect more historical BMTC GPS observations.
- Improve delay prediction with stronger time-based validation.
- Enhance live bus tracking and route visualisation.
- Improve arrival-time estimation.
- Integrate more reliable transit data sources.

## 👩‍💻 Author

**Navanitha Srinivas**

AI & Machine Learning Engineering Student

GitHub: [navanithaSrinivas](https://github.com/navanithaSrinivas)

---

⭐ If you find this project interesting, consider giving the repository a star!

