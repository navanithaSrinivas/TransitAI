import os
import math
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from html import escape

import folium
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
import streamlit.components.v1 as components

try:
    from scipy.spatial import cKDTree
except ImportError:
    cKDTree = None


# ============================================================
# TRANSITAI - BENGALURU BMTC NETWORK ANALYTICS
# ============================================================

st.set_page_config(
    page_title="TransitAI | Bengaluru BMTC",
    page_icon="🚌",
    layout="wide"
)


st.markdown(
    """
    <style>
    /* Sidebar surface */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101d35 0%, #142743 55%, #102238 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.22);
    }
    [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        padding: 1.15rem 0.85rem 1.4rem 0.85rem;
    }
    [data-testid="stSidebar"] * {
        color: #edf4ff;
    }

    /* Brand panel */
    .transitai-brand {
        padding: 17px 15px 16px 15px;
        margin: 2px 0 22px 0;
        border-radius: 16px;
        background: linear-gradient(135deg, rgba(42, 91, 145, .72), rgba(24, 47, 78, .92));
        border: 1px solid rgba(173, 206, 245, .25);
        box-shadow: 0 9px 24px rgba(0, 0, 0, .18);
    }
    .transitai-brand-row {
        display: flex;
        align-items: center;
        gap: 11px;
    }
    .transitai-brand-icon {
        width: 43px;
        height: 43px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 12px;
        background: rgba(255,255,255,.13);
        font-size: 25px;
    }
    .transitai-brand-name {
        font-size: 21px;
        font-weight: 800;
        letter-spacing: .2px;
        color: #ffffff;
        line-height: 1.15;
    }
    .transitai-brand-tag {
        margin-top: 4px;
        color: #c6d9f2;
        font-size: 10px;
        letter-spacing: 1.25px;
        font-weight: 700;
        text-transform: uppercase;
    }
    .transitai-brand-desc {
        margin-top: 13px;
        color: #d7e5f7;
        font-size: 12px;
        line-height: 1.45;
    }

    /* Navigation card */
    [data-testid="stSidebar"] [data-testid="stRadio"] {
        padding: 13px 11px 12px 11px;
        border-radius: 16px;
        background: rgba(5, 16, 31, .36);
        border: 1px solid rgba(160, 190, 225, .22);
        box-shadow: inset 0 1px 0 rgba(255,255,255,.035),
                    0 8px 22px rgba(0,0,0,.12);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color: #9fc4ef !important;
        font-size: 11px !important;
        font-weight: 800 !important;
        letter-spacing: 1.5px !important;
        text-transform: uppercase;
        padding: 0 5px 9px 5px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {
        gap: 6px;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label {
        display: flex;
        align-items: center;
        min-height: 43px;
        padding: 8px 10px;
        margin: 0;
        border-radius: 10px;
        border: 1px solid transparent;
        background: rgba(255,255,255,.035);
        transition: background .18s ease, border-color .18s ease, transform .18s ease;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:hover {
        background: rgba(96, 165, 250, .14);
        border-color: rgba(147, 197, 253, .28);
        transform: translateX(2px);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(100deg, rgba(44, 119, 196, .48), rgba(39, 82, 132, .36));
        border-color: rgba(125, 190, 255, .58);
        box-shadow: inset 3px 0 0 #70b7ff, 0 4px 13px rgba(0,0,0,.12);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label p {
        font-size: 13px;
        font-weight: 600;
        color: #e8f1fc;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] input {
        accent-color: #75bdff;
    }

    .transitai-sidebar-footer {
        margin-top: 18px;
        padding: 12px 13px;
        border-radius: 12px;
        border: 1px solid rgba(160, 190, 225, .17);
        background: rgba(5, 16, 31, .24);
        color: #b8cbe1;
        font-size: 11px;
        line-height: 1.5;
    }
    .transitai-sidebar-footer strong {
        color: #e8f2ff;
        font-size: 11px;
        letter-spacing: .4px;
    }
    @media (max-width: 700px) {
        [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            padding-left: .65rem;
            padding-right: .65rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BMTC_DIR = os.path.join(BASE_DIR, "Dataset", "bmtc_gtfs")
MODEL_FILE = os.path.join(BASE_DIR, "models", "bmtc_delay_models.pkl")
LIVE_DIR = os.path.join(BASE_DIR, "Dataset", "live_data")

VEHICLE_POSITIONS_URL = (
    "https://maps.reclaim.city/bengaluru/rt/vehicle_positions.json"
)
TRIP_UPDATES_URL = (
    "https://maps.reclaim.city/bengaluru/rt/trip_updates.json"
)
STATUS_URL = "https://maps.reclaim.city/bengaluru/rt/status.json"

IST = ZoneInfo("Asia/Kolkata")
EARTH_KM = 6371.0

# ------------------------- HELPERS ---------------------------

def safe_text(value, fallback="Not available"):
    if value is None or pd.isna(value):
        return fallback
    value = str(value).strip()
    return value if value and value.lower() != "nan" else fallback


def haversine_km(lat1, lon1, lat2, lon2):
    """Vector-friendly haversine distance in kilometres."""
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )
    return EARTH_KM * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def format_minutes(value):
    if pd.isna(value):
        return "Unavailable"
    total = int(round(float(value)))
    sign = "-" if total < 0 else ""
    total = abs(total)
    return f"{sign}{total // 60} hr {total % 60} min"


def dataframe_csv(df):
    return df.to_csv(index=False).encode("utf-8")


# ---------------------- LOAD STATIC GTFS ---------------------

@st.cache_data(show_spinner="Loading BMTC route and stop data...")
def load_small_gtfs():
    routes = pd.read_csv(os.path.join(BMTC_DIR, "routes.txt"), low_memory=False)
    stops = pd.read_csv(os.path.join(BMTC_DIR, "stops.txt"), low_memory=False)
    trips = pd.read_csv(os.path.join(BMTC_DIR, "trips.txt"), low_memory=False)
    return routes, stops, trips


@st.cache_data(show_spinner="Loading BMTC stop timetable...")
def load_stop_times():
    path = os.path.join(BMTC_DIR, "stop_times.txt")
    return pd.read_csv(
        path,
        usecols=[
            "trip_id", "stop_id", "stop_sequence",
            "arrival_time", "departure_time"
        ],
        dtype={
            "trip_id": "category",
            "stop_id": "category",
            "stop_sequence": "int32",
            "arrival_time": "str",
            "departure_time": "str"
        },
        low_memory=True
    )


@st.cache_data(show_spinner="Loading BMTC route geometry...")
def load_shapes():
    path = os.path.join(BMTC_DIR, "shapes.txt")
    return pd.read_csv(
        path,
        usecols=[
            "shape_id", "shape_pt_lat",
            "shape_pt_lon", "shape_pt_sequence"
        ],
        dtype={
            "shape_id": "category",
            "shape_pt_lat": "float32",
            "shape_pt_lon": "float32",
            "shape_pt_sequence": "int32"
        },
        low_memory=True
    )


try:
    bmtc_routes, bmtc_stops, bmtc_trips = load_small_gtfs()
    bmtc_stop_times = load_stop_times()
    bmtc_shapes = load_shapes()
    GTFS_ERROR = None
except Exception as exc:
    bmtc_routes = pd.DataFrame()
    bmtc_stops = pd.DataFrame()
    bmtc_trips = pd.DataFrame()
    bmtc_stop_times = pd.DataFrame()
    bmtc_shapes = pd.DataFrame()
    GTFS_ERROR = str(exc)


def has_gtfs_data():
    return GTFS_ERROR is None and not bmtc_routes.empty


# ------------------------ LIVE FEEDS -------------------------

@st.cache_data(ttl=15, show_spinner=False)
def fetch_live_bmtc_data():
    fetched_at = datetime.now(timezone.utc).isoformat()
    try:
        vehicle_response = requests.get(VEHICLE_POSITIONS_URL, timeout=20)
        vehicle_response.raise_for_status()
        trip_response = requests.get(TRIP_UPDATES_URL, timeout=20)
        trip_response.raise_for_status()

        vehicle_data = vehicle_response.json()
        trip_data = trip_response.json()
        return {
            "vehicles": vehicle_data,
            "trips": trip_data,
            "vehicle_http": vehicle_response.status_code,
            "trip_http": trip_response.status_code,
            "fetched_at": fetched_at,
            "error": None
        }
    except (requests.exceptions.RequestException, ValueError) as exc:
        return {
            "vehicles": None,
            "trips": None,
            "vehicle_http": None,
            "trip_http": None,
            "fetched_at": fetched_at,
            "error": str(exc)
        }


@st.cache_resource
def load_delay_models(path):
    return joblib.load(path)


# ---------------------- SHARED LOOKUPS -----------------------

if has_gtfs_data():
    ROUTE_NAME_MAP = (
        bmtc_routes.drop_duplicates("route_id")
        .set_index("route_id")["route_short_name"].to_dict()
        if {"route_id", "route_short_name"}.issubset(bmtc_routes.columns)
        else {}
    )
    STOP_NAME_MAP = (
        bmtc_stops.drop_duplicates("stop_id")
        .set_index("stop_id")["stop_name"].to_dict()
        if {"stop_id", "stop_name"}.issubset(bmtc_stops.columns)
        else {}
    )
else:
    ROUTE_NAME_MAP = {}
    STOP_NAME_MAP = {}


# --------------------------- SIDEBAR -------------------------

st.sidebar.markdown(
    """
    <div class="transitai-brand">
        <div class="transitai-brand-row">
            <div class="transitai-brand-icon">🚌</div>
            <div>
                <div class="transitai-brand-name">TransitAI</div>
                <div class="transitai-brand-tag">Bengaluru Mobility</div>
            </div>
        </div>
        <div class="transitai-brand-desc">
            Public transport intelligence, live fleet insights and route analytics.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "Explore Dashboard",
    [
        "Overview",
        "BMTC Dataset Analysis",
        "BMTC Route Explorer",
        "Live BMTC Tracking",
        "Delay Prediction",
        "Project Information"
    ]
)

st.sidebar.markdown(
    """
    <div class="transitai-sidebar-footer">
        <strong>BMTC NETWORK DASHBOARD</strong><br>
        Live information is sourced from community feeds. GPS and delay values
        are estimates and may not represent official BMTC data.
    </div>
    """,
    unsafe_allow_html=True
)

# Reset scroll position only when the selected page changes.
if st.session_state.get("_transitai_previous_page") != page:
    st.session_state["_transitai_previous_page"] = page
    components.html(
        """<script>
        setTimeout(() => {
            try {
                const doc = window.parent.document;
                const targets = [
                    doc.querySelector('[data-testid="stAppViewContainer"]'),
                    doc.querySelector('[data-testid="stMain"]'),
                    doc.scrollingElement
                ];
                targets.forEach(el => {
                    if (el) el.scrollTo({top: 0, left: 0, behavior: 'instant'});
                });
                window.parent.scrollTo(0, 0);
            } catch (e) {}
        }, 80);
        </script>""",
        height=0,
        width=0
    )

st.title("🚌 TransitAI")
st.caption("Bengaluru BMTC Network Analytics & Experimental Delay Estimation")

if GTFS_ERROR:
    st.error(
        "BMTC GTFS data could not be loaded. Check that Dataset/bmtc_gtfs "
        "contains routes.txt, stops.txt, trips.txt, stop_times.txt and shapes.txt. "
        f"Details: {GTFS_ERROR}"
    )
    st.stop()


# ============================================================
# OVERVIEW
# ============================================================

if page == "Overview":
    st.header("Bengaluru Public Transport Intelligence")
    st.write(
        "TransitAI combines BMTC scheduled route information, geographical "
        "exploration, community live vehicle feeds and experimental delay "
        "modelling in one dashboard."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Routes", f"{len(bmtc_routes):,}")
    c2.metric("Stops", f"{len(bmtc_stops):,}")
    c3.metric("Trips", f"{len(bmtc_trips):,}")
    c4.metric("Stop-time records", f"{len(bmtc_stop_times):,}")

    st.subheader("BMTC Network at a Glance")
    route_types = {
        0: "Tram / Light Rail",
        1: "Metro",
        2: "Rail",
        3: "Bus",
        4: "Ferry"
    }
    if "route_type" in bmtc_routes.columns:
        type_counts = (
            bmtc_routes.assign(
                **{"Transport Type": pd.to_numeric(
                    bmtc_routes["route_type"], errors="coerce"
                ).map(route_types).fillna("Other")}
            )["Transport Type"].value_counts().reset_index()
        )
        type_counts.columns = ["Transport Type", "Routes"]
        left, right = st.columns(2)
        with left:
            st.plotly_chart(
                px.pie(
                    type_counts, names="Transport Type",
                    values="Routes", hole=0.42,
                    title="Routes by Transport Type"
                ),
                use_container_width=True,
                key="overview_type_pie"
            )
        with right:
            if {"route_id", "route_short_name"}.issubset(bmtc_routes.columns):
                trip_counts = (
                    bmtc_trips.groupby("route_id").size()
                    .reset_index(name="Scheduled Trips")
                    .merge(
                        bmtc_routes[["route_id", "route_short_name"]],
                        on="route_id", how="left"
                    )
                    .sort_values("Scheduled Trips", ascending=False)
                    .head(10)
                )
                trip_counts["Route"] = trip_counts["route_short_name"].fillna("Unknown").astype(str)
                st.plotly_chart(
                    px.bar(
                        trip_counts, x="Route", y="Scheduled Trips",
                        text="Scheduled Trips",
                        title="Top 10 Routes by Scheduled Trips"
                    ),
                    use_container_width=True,
                    key="overview_top_routes"
                )

    st.subheader("Platform Modules")
    feature_cols = st.columns(3)
    feature_cards = [
        ("🗺️ Route Explorer", "Explore route paths, stop sequences, timetables and nearby stops."),
        ("📍 Live Tracking", "Inspect GPS locations, feed freshness, GPS anomalies and possible route deviations."),
        ("🤖 Delay Prediction", "Compare experimental ML estimates with clear reliability limitations.")
    ]
    for col, (heading, description) in zip(feature_cols, feature_cards):
        with col:
            st.markdown(f"### {heading}")
            st.write(description)

    st.info(
        "Data note: Static route and timetable data comes from the available "
        "BMTC GTFS dataset. Live GPS and trip updates are supplied by a "
        "community GTFS-Realtime feed, not an official guaranteed BMTC API. "
        "ML outputs are experimental estimates, not confirmed arrival times."
    )


# ============================================================
# DATASET ANALYSIS
# ============================================================

elif page == "BMTC Dataset Analysis":
    st.header("BMTC Dataset Analysis")
    st.write("Inspect network size, scheduled service patterns, geographic coverage and data quality.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Routes", f"{len(bmtc_routes):,}")
    c2.metric("Stops", f"{len(bmtc_stops):,}")
    c3.metric("Trips", f"{len(bmtc_trips):,}")
    c4.metric("Stop-time records", f"{len(bmtc_stop_times):,}")

    st.subheader("1. Transport Type Distribution")
    route_types = {0: "Tram / Light Rail", 1: "Metro", 2: "Rail", 3: "Bus", 4: "Ferry"}
    type_data = bmtc_routes.copy()
    type_data["Transport Type"] = pd.to_numeric(
        type_data["route_type"], errors="coerce"
    ).map(route_types).fillna("Other")
    type_data = type_data["Transport Type"].value_counts().reset_index()
    type_data.columns = ["Transport Type", "Routes"]
    st.plotly_chart(
        px.bar(type_data, x="Transport Type", y="Routes", text="Routes"),
        use_container_width=True,
        key="dataset_transport_chart"
    )

    st.subheader("2. Routes with Most Scheduled Trips")
    trip_counts = (
        bmtc_trips.groupby("route_id").size().reset_index(name="Scheduled Trips")
        .merge(
            bmtc_routes[["route_id", "route_short_name"]],
            on="route_id", how="left"
        )
    )
    trip_counts["Route"] = trip_counts["route_short_name"].fillna("Unknown").astype(str)
    top_routes = trip_counts.sort_values("Scheduled Trips", ascending=False).head(15)
    st.plotly_chart(
        px.bar(
            top_routes, x="Route", y="Scheduled Trips",
            text="Scheduled Trips", title="Top 15 Routes"
        ),
        use_container_width=True,
        key="dataset_top_routes"
    )

    st.subheader("3. Geographical Coverage of BMTC Stops")
    valid_stops = bmtc_stops.copy()
    valid_stops["stop_lat"] = pd.to_numeric(valid_stops["stop_lat"], errors="coerce")
    valid_stops["stop_lon"] = pd.to_numeric(valid_stops["stop_lon"], errors="coerce")
    valid_stops = valid_stops.dropna(subset=["stop_lat", "stop_lon"])
    valid_stops = valid_stops[
        valid_stops["stop_lat"].between(-90, 90)
        & valid_stops["stop_lon"].between(-180, 180)
    ]
    if not valid_stops.empty:
        st.plotly_chart(
            px.scatter_map(
                valid_stops,
                lat="stop_lat",
                lon="stop_lon",
                hover_name="stop_name",
                zoom=10,
                height=550,
                map_style="open-street-map",
                title="BMTC Stop Locations"
            ).update_layout(
                map_center={"lat": 12.9716, "lon": 77.5946},
                margin={"r": 0, "t": 40, "l": 0, "b": 0}
            ),
            use_container_width=True,
            key="dataset_stop_map"
        )
    else:
        st.warning("No valid stop coordinates are available.")

    st.subheader("4. Service Frequency by Hour")
    if {"arrival_time", "trip_id"}.issubset(bmtc_stop_times.columns):
        hourly = bmtc_stop_times[["arrival_time", "trip_id"]].copy()
        hourly["Hour"] = pd.to_numeric(
            hourly["arrival_time"].astype(str).str.extract(r"^(\d+):")[0],
            errors="coerce"
        )
        hourly = hourly.dropna(subset=["Hour"])
        hourly["Hour"] = hourly["Hour"].astype(int)
        hourly = hourly.groupby("Hour")["trip_id"].nunique().reset_index(name="Trips with a stop arrival")
        st.plotly_chart(
            px.bar(hourly, x="Hour", y="Trips with a stop arrival",
                   title="Scheduled Trips Represented by Stop Arrivals per Hour"),
            use_container_width=True,
            key="dataset_hourly_frequency"
        )
        st.caption("This is derived from scheduled stop-time records; it is not a count of buses actually operating.")

    st.subheader("5. Data Quality Report")
    quality_rows = [
        ("Routes missing route ID", int(bmtc_routes["route_id"].isna().sum()) if "route_id" in bmtc_routes else 0),
        ("Stops missing stop ID", int(bmtc_stops["stop_id"].isna().sum()) if "stop_id" in bmtc_stops else 0),
        ("Stops missing name", int(bmtc_stops["stop_name"].isna().sum()) if "stop_name" in bmtc_stops else 0),
        ("Stops missing latitude", int(pd.to_numeric(bmtc_stops["stop_lat"], errors="coerce").isna().sum()) if "stop_lat" in bmtc_stops else 0),
        ("Stops missing longitude", int(pd.to_numeric(bmtc_stops["stop_lon"], errors="coerce").isna().sum()) if "stop_lon" in bmtc_stops else 0),
        ("Trips missing route ID", int(bmtc_trips["route_id"].isna().sum()) if "route_id" in bmtc_trips else 0),
        ("Stop-time rows missing arrival time", int(bmtc_stop_times["arrival_time"].isna().sum()) if "arrival_time" in bmtc_stop_times else 0),
    ]
    quality_df = pd.DataFrame(quality_rows, columns=["Data Quality Check", "Affected Records"])
    st.dataframe(quality_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Data Quality Report",
        dataframe_csv(quality_df),
        "BMTC_Data_Quality_Report.csv",
        "text/csv",
        key="download_quality_report"
    )

    st.subheader("6. Dataset Explorer")
    dataset_choice = st.selectbox("Select dataset", ["Routes", "Stops", "Trips", "Stop Times", "Shapes"])
    dataset_map = {
        "Routes": bmtc_routes,
        "Stops": bmtc_stops,
        "Trips": bmtc_trips,
        "Stop Times": bmtc_stop_times,
        "Shapes": bmtc_shapes
    }
    selected_data = dataset_map[dataset_choice]
    st.caption(f"{len(selected_data):,} records in this dataset. Showing first 100 rows.")
    st.dataframe(selected_data.head(100), use_container_width=True, hide_index=True)
    st.download_button(
        "Download Dataset Preview",
        dataframe_csv(selected_data.head(100)),
        f"BMTC_{dataset_choice.lower().replace(' ', '_')}_preview.csv",
        "text/csv",
        key="download_dataset_preview"
    )
    st.info("Static GTFS describes scheduled service. It does not establish live bus locations, passenger counts or actual road traffic.")


# ============================================================
# ROUTE EXPLORER
# ============================================================

elif page == "BMTC Route Explorer":
    st.header("Bengaluru BMTC Route Explorer")
    st.write("Explore route directions, scheduled trips, stop sequences, route geometry and nearby stops.")

    if not {"route_id", "route_short_name"}.issubset(bmtc_routes.columns):
        st.error("The routes dataset is missing required route columns.")
        st.stop()

    route_options = bmtc_routes.copy()
    route_options["route_short_name"] = route_options["route_short_name"].fillna("Unknown").astype(str)
    route_options["route_label"] = (
        route_options["route_short_name"] + " | "
        + route_options.get("route_long_name", pd.Series("", index=route_options.index)).fillna("").astype(str)
    )
    route_options = route_options.drop_duplicates("route_id").sort_values("route_label")
    selected_route_id = st.selectbox(
        "Select BMTC route",
        route_options["route_id"].tolist(),
        format_func=lambda value: route_options.loc[
            route_options["route_id"] == value, "route_label"
        ].iloc[0],
        key="explorer_route"
    )
    selected_route_row = route_options[route_options["route_id"] == selected_route_id].iloc[0]
    route_trips = bmtc_trips[bmtc_trips["route_id"] == selected_route_id].copy()

    if route_trips.empty:
        st.warning("No scheduled trips are available for this route.")
        st.stop()

    route_trip_ids = route_trips["trip_id"].astype(str)
    route_stop_times = bmtc_stop_times[
        bmtc_stop_times["trip_id"].astype(str).isin(set(route_trip_ids))
    ].copy()

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Route", safe_text(selected_route_row["route_short_name"]))
    r2.metric("Scheduled Trips", f"{len(route_trips):,}")
    r3.metric("Unique Stops", f"{route_stop_times['stop_id'].nunique():,}")
    r4.metric("Directions", str(route_trips["direction_id"].nunique()) if "direction_id" in route_trips else "Unavailable")

    st.write("**Route name:**", safe_text(selected_route_row.get("route_long_name")))
    st.write("**Route description:**", safe_text(selected_route_row.get("route_desc")))

    if "direction_id" in route_trips.columns:
        directions = sorted(route_trips["direction_id"].dropna().unique().tolist())
    else:
        directions = [0]
    if not directions:
        st.warning("No direction information is available.")
        st.stop()

    direction_labels = {}
    for direction in directions:
        sample = route_trips[route_trips["direction_id"] == direction].iloc[0] if "direction_id" in route_trips else route_trips.iloc[0]
        sample_id = str(sample["trip_id"])
        sample_rows = bmtc_stop_times[bmtc_stop_times["trip_id"].astype(str) == sample_id].sort_values("stop_sequence")
        if not sample_rows.empty:
            first_name = STOP_NAME_MAP.get(sample_rows.iloc[0]["stop_id"], "Unknown")
            last_name = STOP_NAME_MAP.get(sample_rows.iloc[-1]["stop_id"], "Unknown")
            direction_labels[direction] = f"{first_name} → {last_name}"
        else:
            direction_labels[direction] = f"Direction {direction}"

    selected_direction = st.selectbox(
        "Select direction",
        directions,
        format_func=lambda value: direction_labels.get(value, str(value)),
        key="explorer_direction"
    )
    if "direction_id" in route_trips:
        direction_trips = route_trips[route_trips["direction_id"] == selected_direction]
    else:
        direction_trips = route_trips

    selected_trip = st.selectbox(
        "Select scheduled trip",
        direction_trips["trip_id"].astype(str).tolist(),
        key="explorer_trip"
    )
    trip_info = direction_trips[direction_trips["trip_id"].astype(str) == selected_trip].iloc[0]
    trip_stops = bmtc_stop_times[
        bmtc_stop_times["trip_id"].astype(str) == selected_trip
    ].sort_values("stop_sequence").copy()
    trip_stops = trip_stops.merge(
        bmtc_stops[["stop_id", "stop_name", "stop_lat", "stop_lon"]],
        on="stop_id", how="left"
    )
    if trip_stops.empty:
        st.warning("No stop-time records are available for this trip.")
        st.stop()

    first_stop = trip_stops.iloc[0]
    last_stop = trip_stops.iloc[-1]
    departure = pd.to_timedelta(first_stop["departure_time"], errors="coerce")
    arrival = pd.to_timedelta(last_stop["arrival_time"], errors="coerce")
    duration = (arrival - departure).total_seconds() / 60 if pd.notna(arrival) and pd.notna(departure) else np.nan

    st.subheader("Selected Journey")
    j1, j2, j3, j4 = st.columns(4)
    j1.metric("Starting stop", safe_text(first_stop["stop_name"]))
    j2.metric("Destination", safe_text(last_stop["stop_name"]))
    j3.metric("Total stops", len(trip_stops))
    j4.metric("Scheduled duration", format_minutes(duration))
    st.caption(
        f"Scheduled departure: {safe_text(first_stop['departure_time'])} | "
        f"Scheduled arrival: {safe_text(last_stop['arrival_time'])} | "
        f"Trip headsign: {safe_text(trip_info.get('trip_headsign'))}"
    )

    display_stops = trip_stops[
        ["stop_sequence", "stop_id", "stop_name", "arrival_time", "departure_time"]
    ].copy()
    display_stops.columns = [
        "Stop Sequence", "Stop ID", "Bus Stop Name",
        "Scheduled Arrival", "Scheduled Departure"
    ]
    arrival_td = pd.to_timedelta(display_stops["Scheduled Arrival"], errors="coerce")
    previous_departure = pd.to_timedelta(display_stops["Scheduled Departure"], errors="coerce").shift(1)
    between = (arrival_td - previous_departure).dt.total_seconds() / 60
    display_stops["Time from Previous Stop (min)"] = between.round(1)
    display_stops["Stop Type"] = "Intermediate"
    if not display_stops.empty:
        display_stops.loc[display_stops.index[0], "Stop Type"] = "Start"
        display_stops.loc[display_stops.index[-1], "Stop Type"] = "Destination"

    st.subheader("Scheduled Stop Sequence")
    search_text = st.text_input("Search a stop on this trip", placeholder="Type a stop name...")
    shown_stops = display_stops
    if search_text:
        shown_stops = display_stops[
            display_stops["Bus Stop Name"].astype(str).str.contains(search_text, case=False, na=False)
        ]
    st.dataframe(shown_stops, use_container_width=True, hide_index=True, height=380)

    st.download_button(
        "Download Trip Timetable",
        dataframe_csv(display_stops),
        f"BMTC_{safe_text(selected_route_row['route_short_name'], 'route')}_timetable.csv",
        "text/csv",
        key="download_explorer_timetable"
    )

    # Geometry and route distance
    st.subheader("Interactive Route Map")
    shape_id = trip_info.get("shape_id")
    route_shape = pd.DataFrame()
    if pd.notna(shape_id) and "shape_id" in bmtc_shapes.columns:
        route_shape = bmtc_shapes[
            bmtc_shapes["shape_id"].astype(str) == str(shape_id)
        ].sort_values("shape_pt_sequence").copy()
    if not route_shape.empty:
        route_shape["shape_pt_lat"] = pd.to_numeric(route_shape["shape_pt_lat"], errors="coerce")
        route_shape["shape_pt_lon"] = pd.to_numeric(route_shape["shape_pt_lon"], errors="coerce")
        route_shape = route_shape.dropna(subset=["shape_pt_lat", "shape_pt_lon"])

    map_stops = trip_stops.copy()
    map_stops["stop_lat"] = pd.to_numeric(map_stops["stop_lat"], errors="coerce")
    map_stops["stop_lon"] = pd.to_numeric(map_stops["stop_lon"], errors="coerce")
    map_stops = map_stops.dropna(subset=["stop_lat", "stop_lon"])
    map_stops = map_stops[
        map_stops["stop_lat"].between(-90, 90)
        & map_stops["stop_lon"].between(-180, 180)
    ].reset_index(drop=True)

    if map_stops.empty and route_shape.empty:
        st.warning("No valid route geometry or stop coordinates are available for this trip.")
    else:
        if not route_shape.empty:
            line_lat = route_shape["shape_pt_lat"].to_numpy(dtype=float)
            line_lon = route_shape["shape_pt_lon"].to_numpy(dtype=float)
            route_distance = float(np.nansum(haversine_km(
                line_lat[:-1], line_lon[:-1], line_lat[1:], line_lon[1:]
            ))) if len(route_shape) > 1 else 0.0
        else:
            line_lat = map_stops["stop_lat"].to_numpy(dtype=float)
            line_lon = map_stops["stop_lon"].to_numpy(dtype=float)
            route_distance = float(np.nansum(haversine_km(
                line_lat[:-1], line_lon[:-1], line_lat[1:], line_lon[1:]
            ))) if len(map_stops) > 1 else 0.0

        map_center = [
            float(map_stops["stop_lat"].mean()) if not map_stops.empty else float(route_shape["shape_pt_lat"].mean()),
            float(map_stops["stop_lon"].mean()) if not map_stops.empty else float(route_shape["shape_pt_lon"].mean())
        ]
        route_map = folium.Map(location=map_center, zoom_start=12, tiles="OpenStreetMap")

        if not route_shape.empty:
            folium.PolyLine(
                list(zip(route_shape["shape_pt_lat"], route_shape["shape_pt_lon"])),
                color="#1769aa", weight=5, opacity=0.85,
                tooltip=f"Route {safe_text(selected_route_row['route_short_name'])}"
            ).add_to(route_map)
        elif len(map_stops) > 1:
            folium.PolyLine(
                list(zip(map_stops["stop_lat"], map_stops["stop_lon"])),
                color="#1769aa", weight=4, dash_array="8, 8",
                tooltip="Approximate stop-to-stop line"
            ).add_to(route_map)

        for _, stop in map_stops.iterrows():
            popup = (
                f"<b>{escape(safe_text(stop['stop_name']))}</b><br>"
                f"Sequence: {escape(str(stop['stop_sequence']))}<br>"
                f"Arrival: {escape(safe_text(stop['arrival_time']))}<br>"
                f"Departure: {escape(safe_text(stop['departure_time']))}"
            )
            folium.CircleMarker(
                [stop["stop_lat"], stop["stop_lon"]],
                radius=5, color="orange", fill=True,
                fill_color="orange", fill_opacity=0.9,
                tooltip=safe_text(stop["stop_name"]),
                popup=folium.Popup(popup, max_width=280)
            ).add_to(route_map)

        if not map_stops.empty:
            start = map_stops.iloc[0]
            end = map_stops.iloc[-1]
            folium.Marker(
                [start["stop_lat"], start["stop_lon"]],
                tooltip="Starting stop",
                popup=f"Start: {escape(safe_text(start['stop_name']))}",
                icon=folium.Icon(color="green", icon="play", prefix="fa")
            ).add_to(route_map)
            folium.Marker(
                [end["stop_lat"], end["stop_lon"]],
                tooltip="Destination",
                popup=f"Destination: {escape(safe_text(end['stop_name']))}",
                icon=folium.Icon(color="red", icon="flag", prefix="fa")
            ).add_to(route_map)

        map_points = list(zip(map_stops["stop_lat"], map_stops["stop_lon"])) if not map_stops.empty else []
        if not route_shape.empty:
            map_points += list(zip(route_shape["shape_pt_lat"], route_shape["shape_pt_lon"]))
        if map_points:
            route_map.fit_bounds(map_points)

        components.html(route_map.get_root().render(), height=620, scrolling=False)
        st.metric("Approximate route geometry distance", f"{route_distance:.2f} km" if route_distance else "Unavailable")
        st.caption("Distance follows the GTFS shape points where available; it is not a road-distance or journey-time measurement.")

    st.subheader("Nearby BMTC Stops")
    if not map_stops.empty:
        route_stop_labels = (
            map_stops["stop_sequence"].astype(str) + " | " + map_stops["stop_name"].astype(str)
        )
        selected_label = st.selectbox(
            "Choose a route stop as the search centre",
            route_stop_labels.tolist(),
            key="nearby_stop_centre"
        )
        centre = map_stops.iloc[route_stop_labels.tolist().index(selected_label)]
        radius = st.slider("Nearby radius (km)", 0.5, 5.0, 1.0, 0.5, key="nearby_stop_radius")

        all_stops = bmtc_stops.copy()
        all_stops["stop_lat"] = pd.to_numeric(all_stops["stop_lat"], errors="coerce")
        all_stops["stop_lon"] = pd.to_numeric(all_stops["stop_lon"], errors="coerce")
        all_stops = all_stops.dropna(subset=["stop_lat", "stop_lon"])
        all_stops = all_stops[
            all_stops["stop_lat"].between(-90, 90)
            & all_stops["stop_lon"].between(-180, 180)
        ].copy()
        all_stops["Distance (km)"] = haversine_km(
            float(centre["stop_lat"]), float(centre["stop_lon"]),
            all_stops["stop_lat"].to_numpy(dtype=float),
            all_stops["stop_lon"].to_numpy(dtype=float)
        )
        route_stop_ids = set(map_stops["stop_id"].astype(str))
        nearby = all_stops[
            (all_stops["Distance (km)"] <= radius)
            & (~all_stops["stop_id"].astype(str).isin(route_stop_ids))
        ].sort_values("Distance (km)")
        st.metric("Additional stops within radius", len(nearby))
        nearby_view = nearby[["stop_id", "stop_name", "Distance (km)"]].copy()
        nearby_view["Distance (km)"] = nearby_view["Distance (km)"].round(3)
        st.dataframe(nearby_view.head(200), use_container_width=True, hide_index=True)
        st.download_button(
            "Download Nearby Stops",
            dataframe_csv(nearby_view),
            "BMTC_Nearby_Stops.csv",
            "text/csv",
            key="download_nearby_explorer"
        )
    else:
        st.info("Nearby-stop search needs valid route stop coordinates.")


# ============================================================
# LIVE BMTC TRACKING
# ============================================================

elif page == "Live BMTC Tracking":
    st.header("Live BMTC Bus Tracking")
    st.write("Inspect community-feed vehicle GPS positions and trip updates.")

    top_left, top_right = st.columns([1, 3])
    with top_left:
        if st.button("🔄 Refresh Live Data", type="primary", key="refresh_live"):
            fetch_live_bmtc_data.clear()
            st.rerun()

    feed_bundle = fetch_live_bmtc_data()
    fetched_at = feed_bundle["fetched_at"]
    try:
        fetched_label = pd.Timestamp(fetched_at).tz_convert(IST).strftime("%d-%m-%Y %I:%M:%S %p")
    except Exception:
        fetched_label = fetched_at
    top_right.caption(f"Last fetch attempt: {fetched_label} IST | Cache lifetime: 15 seconds")

    if feed_bundle["error"]:
        st.error(f"Live feed request failed: {feed_bundle['error']}")
        st.warning("The static route and timetable pages remain available. Try refreshing later.")
        st.stop()

    vehicle_data = feed_bundle["vehicles"] or {}
    trip_data = feed_bundle["trips"] or {}
    vehicle_entities = vehicle_data.get("entity", []) or []
    trip_entities = trip_data.get("entity", []) or []

    feed_col1, feed_col2, feed_col3 = st.columns(3)
    feed_col1.metric("Vehicle feed HTTP", str(feed_bundle["vehicle_http"]))
    feed_col2.metric("Trip-update feed HTTP", str(feed_bundle["trip_http"]))
    feed_col3.metric("Raw vehicle entities", f"{len(vehicle_entities):,}")

    now_utc = datetime.now(timezone.utc)
    live_rows = []
    invalid_coordinates = 0
    duplicate_vehicle_ids = 0
    seen_vehicle_ids = set()

    for entity in vehicle_entities:
        vehicle = entity.get("vehicle", {}) or {}
        position = vehicle.get("position", {}) or {}
        descriptor = vehicle.get("vehicle", {}) or {}
        trip = vehicle.get("trip", {}) or {}

        raw_lat = position.get("latitude")
        raw_lon = position.get("longitude")
        try:
            lat = float(raw_lat)
            lon = float(raw_lon)
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise ValueError("Coordinates outside valid range")
        except (ValueError, TypeError):
            invalid_coordinates += 1
            continue

        vehicle_id = safe_text(descriptor.get("id", entity.get("id")), "Unknown")
        if vehicle_id in seen_vehicle_ids:
            duplicate_vehicle_ids += 1
        seen_vehicle_ids.add(vehicle_id)

        raw_ts = vehicle.get("timestamp")
        gps_age = None
        gps_ts_text = "Unavailable"
        gps_freshness = "Timestamp unavailable"
        gps_ts_unix = None
        try:
            if raw_ts is not None:
                gps_ts_unix = float(raw_ts)
                gps_dt = datetime.fromtimestamp(gps_ts_unix, tz=timezone.utc)
                gps_age = (now_utc - gps_dt).total_seconds()
                gps_ts_text = gps_dt.astimezone(IST).strftime("%d-%m-%Y %I:%M:%S %p")
                if gps_age < -60:
                    gps_freshness = "Timestamp invalid"
                elif gps_age <= 120:
                    gps_freshness = "Fresh"
                elif gps_age <= 300:
                    gps_freshness = "Delayed"
                else:
                    gps_freshness = "Stale"
        except (ValueError, TypeError, OverflowError, OSError):
            gps_freshness = "Timestamp invalid"

        live_rows.append({
            "Bus Number": vehicle_id,
            "Route ID": safe_text(trip.get("routeId"), "Not available"),
            "Trip ID": safe_text(trip.get("tripId"), "Not available"),
            "Latitude": lat,
            "Longitude": lon,
            "Bearing": position.get("bearing"),
            "Current Stop Sequence": vehicle.get("currentStopSequence"),
            "Current Status": safe_text(vehicle.get("currentStatus"), "Unknown"),
            "Stop ID": safe_text(vehicle.get("stopId"), "Not available"),
            "GPS Timestamp": gps_ts_text,
            "GPS Timestamp Unix": gps_ts_unix,
            "GPS Age (seconds)": round(gps_age) if gps_age is not None else None,
            "GPS Freshness": gps_freshness
        })

    live_df = pd.DataFrame(live_rows)

    if live_df.empty:
        st.warning("No vehicle records with valid GPS coordinates are currently available.")
    else:
        live_df["Route Name"] = live_df["Route ID"].map(ROUTE_NAME_MAP).fillna("Unknown")
        live_df["Feed-reported Stop"] = live_df["Stop ID"].map(STOP_NAME_MAP).fillna("Unknown")

        # Nearest geographical stop: independent of feed stop assignment.
        stop_coords = bmtc_stops[["stop_id", "stop_name", "stop_lat", "stop_lon"]].copy()
        stop_coords["stop_lat"] = pd.to_numeric(stop_coords["stop_lat"], errors="coerce")
        stop_coords["stop_lon"] = pd.to_numeric(stop_coords["stop_lon"], errors="coerce")
        stop_coords = stop_coords.dropna(subset=["stop_lat", "stop_lon"])
        stop_coords = stop_coords[
            stop_coords["stop_lat"].between(-90, 90)
            & stop_coords["stop_lon"].between(-180, 180)
        ].reset_index(drop=True)

        nearest_ids, nearest_names, nearest_distances = [], [], []
        if not stop_coords.empty:
            slat = stop_coords["stop_lat"].to_numpy(dtype=float)
            slon = stop_coords["stop_lon"].to_numpy(dtype=float)
            blat = live_df["Latitude"].to_numpy(dtype=float)
            blon = live_df["Longitude"].to_numpy(dtype=float)

            if cKDTree is not None:
                # 3-D unit-sphere coordinates make nearest-neighbour lookup fast
                # while preserving geographical nearest-stop ordering.
                stop_lat_rad = np.radians(slat)
                stop_lon_rad = np.radians(slon)
                stop_xyz = np.column_stack((
                    np.cos(stop_lat_rad) * np.cos(stop_lon_rad),
                    np.cos(stop_lat_rad) * np.sin(stop_lon_rad),
                    np.sin(stop_lat_rad)
                ))
                bus_lat_rad = np.radians(blat)
                bus_lon_rad = np.radians(blon)
                bus_xyz = np.column_stack((
                    np.cos(bus_lat_rad) * np.cos(bus_lon_rad),
                    np.cos(bus_lat_rad) * np.sin(bus_lon_rad),
                    np.sin(bus_lat_rad)
                ))
                stop_tree = cKDTree(stop_xyz)
                _, nearest_indices = stop_tree.query(bus_xyz, k=1, workers=-1)
                nearest_ids = stop_coords.iloc[nearest_indices]["stop_id"].tolist()
                nearest_names = stop_coords.iloc[nearest_indices]["stop_name"].tolist()
                nearest_distances = haversine_km(
                    blat, blon, slat[nearest_indices], slon[nearest_indices]
                )
                nearest_distances = np.round(nearest_distances, 3).tolist()
            else:
                # Compatibility fallback if SciPy is not installed.
                for _, bus in live_df.iterrows():
                    distances = haversine_km(
                        float(bus["Latitude"]), float(bus["Longitude"]), slat, slon
                    )
                    idx = int(np.argmin(distances))
                    nearest_ids.append(stop_coords.iloc[idx]["stop_id"])
                    nearest_names.append(stop_coords.iloc[idx]["stop_name"])
                    nearest_distances.append(round(float(distances[idx]), 3))
        else:
            nearest_ids = ["Unavailable"] * len(live_df)
            nearest_names = ["Unavailable"] * len(live_df)
            nearest_distances = [None] * len(live_df)

        live_df["Nearest Stop ID"] = nearest_ids
        live_df["Nearest Stop Name"] = nearest_names
        live_df["Distance to Nearest Stop (km)"] = nearest_distances

        # GPS movement anomaly comparison between distinct feed timestamps.
        if "bmtc_previous_gps" not in st.session_state:
            st.session_state["bmtc_previous_gps"] = {}
        previous_gps = st.session_state["bmtc_previous_gps"]
        anomaly_status, estimated_speeds, movement_distances = [], [], []

        for _, bus in live_df.iterrows():
            bus_id = str(bus["Bus Number"])
            current_ts = bus["GPS Timestamp Unix"]
            anomaly = "Timestamp unavailable"
            speed = None
            distance = None
            if pd.notna(current_ts):
                current_ts = float(current_ts)
                previous = previous_gps.get(bus_id)
                if previous is None:
                    anomaly = "Baseline reading"
                    previous_gps[bus_id] = {
                        "latitude": float(bus["Latitude"]),
                        "longitude": float(bus["Longitude"]),
                        "timestamp": current_ts
                    }
                elif current_ts > previous["timestamp"]:
                    elapsed = current_ts - previous["timestamp"]
                    distance = float(haversine_km(
                        previous["latitude"], previous["longitude"],
                        float(bus["Latitude"]), float(bus["Longitude"])
                    ))
                    speed = distance / (elapsed / 3600) if elapsed > 0 else None
                    anomaly = "Suspicious GPS jump" if speed is not None and speed > 80 else "Normal movement"
                    previous_gps[bus_id] = {
                        "latitude": float(bus["Latitude"]),
                        "longitude": float(bus["Longitude"]),
                        "timestamp": current_ts
                    }
                elif current_ts == previous["timestamp"]:
                    anomaly = "Waiting for new GPS reading"
                else:
                    anomaly = "Older GPS reading"
            anomaly_status.append(anomaly)
            estimated_speeds.append(round(speed, 2) if speed is not None else None)
            movement_distances.append(round(distance, 3) if distance is not None else None)

        live_df["GPS Anomaly Status"] = anomaly_status
        live_df["Estimated GPS Speed (km/h)"] = estimated_speeds
        live_df["Distance Since Previous GPS (km)"] = movement_distances

        # Route deviation against the GTFS shape assigned to the trip.
        live_df["Route Deviation Status"] = "Cannot Verify"
        live_df["Distance from Route (km)"] = None

        required_trip_cols = {"trip_id", "shape_id"}
        required_shape_cols = {"shape_id", "shape_pt_lat", "shape_pt_lon"}
        if required_trip_cols.issubset(bmtc_trips.columns) and required_shape_cols.issubset(bmtc_shapes.columns):
            trip_shape = (
                bmtc_trips[["trip_id", "shape_id"]]
                .dropna()
                .drop_duplicates("trip_id")
                .assign(
                    trip_id=lambda x: x["trip_id"].astype(str),
                    shape_id=lambda x: x["shape_id"].astype(str)
                )
                .set_index("trip_id")["shape_id"].to_dict()
            )
            relevant_shape_ids = set(live_df["Trip ID"].astype(str).map(trip_shape).dropna())
            shape_subset = bmtc_shapes[
                bmtc_shapes["shape_id"].astype(str).isin(relevant_shape_ids)
            ][["shape_id", "shape_pt_lat", "shape_pt_lon"]].copy()
            shape_subset["shape_pt_lat"] = pd.to_numeric(shape_subset["shape_pt_lat"], errors="coerce")
            shape_subset["shape_pt_lon"] = pd.to_numeric(shape_subset["shape_pt_lon"], errors="coerce")
            shape_subset = shape_subset.dropna(subset=["shape_pt_lat", "shape_pt_lon"])
            shape_lookup = {}
            for sid, group in shape_subset.groupby("shape_id"):
                shape_lookup[str(sid)] = (
                    group["shape_pt_lat"].to_numpy(dtype=float),
                    group["shape_pt_lon"].to_numpy(dtype=float)
                )

            deviations, distances_from_route = [], []
            for _, bus in live_df.iterrows():
                sid = trip_shape.get(str(bus["Trip ID"]))
                if sid is None or sid not in shape_lookup:
                    deviations.append("Cannot Verify")
                    distances_from_route.append(None)
                    continue
                lats, lons = shape_lookup[sid]
                distances = haversine_km(
                    float(bus["Latitude"]), float(bus["Longitude"]), lats, lons
                )
                minimum = float(np.min(distances))
                distances_from_route.append(round(minimum, 3))
                deviations.append("On Route" if minimum <= 0.5 else "Possible Deviation")
            live_df["Route Deviation Status"] = deviations
            live_df["Distance from Route (km)"] = distances_from_route

        # Search and filters.
        st.subheader("Live Vehicle Filters")
        search_col, route_col, status_col = st.columns([1.4, 1, 1])
        bus_search = search_col.text_input(
            "Search bus / route / trip",
            placeholder="Enter bus number, route or trip ID",
            key="live_bus_search"
        )
        route_values = sorted(live_df["Route Name"].astype(str).unique().tolist())
        status_values = sorted(live_df["Current Status"].astype(str).unique().tolist())
        route_filter = route_col.multiselect(
            "Routes", route_values, default=route_values, key="live_route_filter"
        )
        status_filter = status_col.multiselect(
            "Vehicle statuses", status_values, default=status_values, key="live_status_filter"
        )

        display_live_df = live_df[
            live_df["Route Name"].astype(str).isin(route_filter)
            & live_df["Current Status"].astype(str).isin(status_filter)
        ].copy()
        if bus_search.strip():
            q = bus_search.strip().lower()
            mask = (
                display_live_df["Bus Number"].astype(str).str.lower().str.contains(q, na=False)
                | display_live_df["Route Name"].astype(str).str.lower().str.contains(q, na=False)
                | display_live_df["Trip ID"].astype(str).str.lower().str.contains(q, na=False)
            )
            display_live_df = display_live_df[mask]

        # Dashboard metrics and feed diagnostics.
        st.subheader("Live Tracking Dashboard")
        total = len(live_df)
        moving = live_df["Current Status"].str.upper().eq("IN_TRANSIT_TO").sum()
        stopped = live_df["Current Status"].str.upper().eq("STOPPED_AT").sum()
        fresh = live_df["GPS Freshness"].eq("Fresh").sum()
        delayed_gps = live_df["GPS Freshness"].eq("Delayed").sum()
        stale = live_df["GPS Freshness"].eq("Stale").sum()
        possible_deviation = live_df["Route Deviation Status"].eq("Possible Deviation").sum()
        suspicious = live_df["GPS Anomaly Status"].eq("Suspicious GPS jump").sum()

        metric_rows = [
            ("GPS buses", total),
            ("Filtered buses", len(display_live_df)),
            ("Moving status", int(moving)),
            ("Stopped status", int(stopped)),
            ("Fresh GPS", int(fresh)),
            ("Delayed / stale GPS", int(delayed_gps + stale)),
            ("Possible deviations", int(possible_deviation)),
            ("Suspicious GPS jumps", int(suspicious))
        ]
        for start in range(0, len(metric_rows), 4):
            cols = st.columns(4)
            for col, (label, value) in zip(cols, metric_rows[start:start + 4]):
                col.metric(label, f"{value:,}")

        with st.expander("Feed health and data-quality diagnostics", expanded=False):
            d1, d2, d3, d4 = st.columns(4)
            d1.metric("Invalid coordinate records skipped", invalid_coordinates)
            d2.metric("Repeated vehicle IDs in feed", duplicate_vehicle_ids)
            d3.metric("GPS timestamps unavailable", int(live_df["GPS Freshness"].eq("Timestamp unavailable").sum()))
            d4.metric("Trips without matched GTFS shape", int(live_df["Route Deviation Status"].eq("Cannot Verify").sum()))
            freshness_counts = live_df["GPS Freshness"].value_counts().rename_axis("GPS Freshness").reset_index(name="Buses")
            st.dataframe(freshness_counts, use_container_width=True, hide_index=True)
            st.caption(
                "Fresh: up to 120 seconds old; Delayed: 121–300 seconds; "
                "Stale: older than 300 seconds. These are project monitoring thresholds."
            )

        st.subheader("Vehicle Status Breakdown")
        status_counts = live_df["Current Status"].fillna("Unknown").value_counts().rename_axis("Status").reset_index(name="Vehicles")
        st.plotly_chart(
            px.bar(status_counts, x="Status", y="Vehicles", text="Vehicles"),
            use_container_width=True,
            key="live_status_breakdown"
        )

        # Interactive map.
        st.subheader("Live Bus Map")
        if not display_live_df.empty:
            map_centre = [
                float(display_live_df["Latitude"].mean()),
                float(display_live_df["Longitude"].mean())
            ]
            live_map = folium.Map(location=map_centre, zoom_start=11, tiles="OpenStreetMap")
            # Keep all filtered buses in metrics and tables, but cap map markers
            # so thousands of vehicles do not make the page slow or unresponsive.
            map_bus_df = display_live_df.head(500)
            for _, bus in map_bus_df.iterrows():
                bus_number = escape(str(bus["Bus Number"]))
                route_name = escape(str(bus["Route Name"]))
                trip_id = escape(str(bus["Trip ID"]))
                status = escape(str(bus["Current Status"]))
                freshness = escape(str(bus["GPS Freshness"]))
                anomaly = escape(str(bus["GPS Anomaly Status"]))
                deviation = escape(str(bus["Route Deviation Status"]))
                feed_stop = escape(str(bus["Feed-reported Stop"]))
                nearest_stop = escape(str(bus["Nearest Stop Name"]))
                nearest_distance = bus["Distance to Nearest Stop (km)"]
                route_distance = bus["Distance from Route (km)"]
                gps_age = bus["GPS Age (seconds)"]
                speed = bus["Estimated GPS Speed (km/h)"]

                popup_html = f"""
                <div style="width:300px;font-family:Arial;font-size:13px;">
                    <h3>🚌 BMTC Bus Details</h3><hr>
                    <b>Bus:</b> {bus_number}<br>
                    <b>Route:</b> {route_name}<br>
                    <b>Trip ID:</b> {trip_id}<br>
                    <b>Status:</b> {status}<br>
                    <b>Feed-reported stop:</b> {feed_stop}<br>
                    <b>Nearest geographical stop:</b> {nearest_stop}<br>
                    <b>Distance to nearest stop:</b> {nearest_distance if pd.notna(nearest_distance) else 'Unavailable'} km<br>
                    <b>GPS freshness:</b> {freshness}<br>
                    <b>GPS age:</b> {gps_age if pd.notna(gps_age) else 'Unavailable'} seconds<br>
                    <b>GPS timestamp:</b> {escape(str(bus['GPS Timestamp']))}<br>
                    <b>GPS anomaly:</b> {anomaly}<br>
                    <b>Estimated speed between feed readings:</b> {speed if pd.notna(speed) else 'Unavailable'} km/h<br>
                    <b>Route check:</b> {deviation}<br>
                    <b>Distance from route shape:</b> {route_distance if pd.notna(route_distance) else 'Unavailable'} km<br>
                    <b>Stop sequence:</b> {escape(str(bus['Current Stop Sequence']))}<br>
                    <b>Latitude:</b> {float(bus['Latitude']):.6f}<br>
                    <b>Longitude:</b> {float(bus['Longitude']):.6f}<br>
                    <hr><small>Nearest stop is a straight-line geographic calculation, not proof that this bus serves that stop.</small><br>
                    <small>Route check compares GPS with the nearest GTFS shape point. "Possible Deviation" is not confirmation of a diversion.</small>
                </div>
                """
                folium.Marker(
                    [float(bus["Latitude"]), float(bus["Longitude"])],
                    tooltip=f"🚌 {bus_number} | Route {route_name}",
                    popup=folium.Popup(popup_html, max_width=340),
                    icon=folium.DivIcon(
                        html='<div style="font-size:24px;width:32px;height:32px;">🚌</div>'
                    )
                ).add_to(live_map)

            live_map.fit_bounds(list(zip(
                display_live_df["Latitude"].astype(float),
                display_live_df["Longitude"].astype(float)
            )))
            components.html(live_map.get_root().render(), height=650, scrolling=False)
            if len(display_live_df) > len(map_bus_df):
                st.caption(
                    f"Showing {len(map_bus_df):,} of {len(display_live_df):,} filtered buses on the map "
                    "(map marker limit for performance). Metrics and tables still use all filtered buses."
                )
            st.caption("Markers use the original GPS coordinates supplied by the community feed; they are not snapped to stops or route lines.")
        else:
            st.info("No buses match the current search and filters.")

        # Parse trip updates.
        arrival_rows = []
        for entity in trip_entities:
            update = entity.get("tripUpdate", {}) or {}
            trip = update.get("trip", {}) or {}
            route_id = safe_text(trip.get("routeId"), "Unknown")
            trip_id = safe_text(trip.get("tripId"), "Unknown")
            for stop_update in update.get("stopTimeUpdate", []) or []:
                arrival = stop_update.get("arrival", {}) or {}
                departure = stop_update.get("departure", {}) or {}
                event_time = arrival.get("time", departure.get("time"))
                delay_seconds = arrival.get("delay", departure.get("delay"))
                if event_time is None:
                    continue
                try:
                    expected = pd.to_datetime(
                        int(event_time), unit="s", utc=True
                    ).tz_convert(IST)
                    expected_text = expected.strftime("%d-%m-%Y %I:%M:%S %p")
                except (ValueError, TypeError, OverflowError):
                    continue

                stop_id = safe_text(stop_update.get("stopId"), "Unknown")
                try:
                    delay_min = float(delay_seconds) / 60 if delay_seconds is not None else np.nan
                except (ValueError, TypeError):
                    delay_min = np.nan

                if pd.isna(delay_min):
                    delay_status = "Delay unavailable"
                elif delay_min > 1:
                    delay_status = "Delayed"
                elif delay_min < -1:
                    delay_status = "Early"
                else:
                    delay_status = "On Time"

                arrival_rows.append({
                    "Route Name": ROUTE_NAME_MAP.get(route_id, "Unknown"),
                    "Route ID": route_id,
                    "Trip ID": trip_id,
                    "Stop ID": stop_id,
                    "Stop Name": STOP_NAME_MAP.get(stop_id, "Unknown"),
                    "Expected Arrival": expected_text,
                    "Delay (minutes)": round(delay_min, 1) if pd.notna(delay_min) else None,
                    "Status": delay_status
                })

        arrival_df = pd.DataFrame(arrival_rows)
        st.subheader("Live Arrival and Delay Updates")
        if not arrival_df.empty:
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("Stop updates", len(arrival_df))
            a2.metric("Delayed", int(arrival_df["Status"].eq("Delayed").sum()))
            a3.metric("On time", int(arrival_df["Status"].eq("On Time").sum()))
            a4.metric("Early", int(arrival_df["Status"].eq("Early").sum()))

            ac1, ac2, ac3 = st.columns([1, 1, 1.2])
            arrival_routes = sorted(arrival_df["Route Name"].astype(str).unique().tolist())
            selected_arrival_routes = ac1.multiselect(
                "Arrival routes", arrival_routes, default=arrival_routes,
                key="arrival_route_filter"
            )
            arrival_statuses = sorted(arrival_df["Status"].unique().tolist())
            selected_arrival_statuses = ac2.multiselect(
                "Arrival status", arrival_statuses, default=arrival_statuses,
                key="arrival_status_filter"
            )
            arrival_search = ac3.text_input(
                "Search arrival stop / trip", key="arrival_search"
            )
            filtered_arrivals = arrival_df[
                arrival_df["Route Name"].isin(selected_arrival_routes)
                & arrival_df["Status"].isin(selected_arrival_statuses)
            ].copy()
            if arrival_search.strip():
                q = arrival_search.strip().lower()
                filtered_arrivals = filtered_arrivals[
                    filtered_arrivals["Stop Name"].astype(str).str.lower().str.contains(q, na=False)
                    | filtered_arrivals["Trip ID"].astype(str).str.lower().str.contains(q, na=False)
                ]
            st.dataframe(filtered_arrivals, use_container_width=True, hide_index=True, height=380)
            st.caption("Arrival times and delay values are provider-reported estimates, not guaranteed future arrival times.")
        else:
            st.info("No trip-update stop arrivals are currently available.")

        st.subheader("Complete Live Bus Details")
        st.dataframe(display_live_df, use_container_width=True, hide_index=True, height=420)

        st.subheader("Download Live Data")
        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download filtered live bus data",
            dataframe_csv(display_live_df),
            "BMTC_Live_Bus_Data.csv",
            "text/csv",
            key="download_live_bus_csv"
        )
        dl2.download_button(
            "Download filtered arrival data",
            dataframe_csv(filtered_arrivals if not arrival_df.empty else arrival_df),
            "BMTC_Live_Arrival_Data.csv",
            "text/csv",
            key="download_live_arrival_csv"
        )

        st.info(
            "Interpretation limits: nearest stop is calculated by straight-line distance; "
            "GPS anomaly detection compares distinct feed timestamps; route deviation is "
            "a preliminary comparison with GTFS shape points. Feed errors, stale GPS, "
            "sparse shape points and GPS drift can affect these indicators."
        )


# ============================================================
# EXPERIMENTAL DELAY PREDICTION
# ============================================================

elif page == "Delay Prediction":
    st.header("BMTC Experimental Delay Prediction")
    st.warning(
        "This is an experimental machine-learning module. Its estimates have weak "
        "performance on unseen trip-stop combinations and must not be treated as "
        "actual or guaranteed bus arrival delays."
    )

    if not os.path.exists(MODEL_FILE):
        st.error(f"Trained model file not found: {MODEL_FILE}. Run train_model.py first.")
        st.stop()

    try:
        models = load_delay_models(MODEL_FILE)
    except Exception as exc:
        st.error(f"Unable to load trained models: {exc}")
        st.stop()

    required_models = ["Baseline", "Decision Tree", "Random Forest"]
    missing_models = [name for name in required_models if name not in models]
    if missing_models:
        st.error(f"The model file is missing expected models: {', '.join(missing_models)}")
        st.stop()

    st.success("Experimental model bundle loaded.")
    st.caption("Models available: " + ", ".join(models.keys()))

    route_options = bmtc_routes[["route_id", "route_short_name", "route_long_name"]].drop_duplicates().copy()
    route_options["label"] = (
        route_options["route_short_name"].fillna("Unknown").astype(str)
        + " — " + route_options["route_long_name"].fillna("").astype(str)
    )
    selected_route = st.selectbox(
        "Choose BMTC route",
        route_options["route_id"].tolist(),
        format_func=lambda value: route_options.loc[
            route_options["route_id"] == value, "label"
        ].iloc[0],
        key="prediction_route"
    )

    route_trip_ids = set(
        bmtc_trips.loc[bmtc_trips["route_id"] == selected_route, "trip_id"].astype(str)
    )
    route_stops = bmtc_stop_times[
        bmtc_stop_times["trip_id"].astype(str).isin(route_trip_ids)
    ][["trip_id", "stop_id", "stop_sequence"]].copy()
    route_stops["stop_sequence"] = pd.to_numeric(route_stops["stop_sequence"], errors="coerce")
    available_stops = (
        route_stops.merge(
            bmtc_stops[["stop_id", "stop_name"]],
            on="stop_id", how="left"
        )
        .dropna(subset=["stop_id"])
        .drop_duplicates("stop_id")
        .sort_values("stop_name")
    )

    if available_stops.empty:
        st.warning("No stops are available for the selected route.")
        st.stop()

    selected_stop = st.selectbox(
        "Choose bus stop",
        available_stops["stop_id"].tolist(),
        format_func=lambda value: available_stops.loc[
            available_stops["stop_id"] == value, "stop_name"
        ].iloc[0],
        key="prediction_stop"
    )
    selected_sequence = available_stops.loc[
        available_stops["stop_id"] == selected_stop, "stop_sequence"
    ].min()
    if pd.isna(selected_sequence):
        st.warning("Stop sequence is unavailable for this selection.")
        st.stop()

    col1, col2, col3 = st.columns(3)
    col1.metric("Selected stop", safe_text(
        available_stops.loc[available_stops["stop_id"] == selected_stop, "stop_name"].iloc[0]
    ))
    col2.metric("Stop sequence used", int(selected_sequence))
    with col3:
        arrival_hour = st.selectbox("Expected arrival hour", list(range(24)), index=10, key="prediction_hour")

    now = pd.Timestamp.now()
    day_of_week = now.weekday()
    month = now.month
    st.caption(
        f"Prediction inputs use today's calendar context: weekday {day_of_week}, month {month}. "
        "The hour is selected above."
    )

    st.subheader("Model Validation Context")
    validation_context = pd.DataFrame([
        ["Baseline", "15.298", "20.027", "-0.093"],
        ["Decision Tree", "16.188", "20.650", "-0.162"],
        ["Random Forest", "15.836", "20.153", "-0.107"]
    ], columns=["Model", "MAE (min)", "RMSE (min)", "R²"])
    st.dataframe(validation_context, use_container_width=True, hide_index=True)
    st.caption(
        "Previously recorded strict validation results. Negative R² indicates that "
        "these models did not outperform a simple mean-based baseline on that test split."
    )

    if st.button("Predict Experimental Delay", type="primary", key="run_delay_prediction"):
        input_data = pd.DataFrame([{
            "route_id": selected_route,
            "stop_id": selected_stop,
            "stop_sequence": int(selected_sequence),
            "arrival_hour": int(arrival_hour),
            "day_of_week": int(day_of_week),
            "month": int(month)
        }])

        predictions = {}
        prediction_error = None
        try:
            for model_name in required_models:
                predictions[model_name] = float(models[model_name].predict(input_data)[0])
        except Exception as exc:
            prediction_error = str(exc)

        if prediction_error:
            st.error(f"Prediction failed: {prediction_error}")
        else:
            result_df = pd.DataFrame({
                "Model": list(predictions.keys()),
                "Estimated delay (minutes)": list(predictions.values())
            })
            baseline_value = predictions["Baseline"]
            st.subheader("Prediction Comparison")
            p1, p2, p3 = st.columns(3)
            p1.metric("Baseline estimate", f"{predictions['Baseline']:.2f} min")
            p2.metric("Decision Tree estimate", f"{predictions['Decision Tree']:.2f} min")
            p3.metric("Random Forest estimate", f"{predictions['Random Forest']:.2f} min")

            st.plotly_chart(
                px.bar(
                    result_df,
                    x="Model",
                    y="Estimated delay (minutes)",
                    color="Model",
                    text_auto=".2f",
                    title="Experimental model estimates"
                ),
                use_container_width=True,
                key="prediction_model_comparison"
            )
            st.metric("Baseline estimate (reference)", f"{baseline_value:.2f} minutes")
            if baseline_value > 1:
                st.warning("The baseline model output is positive. This is an experimental model estimate, not a verified late arrival.")
            elif baseline_value < -1:
                st.info("The baseline model output is negative. This is an experimental model estimate, not a verified early arrival.")
            else:
                st.info("The baseline model output is near zero. It does not confirm an on-time arrival.")

            report = result_df.copy()
            report.loc[len(report)] = ["Input route", str(selected_route)]
            st.dataframe(result_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Prediction Report",
                dataframe_csv(result_df),
                "TransitAI_Experimental_Prediction_Report.csv",
                "text/csv",
                key="download_prediction_report"
            )

    with st.expander("Why predictions are experimental", expanded=True):
        st.markdown(
            """
            - The available training data was built from a small number of live snapshots.
            - Strict validation showed weak performance on unseen trip-stop combinations.
            - A negative R² means the model performed worse than a mean-based reference on that validation split.
            - The selected route, stop and time inputs do not guarantee that the corresponding bus is operating.
            - More historical observations and a carefully defined future-delay target are required before practical deployment.
            """
        )


# ============================================================
# PROJECT INFORMATION
# ============================================================

elif page == "Project Information":
    st.header("About TransitAI")
    st.write(
        "TransitAI is a Bengaluru BMTC public-transport analytics prototype. "
        "It combines static GTFS schedules, route geometry, community GTFS-Realtime "
        "feeds and an experimental machine-learning delay module."
    )

    st.subheader("Technology Stack")
    tech = pd.DataFrame([
        ["Python", "Application logic and data processing"],
        ["Streamlit", "Interactive web application"],
        ["Pandas / NumPy", "GTFS processing and calculations"],
        ["Plotly", "Charts and data visualisation"],
        ["Folium", "Interactive route and live vehicle maps"],
        ["Scikit-learn / Joblib", "Experimental ML models"],
        ["GTFS / GTFS-Realtime", "Scheduled and live transit data formats"]
    ], columns=["Technology", "Purpose"])
    st.dataframe(tech, use_container_width=True, hide_index=True)

    st.subheader("Data Sources and Limitations")
    st.markdown(
        """
        **Static network data:** BMTC GTFS files in the project's `Dataset/bmtc_gtfs` folder.

        **Live feeds:** Community-hosted vehicle-position and trip-update endpoints:
        - `maps.reclaim.city/bengaluru/rt/vehicle_positions.json`
        - `maps.reclaim.city/bengaluru/rt/trip_updates.json`

        **Important limitations:**
        - Community feeds may be delayed, incomplete or unavailable.
        - GPS points are displayed as supplied; the application does not correct source GPS errors.
        - Nearest-stop results use straight-line distance and do not confirm a bus serves that stop.
        - Route-deviation detection is approximate and compares GPS to the nearest GTFS shape point.
        - Delay predictions are experimental and not suitable as guaranteed passenger arrival information.
        """
    )

    st.subheader("Project Workflow")
    st.code(
        "BMTC GTFS + Community GTFS-Realtime\n"
        "              ↓\n"
        "       Data processing\n"
        "              ↓\n"
        "  Route / Stop / Live analytics\n"
        "              ↓\n"
        " Experimental ML estimation\n"
        "              ↓\n"
        "       TransitAI dashboard",
        language="text"
    )


# --------------------------- FOOTER --------------------------

st.sidebar.divider()
st.sidebar.caption("TransitAI | Bengaluru BMTC Analytics")
st.sidebar.caption("Academic prototype • Live data depends on third-party feed availability")
