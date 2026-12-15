
import requests
import pandas as pd
import os
import time
from datetime import datetime, timezone

# Feed URLs
VEHICLE_URL = (
    "https://maps.reclaim.city/bengaluru/rt/vehicle_positions.json"
)

TRIP_URL = (
    "https://maps.reclaim.city/bengaluru/rt/trip_updates.json"
)


# Storage folder
DATA_DIR = "Dataset/live_data"
os.makedirs(DATA_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    DATA_DIR,
    "bmtc_live_observations.csv"
)
TRIP_OUTPUT_FILE = os.path.join(
    DATA_DIR,
    "bmtc_trip_updates.csv"
)

def collect_data():

    print("Fetching live BMTC data...")

    try:
        vehicle_response = requests.get(
            VEHICLE_URL,
            timeout=20
        )

        trip_response = requests.get(
            TRIP_URL,
            timeout=20
        )

        vehicle_response.raise_for_status()
        trip_response.raise_for_status()

        vehicle_data = vehicle_response.json()
        trip_data = trip_response.json()

        collected_at = datetime.now(
            timezone.utc
        ).isoformat()

        records = []

        for entity in vehicle_data.get("entity", []):

            vehicle = entity.get("vehicle", {})
            position = vehicle.get("position", {})
            descriptor = vehicle.get("vehicle", {})
            trip = vehicle.get("trip", {})

            latitude = position.get("latitude")
            longitude = position.get("longitude")

            if latitude is None or longitude is None:
                continue

            records.append({
                "collected_at": collected_at,
                "vehicle_id": descriptor.get("id"),
                "route_id": trip.get("routeId"),
                "trip_id": trip.get("tripId"),
                "latitude": latitude,
                "longitude": longitude,
                "bearing": position.get("bearing"),
                "stop_sequence": vehicle.get(
                    "currentStopSequence"
                ),
                "current_status": vehicle.get(
                    "currentStatus"
                ),
                "stop_id": vehicle.get("stopId"),
                "vehicle_timestamp": vehicle.get("timestamp")
            })

        if records:

            new_df = pd.DataFrame(records)

            if os.path.exists(OUTPUT_FILE):
                new_df.to_csv(
                    OUTPUT_FILE,
                    mode="a",
                    header=False,
                    index=False
                )
            else:
                new_df.to_csv(
                    OUTPUT_FILE,
                    index=False
                )

            print(
                f"Collected {len(new_df)} vehicle observations."
            )

        else:
            print("No valid vehicle positions found.")

        print("Collection time:", collected_at)

    except requests.exceptions.RequestException as error:

        print("Feed connection error:", error)


def collect_trip_updates():

    print("Fetching BMTC trip updates...")

    try:
        response = requests.get(TRIP_URL, timeout=20)
        response.raise_for_status()

        trip_data = response.json()

        collected_at = datetime.now(
            timezone.utc
        ).isoformat()

        records = []

        for entity in trip_data.get("entity", []):

            trip_update = entity.get("tripUpdate", {})
            trip = trip_update.get("trip", {})

            for update in trip_update.get("stopTimeUpdate", []):

                arrival = update.get("arrival", {})
                departure = update.get("departure", {})

                records.append({
                    "collected_at": collected_at,
                    "trip_id": trip.get("tripId"),
                    "route_id": trip.get("routeId"),
                    "stop_id": update.get("stopId"),
                    "stop_sequence": update.get("stopSequence"),
                    "arrival_time": arrival.get("time"),
                    "arrival_delay": arrival.get("delay"),
                    "departure_time": departure.get("time"),
                    "departure_delay": departure.get("delay")
                })

        if records:

            new_df = pd.DataFrame(records)

            if os.path.exists(TRIP_OUTPUT_FILE):
                new_df.to_csv(
                    TRIP_OUTPUT_FILE,
                    mode="a",
                    header=False,
                    index=False
                )
            else:
                new_df.to_csv(
                    TRIP_OUTPUT_FILE,
                    index=False
                )

            print(
                f"Collected {len(new_df)} trip-stop updates."
            )

        else:
            print("No trip updates available.")

    except requests.exceptions.RequestException as error:
        print("Trip update connection error:", error)


if __name__ == "__main__":

    print("BMTC Live Data Collector Started")

    collect_data()
    collect_trip_updates()
