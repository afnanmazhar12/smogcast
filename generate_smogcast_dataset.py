import csv
import json
import math
import os
import random

# Simulation grid and output configuration
ROWS = 64
COLS = 64
HOURS = 48
SEED = 42
OUTPUT_DIR = "SmogCast_Dataset"

random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def gaussian(x, y, center_x, center_y, spread):
    dist_sq = (x - center_x) ** 2 + (y - center_y) ** 2
    return math.exp(-dist_sq / (2.0 * spread ** 2))


def generate_initial_conditions():
    initial_file = os.path.join(OUTPUT_DIR, "initial_conditions.csv")
    hotspots = [
        (15, 18, 90, 7),
        (45, 20, 75, 9),
        (30, 48, 110, 8),
        (52, 50, 65, 6),
    ]

    with open(initial_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["row", "col", "pm25_ug_m3"])

        for i in range(ROWS):
            for j in range(COLS):
                pm25 = 35.0
                pm25 += 8.0 * math.sin(i / 10.0)
                pm25 += 6.0 * math.cos(j / 12.0)

                for hx, hy, intensity, spread in hotspots:
                    pm25 += intensity * gaussian(i, j, hx, hy, spread)

                pm25 += random.uniform(-2.0, 2.0)
                pm25 = max(5.0, pm25)
                writer.writerow([i, j, round(pm25, 3)])


def generate_hourly_forcing():
    forcing_file = os.path.join(OUTPUT_DIR, "hourly_forcing.csv")

    with open(forcing_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "hour",
            "row",
            "col",
            "emission_ug_m3_h",
            "wind_u_m_s",
            "wind_v_m_s",
            "temperature_c",
            "relative_humidity_pct",
        ])

        for hour in range(HOURS):
            temperature = 27.0 + 7.0 * math.sin(2.0 * math.pi * (hour - 8) / 24.0)
            humidity = 60.0 - 15.0 * math.sin(2.0 * math.pi * (hour - 8) / 24.0)
            traffic_factor = (
                0.5
                + 0.8 * math.exp(-((hour - 8) ** 2) / 12.0)
                + 0.9 * math.exp(-((hour - 18) ** 2) / 15.0)
            )

            for i in range(ROWS):
                for j in range(COLS):
                    emission = 2.0
                    emission += 8.0 * gaussian(i, j, 15, 18, 8)
                    emission += 7.0 * gaussian(i, j, 45, 20, 10)
                    emission += 9.0 * gaussian(i, j, 30, 48, 9)
                    emission *= traffic_factor
                    emission += random.uniform(0.0, 0.5)

                    wind_u = 2.5 + 0.5 * math.sin(hour / 6.0) + random.uniform(-0.2, 0.2)
                    wind_v = 1.0 + 0.4 * math.cos(hour / 8.0) + random.uniform(-0.2, 0.2)
                    wind_u += 0.2 * math.sin(i / 10.0)
                    wind_v += 0.2 * math.cos(j / 10.0)

                    writer.writerow([
                        hour,
                        i,
                        j,
                        round(emission, 3),
                        round(wind_u, 3),
                        round(wind_v, 3),
                        round(temperature, 2),
                        round(humidity, 2),
                    ])


def write_metadata():
    metadata = {
        "project": "SmogCast",
        "dataset_type": "Synthetic",
        "location_reference": "Lahore-inspired grid",
        "rows": ROWS,
        "columns": COLS,
        "simulation_hours": HOURS,
        "time_step_hours": 1,
        "random_seed": SEED,
        "initial_conditions": {
            "file": "initial_conditions.csv",
            "variable": "PM2.5",
            "unit": "micrograms_per_cubic_meter",
        },
        "hourly_inputs": {
            "file": "hourly_forcing.csv",
            "emission_unit": "micrograms_per_cubic_meter_per_hour",
            "wind_unit": "meters_per_second",
            "temperature_unit": "degrees_Celsius",
            "humidity_unit": "percent",
        },
    }

    metadata_file = os.path.join(OUTPUT_DIR, "metadata.json")
    with open(metadata_file, "w") as f:
        json.dump(metadata, f, indent=4)


if __name__ == "__main__":
    generate_initial_conditions()
    generate_hourly_forcing()
    write_metadata()
    print(f"Generated SmogCast dataset ({ROWS}x{COLS}, {HOURS}h) in '{OUTPUT_DIR}/'")
