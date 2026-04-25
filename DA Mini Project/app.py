"""
Environmental Pollution Analytics — Flask Backend
================================================
Data Source : Open-Meteo Air Quality API (no API key required)
             https://air-quality-api.open-meteo.com

Analysis    : Descriptive Stats  (EX 3A — pandas df.describe())
              Correlation Matrix  (EX 3B — df.corr())
              Hotspot Detection   (sorted PM2.5 ranking)
              Visualisation data  (EX 6   — bar/correlation charts)

Run:  pip install flask flask-cors pandas numpy requests
      python app.py
      Open  http://127.0.0.1:5000
"""

import json
import math
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from flask import Flask, jsonify, render_template
from flask_cors import CORS

# ─────────────────────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ── City coordinates (lat, lon) ──────────────────────────────────────────────
CITIES = {
    "Chennai":   {"lat": 13.0827, "lon": 80.2707},
    "Delhi":     {"lat": 28.6139, "lon": 77.2090},
    "Mumbai":    {"lat": 19.0760, "lon": 72.8777},
    "Bangalore": {"lat": 12.9716, "lon": 77.5946},
}

# WHO 24-hour guidelines (µg/m³)
WHO_LIMITS = {"pm2_5": 15, "pm10": 45, "no2": 25}

# AQI breakpoints for PM2.5
AQI_BP = [
    (0.0,  12.0,   0,  50,  "Good",                    "#22c55e"),
    (12.1, 35.4,  51, 100,  "Moderate",                "#eab308"),
    (35.5, 55.4, 101, 150,  "Unhealthy (Sensitive)",   "#f97316"),
    (55.5,150.4, 151, 200,  "Unhealthy",               "#ef4444"),
    (150.5,250.4,201, 300,  "Very Unhealthy",          "#a855f7"),
    (250.5,999.9,301, 500,  "Hazardous",               "#be123c"),
]


# ── Helpers ──────────────────────────────────────────────────────────────────

def calc_aqi(pm25: float):
    """Return (aqi_int, category_str, hex_color)."""
    if pm25 is None or math.isnan(pm25):
        return None, "Unknown", "#6b7280"
    for c_lo, c_hi, i_lo, i_hi, cat, color in AQI_BP:
        if c_lo <= pm25 <= c_hi:
            aqi = round(((i_hi - i_lo) / (c_hi - c_lo)) * (pm25 - c_lo) + i_lo)
            return aqi, cat, color
    return 500, "Hazardous", "#be123c"


def safe_mean(values: list):
    """Mean ignoring None/NaN."""
    v = [x for x in values if x is not None and not math.isnan(x)]
    return round(sum(v) / len(v), 2) if v else None


# ── Live data fetch ──────────────────────────────────────────────────────────

def fetch_city(name: str, lat: float, lon: float) -> dict:
    """
    Fetch latest hourly PM2.5, PM10, NO2 for a city from Open-Meteo
    Air Quality API.  Returns a dict with averaged recent values.
    Falls back to realistic static values if network is unavailable.
    """
    # ── Realistic fallback values (based on typical annual averages) ──────────
    FALLBACK = {
        "Chennai":   {"pm2_5": 38.4, "pm10": 72.1, "no2": 28.6},
        "Delhi":     {"pm2_5": 94.7, "pm10": 183.2, "no2": 58.3},
        "Mumbai":    {"pm2_5": 54.2, "pm10": 104.8, "no2": 44.1},
        "Bangalore": {"pm2_5": 31.6, "pm10": 60.3,  "no2": 24.7},
    }

    url = "https://air-quality-api.open-meteo.com/v1/air-quality"
    params = {
        "latitude":  lat,
        "longitude": lon,
        "hourly":    "pm2_5,pm10,nitrogen_dioxide",
        "timezone":  "Asia/Kolkata",
        "past_days": 1,
        "forecast_days": 0,
    }

    try:
        resp = requests.get(url, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        hourly = data.get("hourly", {})
        times  = hourly.get("time", [])
        pm25_series = hourly.get("pm2_5", [])
        pm10_series = hourly.get("pm10", [])
        no2_series  = hourly.get("nitrogen_dioxide", [])

        # Use the last 6 non-null readings as a stable average
        def last_valid(series, n=6):
            vals = [v for v in series if v is not None]
            return vals[-n:] if len(vals) >= n else vals

        pm25_vals = last_valid(pm25_series)
        pm10_vals = last_valid(pm10_series)
        no2_vals  = last_valid(no2_series)

        pm25 = safe_mean(pm25_vals)
        pm10 = safe_mean(pm10_vals)
        no2  = safe_mean(no2_vals)

        # If API returned all nulls fall back
        if pm25 is None:
            raise ValueError("All-null API response")

        source = "live"

    except Exception as exc:
        # Graceful fallback — log and use static data
        print(f"  [WARN] {name}: API unavailable ({exc}). Using fallback data.")
        fb   = FALLBACK.get(name, {"pm2_5": 50, "pm10": 90, "no2": 35})
        pm25 = fb["pm2_5"]
        pm10 = fb["pm10"]
        no2  = fb["no2"]
        source = "fallback"

    aqi, aqi_cat, aqi_color = calc_aqi(pm25)

    return {
        "city":      name,
        "lat":       lat,
        "lon":       lon,
        "pm2_5":     pm25,
        "pm10":      pm10,
        "no2":       no2,
        "aqi":       aqi,
        "aqi_cat":   aqi_cat,
        "aqi_color": aqi_color,
        "source":    source,
        "fetched_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }


def get_all_cities() -> list[dict]:
    """Fetch data for all four cities and return as list."""
    rows = []
    for name, coords in CITIES.items():
        row = fetch_city(name, coords["lat"], coords["lon"])
        rows.append(row)
    return rows


# ── DataFrame analysis helpers ───────────────────────────────────────────────

def build_df(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)[["city", "pm2_5", "pm10", "no2"]]
    df.set_index("city", inplace=True)
    return df


def descriptive_stats(df: pd.DataFrame) -> dict:
    """
    EX 3A — Descriptive analytics using pandas.
    Returns df.describe() + WHO exceedance flags.
    """
    desc = df.describe().round(2)

    stats = {}
    for col in df.columns:
        stats[col] = {
            "count":  int(desc.loc["count", col]),
            "mean":   round(float(desc.loc["mean",  col]), 2),
            "std":    round(float(desc.loc["std",   col]), 2),
            "min":    round(float(desc.loc["min",   col]), 2),
            "q25":    round(float(desc.loc["25%",   col]), 2),
            "median": round(float(desc.loc["50%",   col]), 2),
            "q75":    round(float(desc.loc["75%",   col]), 2),
            "max":    round(float(desc.loc["max",   col]), 2),
            "who_limit":   WHO_LIMITS.get(col),
            "who_exceeded": bool(float(desc.loc["mean", col]) > WHO_LIMITS.get(col, 9e9)),
        }
    return stats


def correlation_matrix(df: pd.DataFrame) -> dict:
    """
    EX 3B — Diagnostic analytics: df.corr() between PM2.5, PM10, NO2.
    """
    corr = df.corr(numeric_only=True).round(3)
    return corr.to_dict()


def detect_hotspots(rows: list[dict]) -> list[dict]:
    """Sort cities by PM2.5 descending; annotate WHO violations."""
    sorted_rows = sorted(rows, key=lambda x: x.get("pm2_5") or 0, reverse=True)
    hotspots = []
    for rank, row in enumerate(sorted_rows, 1):
        violations = []
        for pol, limit in WHO_LIMITS.items():
            val = row.get(pol)
            if val and val > limit:
                violations.append({
                    "pollutant": pol.upper().replace("_", "."),
                    "value":     round(val, 1),
                    "limit":     limit,
                    "times_over": round(val / limit, 2),
                })
        hotspots.append({**row, "rank": rank, "violations": violations})
    return hotspots


# ── Flask routes ──────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/data")
def api_data():
    """Return raw live (or fallback) readings for all four cities."""
    try:
        rows = get_all_cities()
        return jsonify({"status": "ok", "data": rows})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/api/stats")
def api_stats():
    """
    EX 3A — Descriptive statistics (mean, std, min, max, quartiles).
    Uses pandas df.describe() under the hood.
    """
    try:
        rows = get_all_cities()
        df   = build_df(rows)
        stats = descriptive_stats(df)

        # Also expose per-city values for the frontend table
        city_values = {}
        for row in rows:
            city_values[row["city"]] = {
                "pm2_5": row["pm2_5"],
                "pm10":  row["pm10"],
                "no2":   row["no2"],
                "aqi":   row["aqi"],
                "aqi_cat": row["aqi_cat"],
                "aqi_color": row["aqi_color"],
                "source": row["source"],
            }

        return jsonify({
            "status": "ok",
            "descriptive": stats,
            "city_values": city_values,
            "fetched_at": rows[0]["fetched_at"] if rows else "—",
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/api/correlation")
def api_correlation():
    """
    EX 3B — Correlation matrix: df.corr() across PM2.5, PM10, NO2.
    Also returns pair-wise strength labels.
    """
    try:
        rows = get_all_cities()
        df   = build_df(rows)
        corr = correlation_matrix(df)

        # Build flat pair list with strength labels
        pairs = []
        cols = list(corr.keys())
        for i, c1 in enumerate(cols):
            for c2 in cols[i+1:]:
                r = corr[c1][c2]
                abs_r = abs(r)
                if abs_r >= 0.9:   strength = "Very Strong"
                elif abs_r >= 0.7: strength = "Strong"
                elif abs_r >= 0.5: strength = "Moderate"
                elif abs_r >= 0.3: strength = "Weak"
                else:              strength = "Negligible"
                direction = "Positive" if r >= 0 else "Negative"
                pairs.append({
                    "pair":      f"{c1.upper()} ↔ {c2.upper()}",
                    "r":         round(r, 3),
                    "strength":  strength,
                    "direction": direction,
                })

        return jsonify({"status": "ok", "matrix": corr, "pairs": pairs})
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


@app.route("/api/hotspots")
def api_hotspots():
    """
    Hotspot detection — city with highest PM2.5 ranked first.
    Flags WHO 24-hour guideline violations.
    """
    try:
        rows     = get_all_cities()
        hotspots = detect_hotspots(rows)
        return jsonify({
            "status":   "ok",
            "hotspots": hotspots,
            "most_polluted": hotspots[0]["city"] if hotspots else None,
            "who_limits":    WHO_LIMITS,
        })
    except Exception as exc:
        return jsonify({"status": "error", "message": str(exc)}), 500


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n══════════════════════════════════════════════════")
    print("  Environmental Pollution Analytics")
    print("  http://127.0.0.1:5000")
    print("══════════════════════════════════════════════════\n")
    app.run(debug=True, host="0.0.0.0", port=5000)