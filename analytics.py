# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest

# ------------------- Step 1: Load / Merge Data -------------------

# Load baseline CSV
baseline_df = pd.read_csv("household_energy_2026.csv")
baseline_df["Date"] = pd.to_datetime(baseline_df["Date"])
baseline_df = baseline_df.sort_values("Date")
baseline_df = baseline_df.rename(columns={'Date': 'date', 'Total_kWh': 'Total'})

# Load daily app data (from Firebase, for example)
# Make sure you already pulled data into a CSV or JSON
# Here we assume a CSV snapshot
try:
    df_daily = pd.read_csv("daily_energy_app_data.csv")
    df_daily["date"] = pd.to_datetime(df_daily["date"])
except FileNotFoundError:
    df_daily = pd.DataFrame(columns=["date","Heating","Cooling","Lighting","Kitchen","Entertainment","Cleaning","Total"])

# Ensure all expected columns exist
expected_columns = ["date","Heating","Cooling","Lighting","Kitchen","Entertainment","Cleaning","Total"]
for col in expected_columns:
    if col not in df_daily.columns:
        df_daily[col] = 0

# Keep only expected columns
df_daily = df_daily[expected_columns]
baseline_df = baseline_df[expected_columns]

# Merge new data with baseline (avoid duplicates)
baseline_df = baseline_df[~baseline_df["date"].isin(df_daily["date"])]
df_final = pd.concat([baseline_df, df_daily], ignore_index=True)
df_final = df_final.sort_values("date").reset_index(drop=True)

# ------------------- Step 2: Calculate Metrics -------------------

df = df_final.copy()
df['date'] = pd.to_datetime(df['date'])

APPLIANCE_COLUMNS = ["Heating","Cooling","Lighting","Kitchen","Entertainment","Cleaning"]

# Daily totals
df["Total_kWh"] = df[APPLIANCE_COLUMNS].sum(axis=1)
daily_totals_json = df[["date"] + APPLIANCE_COLUMNS + ["Total_kWh"]].copy()
daily_totals_json["date"] = daily_totals_json["date"].dt.strftime('%Y-%m-%d')
daily_totals_json = daily_totals_json.to_dict(orient="records")

# Daily metrics
daily_metrics = {
    "average_total_kwh": df["Total_kWh"].mean(),
    "max_total_kwh": df["Total_kWh"].max(),
    "min_total_kwh": df["Total_kWh"].min(),
    "peak_day": df.loc[df["Total_kWh"].idxmax(), "date"].strftime('%Y-%m-%d'),
    "off_peak_day": df.loc[df["Total_kWh"].idxmin(), "date"].strftime('%Y-%m-%d'),
}

# Category metrics
category_metrics = {}
for col in APPLIANCE_COLUMNS:
    category_metrics[col] = {
        "total_kwh": df[col].sum(),
        "average_kwh": df[col].mean(),
        "percentage_of_total": df[col].sum() / df["Total_kWh"].sum() * 100
    }

# Weekly metrics
df_weekly = df.set_index('date').resample('W').sum()
weekly_metrics = {
    "average_weekly_total": df_weekly["Total_kWh"].mean(),
    "max_weekly_total": df_weekly["Total_kWh"].max(),
    "min_weekly_total": df_weekly["Total_kWh"].min(),
}

# Monthly metrics
df_monthly = df.set_index('date').resample('M').sum()
monthly_metrics = {
    "average_monthly_total": df_monthly["Total_kWh"].mean(),
    "max_monthly_total": df_monthly["Total_kWh"].max(),
    "min_monthly_total": df_monthly["Total_kWh"].min(),
}

# ------------------- Step 3: Anomaly Detection -------------------
X = df[APPLIANCE_COLUMNS]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

iso = IsolationForest(contamination=0.02, random_state=42)
iso.fit(X_scaled)
df['anomaly'] = iso.predict(X_scaled)

anomalies = df[df['anomaly'] == -1].copy()
anomalies["date"] = anomalies["date"].dt.strftime('%Y-%m-%d')
anomalies_json = anomalies.to_dict(orient="records")

# ------------------- Step 4: Day-Type Analysis / Optimization -------------------
df['Day_Type_Label'] = df['date'].dt.weekday.apply(lambda x: 'Weekend' if x>=5 else 'Weekday')
avg_usage = df.groupby('Day_Type_Label')[APPLIANCE_COLUMNS].mean()

optimization_suggestions = []
for category in APPLIANCE_COLUMNS:
    weekday_avg = avg_usage.loc['Weekday', category]
    weekend_avg = avg_usage.loc['Weekend', category]
    if weekday_avg > weekend_avg * 1.2:
        optimization_suggestions.append(
            f"{category}: Usage spikes on weekdays. Consider running during weekends or off-peak hours."
        )
    elif weekend_avg > weekday_avg * 1.2:
        optimization_suggestions.append(
            f"{category}: Usage spikes on weekends. Consider spreading it across weekdays."
        )
    else:
        optimization_suggestions.append(
            f"{category}: Usage is stable, no major adjustments needed."
        )

# ------------------- Step 5: Compile JSON -------------------
insights = {
    "daily_totals": daily_totals_json,
    "daily_metrics": daily_metrics,
    "category_metrics": category_metrics,
    "weekly_metrics": weekly_metrics,
    "monthly_metrics": monthly_metrics,
    "anomalies": anomalies_json,
    "optimization_suggestions": optimization_suggestions
}

with open("energy_insights.json", "w") as f:
    json.dump(insights, f, indent=4)

print("✅ Energy insights JSON generated successfully!")