import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# STEP 1: CREATE CLIMATE DATA
# -----------------------------
np.random.seed(42)

dates = pd.date_range(start="2010-01-01", periods=300)

data = pd.DataFrame({
    "date": dates,
    "temperature": np.random.normal(30, 2, 300),  # avg temp
    "rainfall": np.random.normal(100, 20, 300)   # rainfall mm
})

# Add trend (climate change simulation)
data["temperature"] += np.linspace(0, 3, 300)

# -----------------------------
# STEP 2: PREPROCESSING
# -----------------------------
data["date"] = pd.to_datetime(data["date"])
data = data.sort_values("date")

# -----------------------------
# STEP 3: TREND ANALYSIS
# -----------------------------
data["temp_rolling"] = data["temperature"].rolling(10).mean()

# -----------------------------
# STEP 4: ANOMALY DETECTION
# -----------------------------
mean_temp = data["temperature"].mean()
std_temp = data["temperature"].std()

data["anomaly"] = data["temperature"] > (mean_temp + 2 * std_temp)

# -----------------------------
# STEP 5: OUTPUT
# -----------------------------
print("\n🌍 Climate Data Summary:")
print(data.describe())

print("\n⚠️ Anomalies Found:")
print(data[data["anomaly"] == True][["date", "temperature"]])

# -----------------------------
# STEP 6: GRAPH
# -----------------------------
plt.figure(figsize=(10,5))
plt.plot(data["date"], data["temperature"], label="Temperature")
plt.plot(data["date"], data["temp_rolling"], color="red", label="Trend")

# highlight anomalies
plt.scatter(data["date"][data["anomaly"]],
            data["temperature"][data["anomaly"]],
            color="black", label="Anomaly")

plt.legend()
plt.title("Climate Trend Analysis")
plt.xlabel("Date")
plt.ylabel("Temperature")
plt.show()