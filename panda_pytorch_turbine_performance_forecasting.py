# ============================================
# Dynamic Turbine Ecosystem Forecasting
# Pandas + PyTorch (RPi5-friendly)
# ============================================

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")  # headless-safe for RPi
import matplotlib.pyplot as plt
from datetime import datetime
import os

# -----------------------------
# Config
# -----------------------------
NUM_SAMPLES = 1500
SEQ_LEN = 15  # use longer past window
FEATURES = ["flow_velocity","wave_height","tidal_level","RPM","temp","wind_speed"]
SAVE_DIR = "turbine_dynamic_results"
os.makedirs(SAVE_DIR, exist_ok=True)
LR = 0.001
EPOCHS = 50

# -----------------------------
# 1. Simulate dynamic ecosystem sensor data
# -----------------------------
np.random.seed(42)
time_index = pd.date_range(start="2025-01-01", periods=NUM_SAMPLES, freq="T")

# Simulated dynamic environment
flow_velocity = 2 + np.sin(np.linspace(0, 25, NUM_SAMPLES)) + np.random.randn(NUM_SAMPLES)*0.3
wave_height = 1 + 0.5*np.sin(np.linspace(0, 15, NUM_SAMPLES)) + np.random.randn(NUM_SAMPLES)*0.2
tidal_level = 1.5 + 0.3*np.sin(np.linspace(0, 8, NUM_SAMPLES))
RPM = 100 + flow_velocity*12 + np.random.randn(NUM_SAMPLES)*3
temp = 15 + np.sin(np.linspace(0, 50, NUM_SAMPLES))*2 + np.random.randn(NUM_SAMPLES)*0.5
wind_speed = 3 + np.sin(np.linspace(0, 20, NUM_SAMPLES)) + np.random.randn(NUM_SAMPLES)*0.2

# Power output depends dynamically on all factors
power_output = (
    0.4*RPM +
    2*flow_velocity +
    1.5*wave_height -
    0.2*temp +
    0.3*wind_speed +
    np.random.randn(NUM_SAMPLES)*2
)

# Create DataFrame
df = pd.DataFrame({
    "timestamp": time_index,
    "flow_velocity": flow_velocity,
    "wave_height": wave_height,
    "tidal_level": tidal_level,
    "RPM": RPM,
    "temp": temp,
    "wind_speed": wind_speed,
    "power_output": power_output
})

# -----------------------------
# 2. Prepare sequences for LSTM
# -----------------------------
X_seq, y_seq = [], []
features_array = df[FEATURES].values
target_array = df["power_output"].values

for i in range(NUM_SAMPLES - SEQ_LEN):
    X_seq.append(features_array[i:i+SEQ_LEN])
    y_seq.append(target_array[i+SEQ_LEN])

X_seq = torch.tensor(np.array(X_seq), dtype=torch.float32)
y_seq = torch.tensor(np.array(y_seq), dtype=torch.float32).unsqueeze(1)

# -----------------------------
# 3. Define LSTM Model
# -----------------------------
class TurbineDynamicLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.fc(h[-1])

model = TurbineDynamicLSTM(input_size=len(FEATURES))
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# -----------------------------
# 4. Training loop
# -----------------------------
loss_history = []
for epoch in range(EPOCHS):
    optimizer.zero_grad()
    out = model(X_seq)
    loss = criterion(out, y_seq)
    loss.backward()
    optimizer.step()
    loss_history.append(loss.item())
    if epoch % 5 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {loss.item():.4f}")

# Save training loss figure
plt.figure()
plt.plot(loss_history, marker='o')
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.title("Dynamic Turbine Training Loss")
plt.grid(True)
plt.savefig(os.path.join(SAVE_DIR,"training_loss.png"))
plt.close()

# -----------------------------
# 5. Forecasting & Visualization
# -----------------------------
model.eval()
with torch.no_grad():
    predictions = model(X_seq).numpy().flatten()

df_forecast = df.iloc[SEQ_LEN:].copy()
df_forecast["predicted_power"] = predictions

# Plot actual vs predicted
plt.figure(figsize=(10,5))
plt.plot(df_forecast["timestamp"], df_forecast["power_output"], label="Actual Power")
plt.plot(df_forecast["timestamp"], df_forecast["predicted_power"], label="Predicted Power")
plt.xlabel("Time")
plt.ylabel("Power Output")
plt.title("Dynamic Turbine Power Forecast")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(SAVE_DIR,"power_forecast.png"))
plt.close()

# -----------------------------
# 6. Save CSV
# -----------------------------
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
csv_file = os.path.join(SAVE_DIR, f"turbine_dynamic_forecast_{timestamp}.csv")
df_forecast.to_csv(csv_file, index=False)

print("\nResults saved in:", SAVE_DIR)
print(" - training_loss.png")
print(" - power_forecast.png")
print(" - CSV file:", csv_file)
