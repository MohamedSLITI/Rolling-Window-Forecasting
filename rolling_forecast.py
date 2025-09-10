import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
import imageio
import os

# --- Generate synthetic time series ---
np.random.seed(42)
time = np.arange(100)
data = 10 + 0.5 * time + np.sin(0.2 * time) + np.random.normal(0, 1, size=len(time))

# Parameters
window_size = 50
forecast_horizon = 1
gif_frames = []

# Create a temporary folder for frames
os.makedirs("frames", exist_ok=True)

for i in range(window_size, len(data) - forecast_horizon + 1):
    train = data[i - window_size:i]

    # Fit ARIMA model
    model = ARIMA(train, order=(2, 0, 0))
    model_fit = model.fit()

    # Forecast next step
    forecast = model_fit.forecast(forecast_horizon)

    # --- Plot ---
    plt.figure(figsize=(8, 4))
    plt.plot(time[:i], data[:i], label='Observed', color='blue')
    plt.plot(time[i:i + forecast_horizon], forecast, 'ro', label='Forecast')
    plt.xlim(0, len(data))
    plt.ylim(data.min() - 1, data.max() + 1)
    plt.title(f'Rolling Window Forecasting (Step {i})')
    plt.legend()

    # Save frame
    filename = f"frames/frame_{i}.png"
    plt.savefig(filename)
    plt.close()
    gif_frames.append(filename)

# --- Create GIF ---
with imageio.get_writer('rolling_forecast.gif', mode='I', duration=0.3) as writer:
    for frame in gif_frames:
        image = imageio.imread(frame)
        writer.append_data(image)

# Cleanup frames
for frame in gif_frames:
    os.remove(frame)
os.rmdir("frames")

print("GIF saved as rolling_forecast.gif")
