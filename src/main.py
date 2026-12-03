
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# PULSED LiDAR SIMULATION - MILESTONE 3
# Automatic distance estimation
# ==========================================

# Physical parameters
c = 299792458
target_distance = 100.0

# Laser pulse parameters
pulse_width = 10e-9
time_step = 0.2e-9

# Calculate theoretical round-trip time
true_time_of_flight = (2 * target_distance) / c

# Generate time axis
time = np.arange(
    true_time_of_flight - 40e-9,
    true_time_of_flight + 40e-9,
    time_step
)

# Generate Gaussian return pulse
sigma = pulse_width / 2.355

ideal_signal = np.exp(
    -((time - true_time_of_flight) ** 2) /
    (2 * sigma ** 2)
)

# Add detector noise
np.random.seed(42)
noise_level = 0.03
noise = np.random.normal(0, noise_level, len(time))

measured_signal = ideal_signal + noise

# ==========================================
# AUTOMATIC PEAK DETECTION
# ==========================================

peak_index = np.argmax(measured_signal)

measured_time_of_flight = time[peak_index]

# Calculate estimated target distance
estimated_distance = (
    c * measured_time_of_flight
) / 2

# Calculate measurement error
distance_error = estimated_distance - target_distance

# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\nPULSED LiDAR RANGE ESTIMATION")
print("--------------------------------")
print(f"True distance:       {target_distance:.3f} m")
print(f"Estimated distance:  {estimated_distance:.3f} m")
print(f"Distance error:      {distance_error:.3f} m")
print(f"True TOF:            {true_time_of_flight * 1e9:.3f} ns")
print(f"Measured TOF:        {measured_time_of_flight * 1e9:.3f} ns")

# ==========================================
# PLOT RESULTS
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    time * 1e9,
    measured_signal,
    label="Measured signal"
)

plt.plot(
    time * 1e9,
    ideal_signal,
    "--",
    label="Ideal signal"
)

plt.axvline(
    measured_time_of_flight * 1e9,
    color="red",
    linestyle=":",
    label="Detected peak"
)

plt.xlabel("Time (ns)")
plt.ylabel("Signal amplitude")
plt.title("LiDAR Automatic Range Estimation")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("results/estimation_lidar.png", dpi=300)
plt.show()
