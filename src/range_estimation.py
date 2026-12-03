
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# Physical parameters
c = 299792458
target_distance = 100.0

pulse_width = 10e-9
time_step = 0.2e-9

true_tof = 2 * target_distance / c
sigma = pulse_width / 2.355

# Time axis
time = np.arange(
    true_tof - 40e-9,
    true_tof + 40e-9,
    time_step
)

# Gaussian signal
ideal_signal = np.exp(
    -((time - true_tof) ** 2) / (2 * sigma ** 2)
)

# Add noise
np.random.seed(42)
noise_level = 0.03
measured_signal = ideal_signal + np.random.normal(
    0, noise_level, len(time)
)

# Method 1: Peak detection
peak_index = np.argmax(measured_signal)
tof_peak = time[peak_index]

# Method 2: Weighted centroid
baseline_corrected = np.maximum(measured_signal, 0)
centroid_weights = baseline_corrected

tof_centroid = np.sum(
    time * centroid_weights
) / np.sum(centroid_weights)

# Method 3: Gaussian curve fitting
def gaussian(t, amplitude, centre, width, offset):
    return (
        amplitude * np.exp(
            -((t - centre) ** 2) / (2 * width ** 2)
        ) + offset
    )

initial_guess = [1.0, true_tof, sigma, 0.0]

parameters, _ = curve_fit(
    gaussian,
    time,
    measured_signal,
    p0=initial_guess,
    maxfev=10000
)

tof_gaussian = parameters[1]

# Convert TOF to distance
def calculate_distance(tof):
    return c * tof / 2

methods = {
    "Peak detection": tof_peak,
    "Centroid": tof_centroid,
    "Gaussian fitting": tof_gaussian
}

print("\nLiDAR RANGE ESTIMATION COMPARISON")
print("----------------------------------")
print(f"True distance: {target_distance:.4f} m\n")

for method, tof in methods.items():
    distance = calculate_distance(tof)
    error = distance - target_distance

    print(f"{method}:")
    print(f"  Estimated distance: {distance:.4f} m")
    print(f"  Error: {error:+.4f} m\n")

# Plot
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

plt.plot(
    time * 1e9,
    gaussian(time, *parameters),
    label="Gaussian fitted signal"
)

plt.axvline(
    tof_peak * 1e9,
    color="red",
    linestyle=":",
    label="Peak detection"
)

plt.axvline(
    tof_centroid * 1e9,
    color="green",
    linestyle=":",
    label="Centroid"
)

plt.axvline(
    tof_gaussian * 1e9,
    color="purple",
    linestyle=":",
    label="Gaussian fit"
)

plt.xlabel("Time (ns)")
plt.ylabel("Signal amplitude")
plt.title("Comparison of LiDAR Range Estimation Methods")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("results/comparison_range_estimation.png", dpi=300)
plt.show()
