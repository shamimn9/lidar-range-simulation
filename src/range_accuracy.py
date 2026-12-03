
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ==========================================
# LiDAR RANGE ACCURACY AND REPEATABILITY
# ==========================================

# System parameters
c = 299792458
target_distance = 100.0

pulse_width = 10e-9
time_step = 0.2e-9
noise_level = 0.03

number_of_measurements = 1000

# True round-trip time
true_tof = 2 * target_distance / c
sigma = pulse_width / 2.355

# Time axis
time = np.arange(
    true_tof - 40e-9,
    true_tof + 40e-9,
    time_step
)

# Ideal Gaussian pulse
ideal_signal = np.exp(
    -((time - true_tof) ** 2) / (2 * sigma ** 2)
)

# Gaussian model
def gaussian(t, amplitude, centre, width, offset):
    return (
        amplitude * np.exp(
            -((t - centre) ** 2) / (2 * width ** 2)
        ) + offset
    )

# Store estimated distances
peak_distances = []
centroid_distances = []
gaussian_distances = []

rng = np.random.default_rng(42)

# ==========================================
# REPEATED MEASUREMENTS
# ==========================================

for i in range(number_of_measurements):

    noise = rng.normal(
        0,
        noise_level,
        len(time)
    )

    measured_signal = ideal_signal + noise

    # Method 1: Peak detection
    peak_index = np.argmax(measured_signal)
    peak_tof = time[peak_index]

    # Method 2: Centroid
    weights = np.maximum(measured_signal, 0)

    centroid_tof = (
        np.sum(time * weights) / np.sum(weights)
    )

    # Method 3: Gaussian fitting
    try:
        parameters, _ = curve_fit(
            gaussian,
            time,
            measured_signal,
            p0=[1.0, true_tof, sigma, 0.0],
            bounds=(
                [0.1, true_tof - 20e-9, 1e-9, -0.2],
                [2.0, true_tof + 20e-9, 20e-9, 0.2]
            ),
            maxfev=5000
        )

        gaussian_tof = parameters[1]

    except RuntimeError:
        continue

    # Convert time of flight into distance
    peak_distances.append(c * peak_tof / 2)
    centroid_distances.append(c * centroid_tof / 2)
    gaussian_distances.append(c * gaussian_tof / 2)

# ==========================================
# STATISTICAL ANALYSIS
# ==========================================

methods = {
    "Peak detection": np.array(peak_distances),
    "Centroid": np.array(centroid_distances),
    "Gaussian fitting": np.array(gaussian_distances)
}

print("\nLiDAR MEASUREMENT PERFORMANCE")
print("--------------------------------")

print(f"Target distance: {target_distance:.4f} m")
print(f"Successful measurements: {len(gaussian_distances)}")

for name, distances in methods.items():

    errors = distances - target_distance

    bias = np.mean(errors)
    precision = np.std(distances, ddof=1)
    rmse = np.sqrt(np.mean(errors ** 2))

    print(f"\n{name}")
    print(f"Bias:      {bias:.4f} m")
    print(f"Precision: {precision:.4f} m")
    print(f"RMSE:      {rmse:.4f} m")

# ==========================================
# VISUALISATION
# ==========================================

plt.figure(figsize=(10, 5))

for name, distances in methods.items():
    plt.hist(
        distances,
        bins=35,
        alpha=0.5,
        label=name
    )

plt.axvline(
    target_distance,
    color="black",
    linestyle="--",
    label="True distance"
)

plt.xlabel("Estimated distance (m)")
plt.ylabel("Number of measurements")
plt.title("LiDAR Range Measurement Repeatability")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.savefig("results/lidar_range_repeatability.png", dpi=300)
plt.show()
