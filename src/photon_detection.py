
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. LiDAR system parameters
# ==========================================

speed_of_light = 299792458  # m/s

true_distance = 100.0       # metres
true_time = (2 * true_distance) / speed_of_light
true_time_ns = true_time * 1e9

# Measurement time window
time_start = 620.0
time_end = 710.0

# ==========================================
# 2. Photon detection parameters
# ==========================================

signal_photons_expected = 5000
background_photons_per_ns = 2.0

pulse_width_ns = 2.0
detector_jitter_ns = 0.15

# Reproducible random simulation
np.random.seed(42)

# ==========================================
# 3. Generate signal photons
# ==========================================

number_signal = np.random.poisson(signal_photons_expected)

signal_arrivals = np.random.normal(
    loc=true_time_ns,
    scale=pulse_width_ns,
    size=number_signal
)

# Add detector timing jitter
signal_arrivals += np.random.normal(
    loc=0,
    scale=detector_jitter_ns,
    size=number_signal
)

# ==========================================
# 4. Generate background photons
# ==========================================

measurement_window = time_end - time_start

background_expected = (
    background_photons_per_ns * measurement_window
)

number_background = np.random.poisson(background_expected)

background_arrivals = np.random.uniform(
    low=time_start,
    high=time_end,
    size=number_background
)

# ==========================================
# 5. Combine detected photons
# ==========================================

all_photons = np.concatenate([
    signal_arrivals,
    background_arrivals
])

# Keep photons inside the measurement window
all_photons = all_photons[
    (all_photons >= time_start) &
    (all_photons <= time_end)
]

# ==========================================
# 6. Create photon arrival histogram
# ==========================================

bin_width = 0.25

bins = np.arange(
    time_start,
    time_end + bin_width,
    bin_width
)

counts, edges = np.histogram(
    all_photons,
    bins=bins
)

bin_centres = (edges[:-1] + edges[1:]) / 2

# Detect the return peak
peak_index = np.argmax(counts)
detected_time_ns = bin_centres[peak_index]

# Convert detected time into distance
estimated_distance = (
    speed_of_light * detected_time_ns * 1e-9
) / 2

# ==========================================
# 7. Display results
# ==========================================

print("PHOTON-COUNTING LiDAR SIMULATION")
print("--------------------------------")
print(f"True distance: {true_distance:.4f} m")
print(f"True return time: {true_time_ns:.3f} ns")
print()
print(f"Signal photons generated: {number_signal}")
print(f"Background photons generated: {number_background}")
print(f"Total detected photons: {len(all_photons)}")
print()
print(f"Detected peak time: {detected_time_ns:.3f} ns")
print(f"Estimated distance: {estimated_distance:.4f} m")
print(f"Range error: {estimated_distance - true_distance:+.4f} m")

# ==========================================
# 8. Plot photon arrival histogram
# ==========================================

plt.figure(figsize=(12, 6))

plt.bar(
    bin_centres,
    counts,
    width=bin_width,
    alpha=0.75,
    label="Detected photons"
)

plt.axvline(
    true_time_ns,
    color="green",
    linestyle="--",
    label="True return time"
)

plt.axvline(
    detected_time_ns,
    color="red",
    linestyle=":",
    label="Detected peak"
)

plt.title("Photon-Counting LiDAR: Photon Arrival Histogram")
plt.xlabel("Photon arrival time (ns)")
plt.ylabel("Photon counts per time bin")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/photon_arrival_histogram.png", dpi=300)
plt.show()
