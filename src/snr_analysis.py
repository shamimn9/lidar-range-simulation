
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# 1. LiDAR parameters
# ==========================================

np.random.seed(42)

c = 299792458
true_distance = 100.0

true_time_ns = (2 * true_distance / c) * 1e9

time_start = 620.0
time_end = 710.0
bin_width = 0.25

bins = np.arange(
    time_start,
    time_end + bin_width,
    bin_width
)

bin_centres = (bins[:-1] + bins[1:]) / 2

# ==========================================
# 2. Photon detector parameters
# ==========================================

signal_photons = 5000
pulse_width_ns = 2.0
detector_jitter_ns = 0.15

background_levels = [
    0.1, 1, 5, 10, 25, 50, 100, 200, 400
]

number_of_trials = 100

# ==========================================
# 3. Monte Carlo simulation
# ==========================================

results = []

for background_rate in background_levels:

    estimated_distances = []

    for trial in range(number_of_trials):

        # Generate signal photons
        n_signal = np.random.poisson(signal_photons)

        signal_times = np.random.normal(
            true_time_ns,
            pulse_width_ns,
            n_signal
        )

        # Add detector timing jitter
        signal_times += np.random.normal(
            0,
            detector_jitter_ns,
            n_signal
        )

        # Generate background photons
        expected_background = (
            background_rate * (time_end - time_start)
        )

        n_background = np.random.poisson(
            expected_background
        )

        background_times = np.random.uniform(
            time_start,
            time_end,
            n_background
        )

        # Combine photons
        detected_photons = np.concatenate([
            signal_times,
            background_times
        ])

        # Create arrival-time histogram
        counts, _ = np.histogram(
            detected_photons,
            bins=bins
        )

        # Peak detection
        peak_index = np.argmax(counts)
        detected_time = bin_centres[peak_index]

        # Convert time to distance
        estimated_distance = (
            c * detected_time * 1e-9
        ) / 2

        estimated_distances.append(estimated_distance)

    # Calculate performance
    estimated_distances = np.array(estimated_distances)

    errors = estimated_distances - true_distance

    bias = np.mean(errors)
    precision = np.std(errors)
    rmse = np.sqrt(np.mean(errors ** 2))

    results.append([
        background_rate,
        bias,
        precision,
        rmse
    ])

# ==========================================
# 4. Print results
# ==========================================

print("\nLiDAR BACKGROUND NOISE ANALYSIS")
print("--------------------------------")

print(
    f"{'Background/ns':<18}"
    f"{'Bias (m)':<15}"
    f"{'Precision (m)':<18}"
    f"{'RMSE (m)':<15}"
)

for result in results:

    print(
        f"{result[0]:<18.1f}"
        f"{result[1]:<15.5f}"
        f"{result[2]:<18.5f}"
        f"{result[3]:<15.5f}"
    )

# ==========================================
# 5. Plot RMSE versus background rate
# ==========================================

background = [r[0] for r in results]
rmse_values = [r[3] for r in results]

plt.figure(figsize=(10, 6))

plt.plot(
    background,
    rmse_values,
    marker="o",
    linewidth=2
)

plt.xscale("log")

plt.xlabel("Background photon rate (photons/ns)")
plt.ylabel("Range RMSE (m)")

plt.title("LiDAR Range Error vs Background Photon Rate")

plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()

plt.savefig("results/background_noise_analysis.png", dpi=300)

plt.show()
