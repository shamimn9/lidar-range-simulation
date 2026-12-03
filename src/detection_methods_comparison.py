
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate

# LiDAR simulation parameters
c = 299792458  # Speed of light (m/s)

signal_photons = 500
pulse_sigma = 1.0       # Pulse width parameter (ns)
time_step = 0.1         # Time resolution (ns)
time_axis = np.arange(-10, 10, time_step)

background_levels = [10, 100, 500, 1000, 2000, 5000, 10000]
trials = 300

true_time = 0.0

# Gaussian return pulse
template = np.exp(
    -0.5 * ((time_axis - true_time) / pulse_sigma) ** 2
)
template = template / np.sum(template)

signal_profile = signal_photons * template

# Range conversion: 1 ns round-trip = c/2 * 1 ns
metres_per_ns = c / 2 * 1e-9

results = {
    "Peak detection": [],
    "Centroid": [],
    "Matched filtering": []
}

for background_rate in background_levels:

    errors = {
        "Peak detection": [],
        "Centroid": [],
        "Matched filtering": []
    }

    background_per_bin = background_rate * time_step

    for _ in range(trials):

        # Generate photon counts using Poisson statistics
        expected_counts = signal_profile + background_per_bin
        measured_signal = np.random.poisson(expected_counts)

        # Estimate background from the edges of the time window
        edge_samples = np.concatenate([
            measured_signal[:30],
            measured_signal[-30:]
        ])
        estimated_background = np.mean(edge_samples)

        corrected_signal = np.maximum(
            measured_signal - estimated_background, 0
        )

        # 1. Peak detection
        peak_index = np.argmax(corrected_signal)
        peak_time = time_axis[peak_index]

        # 2. Centroid estimation
        total_signal = np.sum(corrected_signal)

        if total_signal > 0:
            centroid_time = np.sum(
                time_axis * corrected_signal
            ) / total_signal
        else:
            centroid_time = peak_time


        # 3. Matched filtering with a restricted detection gate

        correlation = correlate(
            measured_signal - estimated_background,
            template,
            mode="full"
        )

        correlation_lags = (
            np.arange(len(correlation))
            - (len(template) - 1)
        )

        correlation_times = correlation_lags * time_step

        # Search only within the expected arrival-time window
        gate = np.abs(correlation_times - true_time) <= 5.0

        gated_correlation = correlation[gate]
        gated_times = correlation_times[gate]

        matched_time = gated_times[
            np.argmax(gated_correlation)
        ]


        # Calculate range errors
        errors["Peak detection"].append(
            (peak_time - true_time) * metres_per_ns
        )

        errors["Centroid"].append(
            (centroid_time - true_time) * metres_per_ns
        )

        errors["Matched filtering"].append(
            (matched_time - true_time) * metres_per_ns
        )

    for method in results:
        rmse = np.sqrt(np.mean(np.array(errors[method]) ** 2))
        results[method].append(rmse)

# Plot comparison
plt.figure(figsize=(10, 6))

for method, values in results.items():
    plt.plot(
        background_levels,
        values,
        marker="o",
        linewidth=2,
        label=method
    )

plt.xscale("log")
plt.xlabel("Background photon rate (photons/ns)")
plt.ylabel("Range RMSE (m)")
plt.title("Comparison of LiDAR Range Estimation Methods")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/detection_methods_comparison.png", dpi=300)
plt.show()

# Print results
print("\nLiDAR Range Estimation Method Comparison")
print("----------------------------------------")

for method, values in results.items():
    print(f"\n{method}")
    for background, rmse in zip(background_levels, values):
        print(
            f"Background: {background:7.1f} photons/ns"
            f" | RMSE: {rmse:.5f} m"
        )
