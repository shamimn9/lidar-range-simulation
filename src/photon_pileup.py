
import numpy as np
import matplotlib.pyplot as plt

# ==========================================
# PHOTON-COUNTING LiDAR: PILE-UP SIMULATION
# ==========================================

rng = np.random.default_rng(42)

# System parameters
c = 299792458                    # Speed of light (m/s)
time_step = 0.1                  # Time-bin width (ns)
time_axis = np.arange(0, 200, time_step)

true_return_time = 100.0         # Target return time (ns)
pulse_sigma = 2.0                # Gaussian pulse standard deviation (ns)

number_of_laser_shots = 20000
background_rate = 0.002          # Background photons per ns

signal_levels = [0.05, 0.1, 0.2, 0.5, 1, 2, 5]

# Gaussian signal photon distribution
signal_shape = np.exp(
    -0.5 * ((time_axis - true_return_time) / pulse_sigma) ** 2
)

signal_shape = signal_shape / np.sum(signal_shape)

# Expected background photons in each time bin
background_per_bin = background_rate * time_step

# Convert time error to range error
metres_per_ns = c * 1e-9 / 2

pileup_bias = []
ideal_bias = []

# Save histograms for comparison
histograms = {}

for signal_photons_per_shot in signal_levels:

    # Expected photon counts in each bin per laser shot
    expected_signal = signal_photons_per_shot * signal_shape

    expected_counts = (
        expected_signal + background_per_bin
    )

    # Accumulate all photons: ideal multi-hit detector
    ideal_histogram = np.zeros(len(time_axis))

    # First detected photon per shot: single-hit detector
    first_photon_histogram = np.zeros(len(time_axis))

    detected_shots = 0

    for _ in range(number_of_laser_shots):

        photon_counts = rng.poisson(expected_counts)

        # Ideal detector records all photons
        ideal_histogram += photon_counts

        # Single-hit detector records only the first photon
        occupied_bins = np.flatnonzero(photon_counts > 0)

        if len(occupied_bins) > 0:
            first_bin = occupied_bins[0]
            first_photon_histogram[first_bin] += 1
            detected_shots += 1

    # Calculate signal peak positions
    ideal_peak_time = time_axis[np.argmax(ideal_histogram)]

    first_peak_time = time_axis[
        np.argmax(first_photon_histogram)
    ]

    # Calculate range biases
    ideal_range_bias = (
        ideal_peak_time - true_return_time
    ) * metres_per_ns

    first_range_bias = (
        first_peak_time - true_return_time
    ) * metres_per_ns

    ideal_bias.append(ideal_range_bias)
    pileup_bias.append(first_range_bias)

    histograms[signal_photons_per_shot] = (
        ideal_histogram,
        first_photon_histogram
    )

    print(f"\nSignal photons per shot: {signal_photons_per_shot}")
    print(f"Detected shots: {detected_shots}")
    print(f"Ideal peak time: {ideal_peak_time:.2f} ns")
    print(f"First-photon peak time: {first_peak_time:.2f} ns")
    print(f"Ideal range bias: {ideal_range_bias:.4f} m")
    print(f"Pile-up range bias: {first_range_bias:.4f} m")

# ==========================================
# PLOT 1: LOW SIGNAL LEVEL
# ==========================================

low_level = signal_levels[0]

ideal_low, first_low = histograms[low_level]

plt.figure(figsize=(10, 5))

plt.plot(
    time_axis,
    ideal_low,
    label="Ideal multi-hit detector"
)

plt.plot(
    time_axis,
    first_low,
    label="Single-hit detector"
)

plt.axvline(
    true_return_time,
    color="red",
    linestyle="--",
    label="True return time"
)

plt.xlabel("Time (ns)")
plt.ylabel("Detected photon counts")
plt.title(f"Photon Arrival Histogram: {low_level} Signal Photons/Shot")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/arrival_photon_hist.png", dpi=300)
plt.show()

# ==========================================
# PLOT 2: HIGH SIGNAL LEVEL
# ==========================================

high_level = signal_levels[-1]

ideal_high, first_high = histograms[high_level]

plt.figure(figsize=(10, 5))

plt.plot(
    time_axis,
    ideal_high,
    label="Ideal multi-hit detector"
)

plt.plot(
    time_axis,
    first_high,
    label="Single-hit detector"
)

plt.axvline(
    true_return_time,
    color="red",
    linestyle="--",
    label="True return time"
)

plt.xlabel("Time (ns)")
plt.ylabel("Detected photon counts")
plt.title(f"Photon Arrival Histogram: {high_level} Signal Photons/Shot")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("results/photon_arrival_hist.png", dpi=300)
plt.show()

# ==========================================
# PLOT 3: RANGE BIAS VS SIGNAL INTENSITY
# ==========================================

plt.figure(figsize=(9, 5))

plt.plot(
    signal_levels,
    ideal_bias,
    marker="o",
    label="Ideal multi-hit detector"
)

plt.plot(
    signal_levels,
    pileup_bias,
    marker="s",
    label="Single-hit detector"
)

plt.axhline(0, color="black", linestyle="--")

plt.xlabel("Signal photons per laser shot")
plt.ylabel("Range bias (m)")
plt.title("Effect of Photon Pile-Up on LiDAR Range")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/photon_pileup_range.png", dpi=300)
plt.show()
