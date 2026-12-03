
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
# 2. Photon and detector parameters
# ==========================================

signal_photons = 500
pulse_width_ns = 2.0
detector_jitter_ns = 0.15

background_levels = [
    10, 100, 500, 1000, 2000, 5000, 10000
]

number_of_trials = 500
acceptable_error_ns = 0.5

# Effective pulse width
effective_sigma = np.sqrt(
    pulse_width_ns**2 + detector_jitter_ns**2
)

# ==========================================
# 3. Gaussian matched-filter template
# ==========================================

template_time = np.arange(-8, 8 + bin_width, bin_width)

template = np.exp(
    -0.5 * (template_time / effective_sigma)**2
)

template /= np.sum(template)

# ==========================================
# 4. Monte Carlo detection analysis
# ==========================================

detection_probabilities = []
successful_errors = []

for background_rate in background_levels:

    successful = 0
    errors = []

    for trial in range(number_of_trials):

        # Generate signal photons
        n_signal = np.random.poisson(signal_photons)

        signal_times = np.random.normal(
            true_time_ns,
            pulse_width_ns,
            n_signal
        )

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

        # Combine detected photons
        detected_photons = np.concatenate([
            signal_times,
            background_times
        ])

        # Generate histogram
        counts, _ = np.histogram(
            detected_photons,
            bins=bins
        )

        # Matched filtering
        filtered_signal = np.convolve(
            counts,
            template,
            mode="same"
        )

        # Find detected return
        peak_index = np.argmax(filtered_signal)

        detected_time_ns = bin_centres[peak_index]

        time_error = detected_time_ns - true_time_ns

        errors.append(time_error)

        if abs(time_error) <= acceptable_error_ns:
            successful += 1

    # Detection probability
    probability = successful / number_of_trials

    detection_probabilities.append(probability)

    successful_errors.append(
        np.array(errors)
    )

# ==========================================
# 5. Display results
# ==========================================

print("\nLiDAR DETECTION PROBABILITY")
print("--------------------------------")

print(
    f"{'Background/ns':<18}"
    f"{'Detection probability':<24}"
)

for rate, probability in zip(
    background_levels,
    detection_probabilities
):

    print(
        f"{rate:<18.1f}"
        f"{probability * 100:.2f}%"
    )

# ==========================================
# 6. Plot detection probability
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(
    background_levels,
    np.array(detection_probabilities) * 100,
    marker="o",
    linewidth=2
)

plt.xscale("log")
plt.ylim(-5, 105)

plt.xlabel("Background photon rate (photons/ns)")
plt.ylabel("Detection probability (%)")

plt.title("LiDAR Detection Probability vs Background Light")

plt.grid(True, which="both", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/detection_probability.png",
    dpi=300
)

plt.show()
