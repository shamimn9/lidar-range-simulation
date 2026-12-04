
"""
LiDAR Photon-Counting Simulation
--------------------------------
Detection probability versus background photon rate.

Model:
- Poisson-distributed signal photon count
- Gaussian photon arrival-time distribution
- Gaussian detector timing jitter
- Homogeneous Poisson background process
- Histogram-based photon detection
- Gaussian matched filtering
- Background-only threshold calibration
- Monte Carlo estimation of Pd, Pfa and range-valid probability

Important:
The pulse_width_ns parameter represents Gaussian standard deviation,
not FWHM.

The model assumes an ideal photon-counting detector without dead time,
pile-up, afterpulsing or PDE losses.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. PHYSICAL AND LIDAR PARAMETERS
# ============================================================

C = 299792458.0                  # Speed of light (m/s)

TRUE_DISTANCE_M = 100.0

TRUE_TIME_NS = (
    2.0 * TRUE_DISTANCE_M / C
) * 1e9

TIME_START_NS = 620.0
TIME_END_NS = 710.0

BIN_WIDTH_NS = 0.25

BINS = np.arange(
    TIME_START_NS,
    TIME_END_NS + BIN_WIDTH_NS,
    BIN_WIDTH_NS
)

BIN_CENTRES_NS = (
    BINS[:-1] + BINS[1:]
) / 2.0


# ============================================================
# 3. SIGNAL AND DETECTOR PARAMETERS
# ============================================================

SIGNAL_PHOTONS = 500

PULSE_WIDTH_NS = 2.0
DETECTOR_JITTER_NS = 0.15

# Both values are Gaussian standard deviations.

EFFECTIVE_SIGMA_NS = np.sqrt(
    PULSE_WIDTH_NS**2
    + DETECTOR_JITTER_NS**2
)

BACKGROUND_LEVELS = [
    10, 100, 500, 1000, 2000, 5000, 10000
]

ACCEPTABLE_ERROR_NS = 0.5

NUMBER_OF_TRIALS = 1000

THRESHOLD_CALIBRATION_TRIALS = 5000
FALSE_ALARM_VALIDATION_TRIALS = 1000

TARGET_FALSE_ALARM_PROBABILITY = 0.01

RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# 4. MATCHED FILTER TEMPLATE
# ============================================================

template_time_ns = np.arange(
    -8.0,
    8.0 + BIN_WIDTH_NS,
    BIN_WIDTH_NS
)

template = np.exp(
    -0.5 * (
        template_time_ns / EFFECTIVE_SIGMA_NS
    )**2
)

# Normalize template.

template /= np.sum(template)


# ============================================================
# 5. BACKGROUND PHOTON GENERATION
# ============================================================

def generate_background_counts(background_rate):
    """
    Generate histogrammed background photon counts.

    Parameters
    ----------
    background_rate : float
        Background photon rate in photons/ns.

    Returns
    -------
    numpy.ndarray
        Background photon counts per time bin.

    Assumption
    ----------
    Homogeneous Poisson background process.
    """

    expected_counts_per_bin = (
        background_rate * BIN_WIDTH_NS
    )

    return rng.poisson(
        expected_counts_per_bin,
        size=len(BIN_CENTRES_NS)
    )


# ============================================================
# 6. SIGNAL PHOTON GENERATION
# ============================================================

def generate_signal_counts():
    """
    Generate signal photons with Gaussian arrival-time
    distribution and detector timing jitter.

    Returns
    -------
    numpy.ndarray
        Signal photon histogram.
    """

    number_of_signal_photons = rng.poisson(
        SIGNAL_PHOTONS
    )

    signal_arrival_times = rng.normal(
        loc=TRUE_TIME_NS,
        scale=PULSE_WIDTH_NS,
        size=number_of_signal_photons
    )

    detector_jitter = rng.normal(
        loc=0.0,
        scale=DETECTOR_JITTER_NS,
        size=number_of_signal_photons
    )

    measured_arrival_times = (
        signal_arrival_times + detector_jitter
    )

    signal_counts, _ = np.histogram(
        measured_arrival_times,
        bins=BINS
    )

    return signal_counts


# ============================================================
# 7. MATCHED FILTER
# ============================================================

def apply_matched_filter(photon_counts):
    """
    Apply Gaussian matched filtering to photon histogram.

    Returns
    -------
    numpy.ndarray
        Filtered photon signal.
    """

    return np.convolve(
        photon_counts,
        template,
        mode="same"
    )


# ============================================================
# 8. DETECTION THRESHOLD CALIBRATION
# ============================================================

def calculate_detection_threshold(background_rate):
    """
    Estimate detection threshold using background-only trials.

    The threshold is based on the distribution of maximum
    matched-filter outputs over the complete acquisition window.

    This controls the false-alarm probability per acquisition
    window, rather than per individual time bin.
    """

    maximum_noise_responses = []

    for _ in range(THRESHOLD_CALIBRATION_TRIALS):

        background_counts = generate_background_counts(
            background_rate
        )

        filtered_background = apply_matched_filter(
            background_counts
        )

        maximum_noise_responses.append(
            np.max(filtered_background)
        )

    threshold = np.quantile(
        maximum_noise_responses,
        1.0 - TARGET_FALSE_ALARM_PROBABILITY,
        method="higher"
    )

    return threshold


# ============================================================
# 9. FALSE-ALARM VALIDATION
# ============================================================

def validate_false_alarm_probability(
    background_rate,
    detection_threshold
):
    """
    Independently validate the calibrated threshold
    using background-only Monte Carlo trials.
    """

    false_alarms = 0

    for _ in range(FALSE_ALARM_VALIDATION_TRIALS):

        background_counts = generate_background_counts(
            background_rate
        )

        filtered_background = apply_matched_filter(
            background_counts
        )

        if np.max(filtered_background) > detection_threshold:
            false_alarms += 1

    return (
        false_alarms / FALSE_ALARM_VALIDATION_TRIALS
    )


# ============================================================
# 10. MONTE CARLO DETECTION ANALYSIS
# ============================================================

detection_probabilities = []
range_valid_probabilities = []
false_alarm_probabilities = []

range_biases = []
range_rmses = []

detection_thresholds = []

print("\nLIDAR PHOTON-COUNTING DETECTION ANALYSIS")
print("=" * 90)

print(
    f"True range: {TRUE_DISTANCE_M:.2f} m"
)

print(
    f"True round-trip time: {TRUE_TIME_NS:.4f} ns"
)

print(
    f"Effective timing sigma: {EFFECTIVE_SIGMA_NS:.4f} ns"
)

print(
    f"Target false-alarm probability: "
    f"{TARGET_FALSE_ALARM_PROBABILITY * 100:.2f}%"
)

print("=" * 90)


for background_rate in BACKGROUND_LEVELS:

    # --------------------------------------------------------
    # A. Calibrate threshold
    # --------------------------------------------------------

    threshold = calculate_detection_threshold(
        background_rate
    )

    detection_thresholds.append(threshold)

    # --------------------------------------------------------
    # B. Validate false-alarm probability
    # --------------------------------------------------------

    false_alarm_probability = (
        validate_false_alarm_probability(
            background_rate,
            threshold
        )
    )

    false_alarm_probabilities.append(
        false_alarm_probability
    )

    # --------------------------------------------------------
    # C. Signal detection trials
    # --------------------------------------------------------

    detected_count = 0
    range_valid_count = 0

    detected_range_errors = []

    for _ in range(NUMBER_OF_TRIALS):

        signal_counts = generate_signal_counts()

        background_counts = generate_background_counts(
            background_rate
        )

        total_counts = (
            signal_counts + background_counts
        )

        filtered_signal = apply_matched_filter(
            total_counts
        )

        peak_index = np.argmax(filtered_signal)

        peak_value = filtered_signal[peak_index]

        detected_time_ns = BIN_CENTRES_NS[peak_index]

        time_error_ns = (
            detected_time_ns - TRUE_TIME_NS
        )

        # ----------------------------------------------------
        # D. Apply detection threshold
        # ----------------------------------------------------

        if peak_value > threshold:

            detected_count += 1

            detected_range_errors.append(
                time_error_ns
            )

            # ------------------------------------------------
            # E. Evaluate range validity
            # ------------------------------------------------

            if abs(time_error_ns) <= ACCEPTABLE_ERROR_NS:

                range_valid_count += 1

    # --------------------------------------------------------
    # F. Calculate performance metrics
    # --------------------------------------------------------

    detection_probability = (
        detected_count / NUMBER_OF_TRIALS
    )

    range_valid_probability = (
        range_valid_count / NUMBER_OF_TRIALS
    )

    detection_probabilities.append(
        detection_probability
    )

    range_valid_probabilities.append(
        range_valid_probability
    )

    if detected_range_errors:

        errors = np.asarray(detected_range_errors)

        range_bias = np.mean(errors)

        range_rmse = np.sqrt(
            np.mean(errors**2)
        )

    else:

        range_bias = np.nan
        range_rmse = np.nan

    range_biases.append(range_bias)
    range_rmses.append(range_rmse)


# ============================================================
# 11. DISPLAY RESULTS
# ============================================================

print("\nRESULTS")
print("-" * 115)

print(
    f"{'Background':>12}"
    f"{'Threshold':>14}"
    f"{'Pd (%)':>12}"
    f"{'Pfa (%)':>12}"
    f"{'Range valid (%)':>18}"
    f"{'RMSE (ns)':>14}"
)

print("-" * 115)

for i, background_rate in enumerate(BACKGROUND_LEVELS):

    print(
        f"{background_rate:>12.1f}"
        f"{detection_thresholds[i]:>14.3f}"
        f"{detection_probabilities[i] * 100:>12.2f}"
        f"{false_alarm_probabilities[i] * 100:>12.2f}"
        f"{range_valid_probabilities[i] * 100:>18.2f}"
        f"{range_rmses[i]:>14.4f}"
    )

print("-" * 115)


# ============================================================
# 12. PLOT DETECTION PERFORMANCE
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    BACKGROUND_LEVELS,
    np.array(detection_probabilities) * 100,
    marker="o",
    linewidth=2,
    label="Detection probability"
)

plt.plot(
    BACKGROUND_LEVELS,
    np.array(range_valid_probabilities) * 100,
    marker="s",
    linewidth=2,
    linestyle="--",
    label="Range-valid probability"
)

plt.xscale("log")

plt.ylim(-5, 105)

plt.xlabel(
    "Background photon rate (photons/ns)"
)

plt.ylabel(
    "Probability (%)"
)

plt.title(
    "LiDAR Detection Probability vs Background Photon Rate"
)

plt.legend()

plt.grid(
    True,
    which="both",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "detection_probability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 13. PLOT FALSE-ALARM PROBABILITY
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    BACKGROUND_LEVELS,
    np.array(false_alarm_probabilities) * 100,
    marker="o",
    linewidth=2,
    label="Measured false-alarm probability"
)

plt.axhline(
    TARGET_FALSE_ALARM_PROBABILITY * 100,
    linestyle="--",
    label="Target false-alarm probability"
)

plt.xscale("log")

plt.xlabel(
    "Background photon rate (photons/ns)"
)

plt.ylabel(
    "False-alarm probability (%)"
)

plt.title(
    "False-Alarm Probability vs Background Photon Rate"
)

plt.legend()

plt.grid(
    True,
    which="both",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "false_alarm_probability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 14. PLOT RANGE ACCURACY
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    BACKGROUND_LEVELS,
    range_rmses,
    marker="o",
    linewidth=2,
    label="Range estimation RMSE"
)

plt.xlabel(
    "Background photon rate (photons/ns)"
)

plt.ylabel(
    "Range timing RMSE (ns)"
)

plt.title(
    "Range Estimation Accuracy vs Background Photon Rate"
)

plt.xscale("log")

plt.legend()

plt.grid(
    True,
    which="both",
    alpha=0.3
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "detection_range_rmse.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSimulation completed successfully.")

print(f"Results saved in: {RESULTS_DIR}")
