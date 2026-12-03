
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
import os

# ============================================================
# LiDAR PHOTON PILE-UP CORRECTION
# ============================================================

np.random.seed(42)

C = 299792458.0
TRUE_DISTANCE = 100.0
TRUE_TIME_NS = (2 * TRUE_DISTANCE / C) * 1e9

# Simulation parameters
SIGNAL_LEVELS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5]
BACKGROUND_RATE = 0.05
N_SHOTS = 10000

# Laser return pulse
PULSE_FWHM_NS = 1.0
SIGMA_NS = PULSE_FWHM_NS / 2.355

# Receiver detection gate
GATE_START = TRUE_TIME_NS - 5 * SIGMA_NS
GATE_END = TRUE_TIME_NS + 5 * SIGMA_NS

# Histogram time bins
BIN_WIDTH_NS = 0.1

BIN_EDGES = np.arange(
    GATE_START,
    GATE_END + BIN_WIDTH_NS,
    BIN_WIDTH_NS
)

BIN_CENTRES = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2

# Gaussian smoothing strength
SMOOTHING_SIGMA = 1.0

os.makedirs("results", exist_ok=True)


# ============================================================
# GENERATE PHOTONS FOR ONE LASER SHOT
# ============================================================

def generate_photons(signal_level):

    # Generate signal photons
    n_signal = np.random.poisson(signal_level)

    signal_times = np.random.normal(
        TRUE_TIME_NS,
        SIGMA_NS,
        n_signal
    )

    # Generate background photons
    gate_duration = GATE_END - GATE_START

    n_background = np.random.poisson(
        BACKGROUND_RATE * gate_duration
    )

    background_times = np.random.uniform(
        GATE_START,
        GATE_END,
        n_background
    )

    photons = np.concatenate([
        signal_times,
        background_times
    ])

    # Apply receiver detection gate
    photons = photons[
        (photons >= GATE_START) &
        (photons <= GATE_END)
    ]

    return np.sort(photons)


# ============================================================
# PILE-UP CORRECTION
# ============================================================

def correct_pileup(observed_histogram, n_shots):

    corrected_histogram = np.zeros_like(
        observed_histogram,
        dtype=float
    )

    detected_before = 0

    for i, observed_count in enumerate(observed_histogram):

        remaining_shots = n_shots - detected_before

        if remaining_shots <= 0:
            break

        probability = observed_count / remaining_shots

        probability = np.clip(
            probability,
            0.0,
            1.0 - 1e-12
        )

        corrected_photons = (
            -n_shots * np.log(1.0 - probability)
        )

        corrected_histogram[i] = corrected_photons

        detected_before += observed_count

    return corrected_histogram


# ============================================================
# RANGE ESTIMATION
# ============================================================

def estimate_range(histogram):

    total = np.sum(histogram)

    if total <= 0:
        return np.nan

    estimated_time_ns = np.sum(
        BIN_CENTRES * histogram
    ) / total

    estimated_distance = (
        C * estimated_time_ns * 1e-9 / 2
    )

    return estimated_distance


# ============================================================
# MONTE CARLO SIMULATION
# ============================================================

results = {
    "multi_hit": [],
    "single_hit": [],
    "corrected_raw": [],
    "corrected_smooth": []
}

histograms_at_max_signal = {}

for signal_level in SIGNAL_LEVELS:

    print(
        f"\nSimulating {signal_level} signal photons per shot..."
    )

    all_photons = []
    first_photons = []

    for shot in range(N_SHOTS):

        photons = generate_photons(signal_level)

        # Ideal multi-hit detector
        all_photons.extend(photons)

        # Single-hit detector
        if len(photons) > 0:
            first_photons.append(photons[0])

    # Generate histograms
    multi_hist, _ = np.histogram(
        all_photons,
        bins=BIN_EDGES
    )

    single_hist, _ = np.histogram(
        first_photons,
        bins=BIN_EDGES
    )

    # Apply pile-up correction
    corrected_raw = correct_pileup(
        single_hist,
        N_SHOTS
    )

    # Apply Gaussian smoothing
    corrected_smooth = gaussian_filter1d(
        corrected_raw,
        sigma=SMOOTHING_SIGMA
    )

    # Estimate ranges
    multi_range = estimate_range(multi_hist)
    single_range = estimate_range(single_hist)
    corrected_raw_range = estimate_range(corrected_raw)
    corrected_smooth_range = estimate_range(corrected_smooth)

    # Calculate errors
    results["multi_hit"].append(
        multi_range - TRUE_DISTANCE
    )

    results["single_hit"].append(
        single_range - TRUE_DISTANCE
    )

    results["corrected_raw"].append(
        corrected_raw_range - TRUE_DISTANCE
    )

    results["corrected_smooth"].append(
        corrected_smooth_range - TRUE_DISTANCE
    )

    print(f"Multi-hit range:             {multi_range:.5f} m")
    print(f"Single-hit range:            {single_range:.5f} m")
    print(f"Corrected unsmoothed range:  {corrected_raw_range:.5f} m")
    print(f"Corrected smoothed range:    {corrected_smooth_range:.5f} m")

    # Save final histograms
    if signal_level == max(SIGNAL_LEVELS):

        histograms_at_max_signal = {
            "multi": multi_hist,
            "single": single_hist,
            "corrected_raw": corrected_raw,
            "corrected_smooth": corrected_smooth
        }


# ============================================================
# CALCULATE BIAS AND RMSE
# ============================================================

print("\nRANGE PERFORMANCE SUMMARY")
print("=" * 75)

print(
    f"{'Method':<28}"
    f"{'Bias (m)':<18}"
    f"{'RMSE (m)':<18}"
)

for method, errors in results.items():

    errors = np.array(errors, dtype=float)

    bias = np.mean(errors)
    rmse = np.sqrt(np.mean(errors ** 2))

    print(
        f"{method:<28}"
        f"{bias:<18.6f}"
        f"{rmse:<18.6f}"
    )


# ============================================================
# PLOT 1: RANGE BIAS COMPARISON
# ============================================================

plt.figure(figsize=(10, 6))

plt.semilogx(
    SIGNAL_LEVELS,
    results["multi_hit"],
    "o-",
    label="Ideal multi-hit"
)

plt.semilogx(
    SIGNAL_LEVELS,
    results["single_hit"],
    "s-",
    label="Single-hit without correction"
)

plt.semilogx(
    SIGNAL_LEVELS,
    results["corrected_raw"],
    "^-",
    label="Corrected without smoothing"
)

plt.semilogx(
    SIGNAL_LEVELS,
    results["corrected_smooth"],
    "d-",
    label="Corrected with smoothing"
)

plt.axhline(0, color="black", linestyle="--")

plt.xlabel("Signal photons per laser shot")
plt.ylabel("Range bias (m)")
plt.title("LiDAR Range Bias: Pile-Up Correction Comparison")

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/pileup_correction_bias_comparison.png",
    dpi=300
)

plt.show()


# ============================================================
# PLOT 2: RANGE RMSE COMPARISON
# ============================================================

plt.figure(figsize=(10, 6))

for method, label in [
    ("multi_hit", "Ideal multi-hit"),
    ("single_hit", "Single-hit without correction"),
    ("corrected_raw", "Corrected without smoothing"),
    ("corrected_smooth", "Corrected with smoothing")
]:

    errors = np.array(results[method])

    rmse = np.sqrt(errors ** 2)

    plt.semilogx(
        SIGNAL_LEVELS,
        rmse,
        marker="o",
        label=label
    )

plt.xlabel("Signal photons per laser shot")
plt.ylabel("Absolute range error (m)")
plt.title("LiDAR Range Error Comparison")

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/pileup_correction_error_comparison.png",
    dpi=300
)

plt.show()


# ============================================================
# PLOT 3: PHOTON HISTOGRAM COMPARISON
# ============================================================

plt.figure(figsize=(11, 6))

plt.plot(
    BIN_CENTRES,
    histograms_at_max_signal["multi"],
    label="Ideal multi-hit"
)

plt.plot(
    BIN_CENTRES,
    histograms_at_max_signal["single"],
    label="Single-hit"
)

plt.plot(
    BIN_CENTRES,
    histograms_at_max_signal["corrected_raw"],
    label="Corrected without smoothing"
)

plt.plot(
    BIN_CENTRES,
    histograms_at_max_signal["corrected_smooth"],
    label="Corrected with smoothing",
    linewidth=2
)

plt.axvline(
    TRUE_TIME_NS,
    color="red",
    linestyle="--",
    label="True return time"
)

plt.xlabel("Photon arrival time (ns)")
plt.ylabel("Photon counts / estimated counts")

plt.title("Pile-Up Correction at 5 Signal Photons per Shot")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/pileup_correction_histogram_comparison.png",
    dpi=300
)

plt.show()


print("\nSimulation completed successfully.")
print(f"True target distance: {TRUE_DISTANCE:.3f} m")
print(f"True return time: {TRUE_TIME_NS:.3f} ns")
print(f"Smoothing sigma: {SMOOTHING_SIGMA}")
