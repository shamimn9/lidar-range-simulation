
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# ============================================================
# 1. SIMULATION PARAMETERS
# ============================================================

C = 299792458  # Speed of light (m/s)

TRUE_DISTANCE = 100.0  # Target distance in metres
TRUE_TIME_NS = (2 * TRUE_DISTANCE / C) * 1e9

SIGNAL_LEVELS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5]

BACKGROUND_RATE = 0.05  # Background photons per ns

N_SHOTS = 10000
N_REPEATS = 100

PULSE_FWHM_NS = 1.0
SIGMA_NS = PULSE_FWHM_NS / 2.355

GATE_START_NS = TRUE_TIME_NS - 5 * SIGMA_NS
GATE_END_NS = TRUE_TIME_NS + 5 * SIGMA_NS
GATE_WIDTH_NS = GATE_END_NS - GATE_START_NS

BIN_WIDTH_NS = 0.1
BIN_EDGES = np.arange(
    GATE_START_NS,
    GATE_END_NS + BIN_WIDTH_NS,
    BIN_WIDTH_NS
)
BIN_CENTRES = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2

SMOOTHING_SIGMA = 1.0

rng = np.random.default_rng(seed=42)


# ============================================================
# 2. GENERATE PHOTONS FOR ALL LASER SHOTS
# ============================================================

def generate_histograms(signal_level):

    # Number of signal photons generated in each laser shot
    signal_counts = rng.poisson(
        signal_level,
        size=N_SHOTS
    )

    # Generate signal photon arrival times
    total_signal = np.sum(signal_counts)

    signal_times = rng.normal(
        TRUE_TIME_NS,
        SIGMA_NS,
        total_signal
    )

    signal_shot_ids = np.repeat(
        np.arange(N_SHOTS),
        signal_counts
    )

    # Keep only photons inside the receiver gate
    valid_signal = (
        (signal_times >= GATE_START_NS) &
        (signal_times < GATE_END_NS)
    )

    signal_times = signal_times[valid_signal]
    signal_shot_ids = signal_shot_ids[valid_signal]

    # Generate background photons
    mean_background = BACKGROUND_RATE * GATE_WIDTH_NS

    background_counts = rng.poisson(
        mean_background,
        size=N_SHOTS
    )

    total_background = np.sum(background_counts)

    background_times = rng.uniform(
        GATE_START_NS,
        GATE_END_NS,
        total_background
    )

    background_shot_ids = np.repeat(
        np.arange(N_SHOTS),
        background_counts
    )

    # Combine signal and background photons
    all_times = np.concatenate([
        signal_times,
        background_times
    ])

    all_shot_ids = np.concatenate([
        signal_shot_ids,
        background_shot_ids
    ])

    # Ideal multi-hit detector:
    # Records every photon arriving inside the gate
    multi_histogram, _ = np.histogram(
        all_times,
        bins=BIN_EDGES
    )

    # Single-hit detector:
    # Records only the first photon in each laser shot
    order = np.lexsort((all_times, all_shot_ids))

    sorted_times = all_times[order]
    sorted_shot_ids = all_shot_ids[order]

    if len(sorted_times) > 0:

        first_photon_mask = np.concatenate([
            [True],
            sorted_shot_ids[1:] != sorted_shot_ids[:-1]
        ])

        first_photon_times = sorted_times[first_photon_mask]

    else:
        first_photon_times = np.array([])

    single_histogram, _ = np.histogram(
        first_photon_times,
        bins=BIN_EDGES
    )

    return multi_histogram, single_histogram


# ============================================================
# 3. PILE-UP CORRECTION
# ============================================================

def correct_pileup(observed_histogram, n_shots):

    corrected_histogram = np.zeros(
        len(observed_histogram),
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
            0,
            1 - 1e-12
        )

        corrected_count = (
            -n_shots * np.log(1 - probability)
        )

        corrected_histogram[i] = corrected_count

        detected_before += observed_count

    return corrected_histogram


# ============================================================
# 4. RANGE ESTIMATION
# ============================================================

def estimate_range(histogram):

    total_counts = np.sum(histogram)

    if total_counts <= 0:
        return np.nan

    estimated_time_ns = (
        np.sum(histogram * BIN_CENTRES) / total_counts
    )

    estimated_distance = (
        C * estimated_time_ns * 1e-9 / 2
    )

    return estimated_distance


# ============================================================
# 5. MONTE CARLO SIMULATION
# ============================================================

methods = [
    "Ideal multi-hit",
    "Single-hit",
    "Corrected raw",
    "Corrected smoothed"
]

errors = {
    method: {level: [] for level in SIGNAL_LEVELS}
    for method in methods
}

print("\nStarting Monte Carlo evaluation...")
print(f"Independent experiments: {N_REPEATS}")
print(f"Laser shots per experiment: {N_SHOTS}")
print(f"True target distance: {TRUE_DISTANCE:.2f} m\n")

for signal_level in SIGNAL_LEVELS:

    print(f"Processing signal level: {signal_level} photons/shot")

    for repeat in range(N_REPEATS):

        # Generate one independent experiment
        multi_hist, single_hist = generate_histograms(
            signal_level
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

        # Estimate range using all four methods
        estimates = {
            "Ideal multi-hit": estimate_range(multi_hist),
            "Single-hit": estimate_range(single_hist),
            "Corrected raw": estimate_range(corrected_raw),
            "Corrected smoothed": estimate_range(corrected_smooth)
        }

        # Store range errors
        for method in methods:

            estimated_range = estimates[method]

            if np.isfinite(estimated_range):

                range_error = (
                    estimated_range - TRUE_DISTANCE
                )

                errors[method][signal_level].append(
                    range_error
                )


# ============================================================
# 6. CALCULATE BIAS, STANDARD DEVIATION AND RMSE
# ============================================================

results = {
    method: {
        "bias": [],
        "std": [],
        "rmse": []
    }
    for method in methods
}

print("\n")
print("=" * 90)
print("MONTE CARLO PERFORMANCE RESULTS")
print("=" * 90)

print(
    f"{'Method':<23}"
    f"{'Signal':>10}"
    f"{'Bias (m)':>14}"
    f"{'Std (m)':>14}"
    f"{'RMSE (m)':>14}"
)

print("-" * 90)

for method in methods:

    for signal_level in SIGNAL_LEVELS:

        error_array = np.array(
            errors[method][signal_level]
        )

        if len(error_array) == 0:
            bias = np.nan
            std = np.nan
            rmse = np.nan
        else:
            bias = np.mean(error_array)

            std = (
                np.std(error_array, ddof=1)
                if len(error_array) > 1
                else np.nan
            )

            rmse = np.sqrt(
                np.mean(error_array ** 2)
            )

        results[method]["bias"].append(bias)
        results[method]["std"].append(std)
        results[method]["rmse"].append(rmse)

        print(
            f"{method:<23}"
            f"{signal_level:>10.2f}"
            f"{bias:>14.6f}"
            f"{std:>14.6f}"
            f"{rmse:>14.6f}"
        )

    print("-" * 90)


# ============================================================
# 7. PLOT RANGE BIAS
# ============================================================

plt.figure(figsize=(10, 6))

for method in methods:

    plt.plot(
        SIGNAL_LEVELS,
        results[method]["bias"],
        marker="o",
        label=method
    )

plt.axhline(
    0,
    color="black",
    linestyle="--"
)

plt.xscale("log")
plt.xlabel("Signal photons per laser shot")
plt.ylabel("Mean range bias (m)")
plt.title("Monte Carlo Range Bias Comparison")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/monte_carlo_range_bias.png", dpi=300)
plt.show()


# ============================================================
# 8. PLOT RANGE RMSE
# ============================================================

plt.figure(figsize=(10, 6))

for method in methods:

    plt.plot(
        SIGNAL_LEVELS,
        results[method]["rmse"],
        marker="o",
        label=method
    )

plt.xscale("log")
plt.xlabel("Signal photons per laser shot")
plt.ylabel("Range RMSE (m)")
plt.title("Monte Carlo Range RMSE Comparison")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/monte_carlo_range_rmse.png", dpi=300)
plt.show()


# ============================================================
# 9. PLOT RANGE STANDARD DEVIATION
# ============================================================

plt.figure(figsize=(10, 6))

for method in methods:

    plt.plot(
        SIGNAL_LEVELS,
        results[method]["std"],
        marker="o",
        label=method
    )

plt.xscale("log")
plt.xlabel("Signal photons per laser shot")
plt.ylabel("Range standard deviation (m)")
plt.title("Monte Carlo Range Precision Comparison")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/monte_carlo_range_std.png", dpi=300)
plt.show()

print("\nMonte Carlo evaluation completed.")
print("Plots saved in the project root directory.")
