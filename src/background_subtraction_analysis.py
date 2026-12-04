from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"

# Create results folder automatically if it does not exist
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. SIMULATION PARAMETERS
# ============================================================

C = 299792458  # Speed of light (m/s)

TRUE_DISTANCE = 100.0  # Target distance (m)
TRUE_TIME_NS = (2 * TRUE_DISTANCE / C) * 1e9

SIGNAL_LEVEL = 5.0  # Expected signal photons per laser shot

# Background photon rates per ns per laser shot
BACKGROUND_RATES = [
    0.001,
    0.01,
    0.05,
    0.1,
    0.5,
    1.0
]

N_SHOTS = 10000
N_REPEATS = 100

PULSE_FWHM_NS = 1.0
SIGMA_NS = PULSE_FWHM_NS / 2.355

# Detection time gate
GATE_START_NS = TRUE_TIME_NS - 5 * SIGMA_NS
GATE_END_NS = TRUE_TIME_NS + 5 * SIGMA_NS

BIN_WIDTH_NS = 0.1

BIN_EDGES = np.arange(
    GATE_START_NS,
    GATE_END_NS + BIN_WIDTH_NS,
    BIN_WIDTH_NS
)

BIN_CENTRES = (
    BIN_EDGES[:-1] + BIN_EDGES[1:]
) / 2

# Fixed seed makes the simulation reproducible
rng = np.random.default_rng(seed=42)


# ============================================================
# 3. GENERATE EXPECTED SIGNAL AND BACKGROUND RATES
# ============================================================

def calculate_bin_rates(background_rate):
    """
    Calculate the expected signal and background photon rates
    in each time bin, per laser shot.

    Parameters
    ----------
    background_rate : float
        Background photon rate per ns per laser shot.

    Returns
    -------
    signal_rates : ndarray
        Expected signal photons per shot in each bin.

    background_rates : ndarray
        Expected background photons per shot in each bin.

    total_rates : ndarray
        Combined signal and background photon rates.
    """

    gaussian_pdf = (
        np.exp(
            -0.5 * (
                (BIN_CENTRES - TRUE_TIME_NS) / SIGMA_NS
            ) ** 2
        )
        / (SIGMA_NS * np.sqrt(2 * np.pi))
    )

    signal_rates = (
        SIGNAL_LEVEL * gaussian_pdf * BIN_WIDTH_NS
    )

    background_rates = (
        background_rate
        * BIN_WIDTH_NS
        * np.ones(len(BIN_CENTRES))
    )

    total_rates = signal_rates + background_rates

    return signal_rates, background_rates, total_rates


# ============================================================
# 4. GENERATE MULTI-HIT AND SINGLE-HIT DATA
# ============================================================

def generate_histograms(background_rate):
    """
    Generate simulated multi-hit and single-hit photon histograms.

    Multi-hit:
        All detected photons are recorded.

    Single-hit:
        Only the first photon detected in each laser shot is recorded.
    """

    (
        signal_rates,
        background_rates,
        total_rates
    ) = calculate_bin_rates(background_rate)

    # --------------------------------------------------------
    # Ideal multi-hit detector
    # --------------------------------------------------------

    # Independent Poisson photon counts in each time bin
    multi_histogram = rng.poisson(
        N_SHOTS * total_rates
    )

    # --------------------------------------------------------
    # Single-hit detector
    # --------------------------------------------------------

    # Probability that no photon was detected before each bin
    cumulative_before = np.concatenate([
        [0.0],
        np.cumsum(total_rates)[:-1]
    ])

    # Probability that the first photon arrives in each bin
    first_photon_probabilities = (
        np.exp(-cumulative_before)
        * (1 - np.exp(-total_rates))
    )

    # Probability that no photon arrives during the gate
    no_detection_probability = np.exp(
        -np.sum(total_rates)
    )

    # Include the no-detection outcome
    probabilities = np.append(
        first_photon_probabilities,
        no_detection_probability
    )

    # Normalize probabilities to avoid numerical rounding errors
    probabilities /= np.sum(probabilities)

    # Each laser shot produces one outcome:
    # first photon in a bin, or no detection
    outcomes = rng.multinomial(
        N_SHOTS,
        probabilities
    )

    single_histogram = outcomes[:-1]

    return (
        multi_histogram,
        single_histogram,
        background_rates
    )


# ============================================================
# 5. PILE-UP CORRECTION
# ============================================================

def correct_pileup(observed_histogram):
    """
    Correct a single-hit histogram using the first-photon
    probability model.

    The correction estimates the incident photon rate in each
    bin from the fraction of laser shots still available when
    that bin is reached.
    """

    corrected_histogram = np.zeros(
        len(observed_histogram),
        dtype=float
    )

    detected_before = 0

    for i, observed_count in enumerate(observed_histogram):

        remaining_shots = N_SHOTS - detected_before

        if remaining_shots <= 0:
            break

        probability = (
            observed_count / remaining_shots
        )

        probability = np.clip(
            probability,
            0,
            1 - 1e-12
        )

        # Recover the incident Poisson mean for this bin
        corrected_histogram[i] = (
            -N_SHOTS * np.log(1 - probability)
        )

        detected_before += observed_count

    return corrected_histogram


# ============================================================
# 6. BACKGROUND SUBTRACTION
# ============================================================

def subtract_background(
    corrected_histogram,
    background_rates
):
    """
    Subtract the expected background contribution.

    IMPORTANT:
    This simulation uses the exact background rate supplied
    to the simulation. It therefore represents an ideal
    known-background reference case.
    """

    expected_background = (
        N_SHOTS * background_rates
    )

    signal_estimate = (
        corrected_histogram - expected_background
    )

    # Negative photon estimates are clipped to zero
    signal_estimate = np.maximum(
        signal_estimate,
        0
    )

    return signal_estimate


# ============================================================
# 7. RANGE ESTIMATION
# ============================================================

def estimate_range(histogram):
    """
    Estimate target distance using the photon-weighted
    mean arrival time (centroid).
    """

    total_counts = np.sum(histogram)

    if total_counts <= 0:
        return np.nan

    estimated_time_ns = (
        np.sum(histogram * BIN_CENTRES)
        / total_counts
    )

    estimated_distance = (
        C * estimated_time_ns * 1e-9 / 2
    )

    return estimated_distance


# ============================================================
# 8. MONTE CARLO ANALYSIS
# ============================================================

methods = [
    "Ideal multi-hit",
    "Ideal multi-hit corrected",
    "Single-hit",
    "Pile-up corrected",
    "Corrected + background subtraction"
]

results = {
    method: {
        "bias": [],
        "std": [],
        "rmse": [],
        "valid_trials": []
    }
    for method in methods
}


print("\nStarting background subtraction experiment...")
print("-" * 60)

print(f"Target distance: {TRUE_DISTANCE:.2f} m")
print(f"Target round-trip time: {TRUE_TIME_NS:.4f} ns")
print(f"Signal level: {SIGNAL_LEVEL:.2f} photons/shot")
print(f"Laser shots per experiment: {N_SHOTS}")
print(f"Independent experiments: {N_REPEATS}")
print(f"Time-bin width: {BIN_WIDTH_NS:.3f} ns")

print("-" * 60)


for background_rate in BACKGROUND_RATES:

    print(
        f"\nTesting background rate: "
        f"{background_rate} photons/ns/shot"
    )

    errors = {
        method: []
        for method in methods
    }

    for repeat in range(N_REPEATS):

        (
            multi_hist,
            single_hist,
            background_rates
        ) = generate_histograms(background_rate)

        # ----------------------------------------------------
        # Apply pile-up correction
        # ----------------------------------------------------

        corrected_hist = correct_pileup(
            single_hist
        )

        # ----------------------------------------------------
        # Subtract known background after pile-up correction
        # ----------------------------------------------------

        corrected_bg_subtracted = subtract_background(
            corrected_hist,
            background_rates
        )

        # ----------------------------------------------------
        # Subtract known background from multi-hit data
        # ----------------------------------------------------

        expected_background = (
            N_SHOTS * background_rates
        )

        multi_bg_subtracted = np.maximum(
            multi_hist - expected_background,
            0
        )

        # ----------------------------------------------------
        # Estimate range using all five methods
        # ----------------------------------------------------

        estimates = {
            "Ideal multi-hit":
                estimate_range(multi_hist),

            "Ideal multi-hit corrected":
                estimate_range(multi_bg_subtracted),

            "Single-hit":
                estimate_range(single_hist),

            "Pile-up corrected":
                estimate_range(corrected_hist),

            "Corrected + background subtraction":
                estimate_range(corrected_bg_subtracted)
        }

        # Store valid range estimation errors
        for method, estimate in estimates.items():

            if np.isfinite(estimate):

                errors[method].append(
                    estimate - TRUE_DISTANCE
                )

    # --------------------------------------------------------
    # Calculate statistical performance
    # --------------------------------------------------------

    for method in methods:

        error_array = np.asarray(
            errors[method],
            dtype=float
        )

        valid_trials = len(error_array)

        results[method]["valid_trials"].append(
            valid_trials
        )

        if valid_trials == 0:

            bias = np.nan
            std = np.nan
            rmse = np.nan

        else:

            bias = np.mean(error_array)

            std = (
                np.std(error_array, ddof=1)
                if valid_trials > 1
                else np.nan
            )

            rmse = np.sqrt(
                np.mean(error_array ** 2)
            )

        results[method]["bias"].append(bias)
        results[method]["std"].append(std)
        results[method]["rmse"].append(rmse)


# ============================================================
# 9. PRINT RESULTS
# ============================================================

print("\n")
print("=" * 125)
print("BACKGROUND SUBTRACTION PERFORMANCE")
print("=" * 125)

print(
    f"{'Background':>12}"
    f"{'Method':<43}"
    f"{'Valid':>9}"
    f"{'Bias (m)':>14}"
    f"{'Std (m)':>14}"
    f"{'RMSE (m)':>14}"
)

print("-" * 125)

for i, background_rate in enumerate(BACKGROUND_RATES):

    for method in methods:

        print(
            f"{background_rate:>12.3f}"
            f"{method:<43}"
            f"{results[method]['valid_trials'][i]:>9}"
            f"{results[method]['bias'][i]:>14.6f}"
            f"{results[method]['std'][i]:>14.6f}"
            f"{results[method]['rmse'][i]:>14.6f}"
        )

    print("-" * 125)


# ============================================================
# 10. PLOT RANGE RMSE
# ============================================================

plt.figure(figsize=(11, 6))

for method in methods:

    plt.plot(
        BACKGROUND_RATES,
        results[method]["rmse"],
        marker="o",
        label=method
    )

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Background photon rate (photons/ns/shot)")
plt.ylabel("Range RMSE (m)")

plt.title(
    "Effect of Background Subtraction on LiDAR Range RMSE\n"
    f"Signal level: {SIGNAL_LEVEL} photons/shot"
)

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "background_subtraction_rmse.png",
    dpi=300
)


# ============================================================
# 11. PLOT RANGE BIAS
# ============================================================

plt.figure(figsize=(11, 6))

for method in methods:

    plt.plot(
        BACKGROUND_RATES,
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

plt.xlabel("Background photon rate (photons/ns/shot)")
plt.ylabel("Mean range bias (m)")

plt.title(
    "Effect of Background Subtraction on Range Bias\n"
    f"Signal level: {SIGNAL_LEVEL} photons/shot"
)

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "background_subtraction_bias.png",
    dpi=300
)


# ============================================================
# 12. PLOT RANGE PRECISION
# ============================================================

plt.figure(figsize=(11, 6))

for method in methods:

    plt.plot(
        BACKGROUND_RATES,
        results[method]["std"],
        marker="o",
        label=method
    )

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Background photon rate (photons/ns/shot)")
plt.ylabel("Range standard deviation (m)")

plt.title(
    "Effect of Background Subtraction on Range Precision\n"
    f"Signal level: {SIGNAL_LEVEL} photons/shot"
)

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "background_subtraction_precision.png",
    dpi=300
)


# ============================================================
# 13. DISPLAY ALL FIGURES
# ============================================================

print("\nPlots saved successfully:")
print(RESULTS_DIR / "background_subtraction_rmse.png")
print(RESULTS_DIR / "background_subtraction_bias.png")
print(RESULTS_DIR / "background_subtraction_precision.png")

plt.show()

print("\nExperiment completed successfully.")