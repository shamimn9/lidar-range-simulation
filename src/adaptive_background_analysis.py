
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. SIMULATION PARAMETERS
# ============================================================

C = 299792458

TRUE_DISTANCE = 100.0
TRUE_TIME_NS = (2 * TRUE_DISTANCE / C) * 1e9

SIGNAL_LEVEL = 5.0

BACKGROUND_RATES = [
    0.001, 0.01, 0.05, 0.1, 0.5, 1.0
]

N_SHOTS = 10000
N_REPEATS = 100

PULSE_FWHM_NS = 1.0
SIGMA_NS = PULSE_FWHM_NS / 2.355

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

# Use only the early part of the gate for background estimation.
# This avoids bins after the return, where many shots may
# already have detected a photon.
BACKGROUND_MASK = (
    BIN_CENTRES < TRUE_TIME_NS - 4 * SIGMA_NS
)

rng = np.random.default_rng(seed=42)


# ============================================================
# 2. GENERATE EXPECTED SIGNAL AND BACKGROUND RATES
# ============================================================

def calculate_bin_rates(background_rate):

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
        background_rate * BIN_WIDTH_NS
        * np.ones(len(BIN_CENTRES))
    )

    total_rates = signal_rates + background_rates

    return signal_rates, background_rates, total_rates


# ============================================================
# 3. GENERATE PHOTON HISTOGRAMS
# ============================================================

def generate_histograms(background_rate):

    signal_rates, background_rates, total_rates = (
        calculate_bin_rates(background_rate)
    )

    # Ideal multi-hit detector:
    # All photons are recorded.
    multi_histogram = rng.poisson(
        N_SHOTS * total_rates
    )

    # Single-hit detector:
    # Only the first photon per laser shot is recorded.
    cumulative_before = np.concatenate([
        [0.0],
        np.cumsum(total_rates)[:-1]
    ])

    first_photon_probabilities = (
        np.exp(-cumulative_before)
        * (1 - np.exp(-total_rates))
    )

    no_detection_probability = np.exp(
        -np.sum(total_rates)
    )

    probabilities = np.append(
        first_photon_probabilities,
        no_detection_probability
    )

    probabilities /= np.sum(probabilities)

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
# 4. CONVERT FIRST-PHOTON HISTOGRAM TO HAZARD RATES
# ============================================================

def calculate_hazard_rates(observed_histogram):

    hazard_rates = np.zeros(
        len(observed_histogram),
        dtype=float
    )

    detected_before = 0

    for i, observed_count in enumerate(observed_histogram):

        remaining_shots = N_SHOTS - detected_before

        if remaining_shots <= 0:
            break

        probability = observed_count / remaining_shots

        probability = np.clip(
            probability,
            0,
            1 - 1e-12
        )

        hazard_rates[i] = -np.log(1 - probability)

        detected_before += observed_count

    return hazard_rates


# ============================================================
# 5. PILE-UP CORRECTION
# ============================================================

def correct_pileup(observed_histogram):

    hazard_rates = calculate_hazard_rates(
        observed_histogram
    )

    corrected_histogram = (
        N_SHOTS * hazard_rates
    )

    return corrected_histogram


# ============================================================
# 6. IMPROVED BACKGROUND ESTIMATION
# ============================================================

def estimate_background(observed_histogram):

    hazard_rates = calculate_hazard_rates(
        observed_histogram
    )

    # Use only pre-return bins.
    background_hazard_rates = hazard_rates[
        BACKGROUND_MASK
    ]

    estimated_background_rate = (
        np.mean(background_hazard_rates)
        / BIN_WIDTH_NS
    )

    return estimated_background_rate


# ============================================================
# 7. BACKGROUND SUBTRACTION
# ============================================================

def subtract_adaptive_background(
    corrected_histogram,
    estimated_background_rate
):

    estimated_background_per_bin = (
        N_SHOTS
        * estimated_background_rate
        * BIN_WIDTH_NS
    )

    signal_estimate = (
        corrected_histogram
        - estimated_background_per_bin
    )

    return np.maximum(signal_estimate, 0)


# ============================================================
# 8. RANGE ESTIMATION
# ============================================================

def estimate_range(histogram):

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
# 9. MONTE CARLO ANALYSIS
# ============================================================

methods = [
    "Ideal multi-hit",
    "Ideal multi-hit exact subtraction",
    "Single-hit",
    "Pile-up corrected",
    "Adaptive background subtraction"
]

results = {
    method: {
        "bias": [],
        "std": [],
        "rmse": []
    }
    for method in methods
}

background_estimates = []
background_estimation_std = []

print("\nStarting improved background estimation...")
print(f"Target distance: {TRUE_DISTANCE} m")
print(f"Signal level: {SIGNAL_LEVEL} photons/shot")
print(f"Laser shots per experiment: {N_SHOTS}")
print(f"Independent experiments: {N_REPEATS}")
print(f"Background estimation bins: {np.sum(BACKGROUND_MASK)}")


for background_rate in BACKGROUND_RATES:

    print(
        f"\nTesting background rate: "
        f"{background_rate} photons/ns"
    )

    errors = {
        method: []
        for method in methods
    }

    estimated_rates = []

    for repeat in range(N_REPEATS):

        multi_hist, single_hist, true_background_bins = (
            generate_histograms(background_rate)
        )

        # Estimate background from pre-return bins only.
        estimated_background_rate = estimate_background(
            single_hist
        )

        estimated_rates.append(
            estimated_background_rate
        )

        # Correct the single-hit histogram for pile-up.
        corrected_histogram = correct_pileup(
            single_hist
        )

        # Subtract the estimated background.
        adaptive_signal_histogram = (
            subtract_adaptive_background(
                corrected_histogram,
                estimated_background_rate
            )
        )

        # Reference result using exact simulated background.
        expected_background = (
            N_SHOTS * true_background_bins
        )

        multi_hist_corrected = np.maximum(
            multi_hist - expected_background,
            0
        )

        estimates = {
            "Ideal multi-hit":
                estimate_range(multi_hist),

            "Ideal multi-hit exact subtraction":
                estimate_range(multi_hist_corrected),

            "Single-hit":
                estimate_range(single_hist),

            "Pile-up corrected":
                estimate_range(corrected_histogram),

            "Adaptive background subtraction":
                estimate_range(adaptive_signal_histogram)
        }

        for method, estimate in estimates.items():

            if np.isfinite(estimate):

                errors[method].append(
                    estimate - TRUE_DISTANCE
                )

    # Calculate bias, precision and RMSE.
    for method in methods:

        error_array = np.array(errors[method])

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

    mean_estimated_background = np.mean(
        estimated_rates
    )

    std_estimated_background = np.std(
        estimated_rates,
        ddof=1
    )

    background_estimates.append(
        mean_estimated_background
    )

    background_estimation_std.append(
        std_estimated_background
    )

    print(
        f"True background: {background_rate:.5f} photons/ns"
    )

    print(
        f"Estimated background: "
        f"{mean_estimated_background:.5f} photons/ns"
    )

    print(
        f"Background estimate std: "
        f"{std_estimated_background:.5f} photons/ns"
    )


# ============================================================
# 10. PRINT PERFORMANCE TABLE
# ============================================================

print("\n")
print("=" * 110)
print("IMPROVED BACKGROUND ESTIMATION PERFORMANCE")
print("=" * 110)

print(
    f"{'Background':>12}"
    f"{'Method':<43}"
    f"{'Bias (m)':>14}"
    f"{'Std (m)':>14}"
    f"{'RMSE (m)':>14}"
)

print("-" * 110)

for i, background_rate in enumerate(BACKGROUND_RATES):

    for method in methods:

        print(
            f"{background_rate:>12.3f}"
            f"{method:<43}"
            f"{results[method]['bias'][i]:>14.6f}"
            f"{results[method]['std'][i]:>14.6f}"
            f"{results[method]['rmse'][i]:>14.6f}"
        )

    print("-" * 110)


# ============================================================
# 11. PLOT TRUE VS ESTIMATED BACKGROUND
# ============================================================

plt.figure(figsize=(9, 6))

plt.plot(
    BACKGROUND_RATES,
    BACKGROUND_RATES,
    "k--",
    label="Ideal estimation"
)

plt.errorbar(
    BACKGROUND_RATES,
    background_estimates,
    yerr=background_estimation_std,
    marker="o",
    capsize=4,
    label="Pre-return estimation"
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("True background rate (photons/ns)")
plt.ylabel("Estimated background rate (photons/ns)")

plt.title("True vs Estimated Background Photon Rate")

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/improved_background_estimation.png",
    dpi=300
)

plt.show()


# ============================================================
# 12. PLOT RANGE RMSE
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

plt.xlabel("Background photon rate (photons/ns)")
plt.ylabel("Range RMSE (m)")

plt.title("Range RMSE with Improved Background Estimation")

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/improved_background_rmse.png",
    dpi=300
)

plt.show()


# ============================================================
# 13. PLOT RANGE BIAS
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

plt.xlabel("Background photon rate (photons/ns)")
plt.ylabel("Mean range bias (m)")

plt.title("Range Bias with Improved Background Estimation")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/improved_background_bias.png",
    dpi=300
)

plt.show()


# ============================================================
# 14. PLOT RANGE PRECISION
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

plt.xlabel("Background photon rate (photons/ns)")
plt.ylabel("Range standard deviation (m)")

plt.title("Range Precision with Improved Background Estimation")

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/improved_background_precision.png",
    dpi=300
)

plt.show()


print("\nImproved background analysis completed.")

print("Generated plots:")
print("1. improved_background_estimation.png")
print("2. improved_background_rmse.png")
print("3. improved_background_bias.png")
print("4. improved_background_precision.png")
