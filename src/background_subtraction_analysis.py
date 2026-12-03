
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
# 3. GENERATE MULTI-HIT AND SINGLE-HIT DATA
# ============================================================

def generate_histograms(background_rate):

    signal_rates, background_rates, total_rates = (
        calculate_bin_rates(background_rate)
    )

    # Ideal multi-hit detector records all photons
    multi_histogram = rng.poisson(
        N_SHOTS * total_rates
    )

    # Single-hit detector records only the first photon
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
# 4. PILE-UP CORRECTION
# ============================================================

def correct_pileup(observed_histogram):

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

        corrected_histogram[i] = (
            -N_SHOTS * np.log(1 - probability)
        )

        detected_before += observed_count

    return corrected_histogram


# ============================================================
# 5. BACKGROUND SUBTRACTION
# ============================================================

def subtract_background(
    corrected_histogram,
    background_rates
):

    # Expected background photon counts over all laser shots
    expected_background = (
        N_SHOTS * background_rates
    )

    # Subtract background from the corrected histogram
    signal_estimate = (
        corrected_histogram - expected_background
    )

    # Negative photon estimates are physically invalid
    signal_estimate = np.maximum(
        signal_estimate,
        0
    )

    return signal_estimate


# ============================================================
# 6. RANGE ESTIMATION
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
# 7. MONTE CARLO ANALYSIS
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
        "rmse": []
    }
    for method in methods
}


print("\nStarting background subtraction experiment...")

print(f"Target distance: {TRUE_DISTANCE} m")
print(f"Signal level: {SIGNAL_LEVEL} photons/shot")
print(f"Laser shots per experiment: {N_SHOTS}")
print(f"Independent experiments: {N_REPEATS}")


for background_rate in BACKGROUND_RATES:

    print(
        f"\nTesting background rate: "
        f"{background_rate} photons/ns"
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

        # Pile-up correction
        corrected_hist = correct_pileup(
            single_hist
        )

        # Background subtraction after pile-up correction
        corrected_bg_subtracted = subtract_background(
            corrected_hist,
            background_rates
        )

        # Background subtraction from ideal multi-hit data
        expected_background = (
            N_SHOTS * background_rates
        )

        multi_bg_subtracted = np.maximum(
            multi_hist - expected_background,
            0
        )

        # Estimate range for all methods
        estimates = {
            "Ideal multi-hit": estimate_range(multi_hist),

            "Ideal multi-hit corrected":
                estimate_range(multi_bg_subtracted),

            "Single-hit":
                estimate_range(single_hist),

            "Pile-up corrected":
                estimate_range(corrected_hist),

            "Corrected + background subtraction":
                estimate_range(corrected_bg_subtracted)
        }

        for method, estimate in estimates.items():

            if np.isfinite(estimate):

                errors[method].append(
                    estimate - TRUE_DISTANCE
                )

    # Calculate statistical performance
    for method in methods:

        error_array = np.array(errors[method])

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


# ============================================================
# 8. PRINT RESULTS
# ============================================================

print("\n")
print("=" * 105)
print("BACKGROUND SUBTRACTION PERFORMANCE")
print("=" * 105)

print(
    f"{'Background':>12}"
    f"{'Method':<40}"
    f"{'Bias (m)':>14}"
    f"{'Std (m)':>14}"
    f"{'RMSE (m)':>14}"
)

print("-" * 105)

for i, background_rate in enumerate(BACKGROUND_RATES):

    for method in methods:

        print(
            f"{background_rate:>12.3f}"
            f"{method:<40}"
            f"{results[method]['bias'][i]:>14.6f}"
            f"{results[method]['std'][i]:>14.6f}"
            f"{results[method]['rmse'][i]:>14.6f}"
        )

    print("-" * 105)


# ============================================================
# 9. PLOT RMSE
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

plt.title(
    "Effect of Background Subtraction on LiDAR Range RMSE\n"
    f"Signal level: {SIGNAL_LEVEL} photons/shot"
)

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/background_subtraction_rmse.png",
    dpi=300
)

plt.show()


# ============================================================
# 10. PLOT RANGE BIAS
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

plt.title(
    "Effect of Background Subtraction on Range Bias\n"
    f"Signal level: {SIGNAL_LEVEL} photons/shot"
)

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/background_subtraction_bias.png",
    dpi=300
)

plt.show()


# ============================================================
# 11. PLOT RANGE PRECISION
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

plt.title(
    "Effect of Background Subtraction on Range Precision\n"
    f"Signal level: {SIGNAL_LEVEL} photons/shot"
)

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/background_subtraction_precision.png",
    dpi=300
)

plt.show()


print("\nExperiment completed successfully.")
print("Generated:")
print("1. background_subtraction_rmse.png")
print("2. background_subtraction_bias.png")
print("3. background_subtraction_precision.png")
