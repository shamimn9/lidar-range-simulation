
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. SIMULATION PARAMETERS
# ============================================================

C = 299792458  # Speed of light (m/s)

TRUE_DISTANCE = 100.0
TRUE_TIME_NS = (2 * TRUE_DISTANCE / C) * 1e9

SIGNAL_LEVEL = 5.0  # Signal photons per laser shot

BACKGROUND_RATES = [
    0.001,
    0.01,
    0.05,
    0.1,
    0.5,
    1.0
]  # Background photons per ns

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

SMOOTHING_SIGMA = 1.0

rng = np.random.default_rng(seed=42)


# ============================================================
# 2. CALCULATE EXPECTED PHOTON RATE PER BIN
# ============================================================

def calculate_bin_rates(background_rate):

    # Gaussian signal distribution
    gaussian_pdf = (
        np.exp(
            -0.5 * (
                (BIN_CENTRES - TRUE_TIME_NS) / SIGMA_NS
            ) ** 2
        )
        / (SIGMA_NS * np.sqrt(2 * np.pi))
    )

    signal_bin_rates = (
        SIGNAL_LEVEL * gaussian_pdf * BIN_WIDTH_NS
    )

    # Uniform background distribution
    background_bin_rates = (
        background_rate * BIN_WIDTH_NS
        * np.ones(len(BIN_CENTRES))
    )

    total_bin_rates = (
        signal_bin_rates + background_bin_rates
    )

    return total_bin_rates


# ============================================================
# 3. GENERATE MULTI-HIT AND SINGLE-HIT HISTOGRAMS
# ============================================================

def generate_histograms(background_rate):

    rates = calculate_bin_rates(background_rate)

    # Ideal multi-hit detector:
    # Records all photons in every time bin
    multi_histogram = rng.poisson(
        N_SHOTS * rates
    )

    # Single-hit detector:
    # Probability that the first photon is detected in each bin
    cumulative_before = np.concatenate([
        [0.0],
        np.cumsum(rates)[:-1]
    ])

    first_photon_probabilities = (
        np.exp(-cumulative_before)
        * (1 - np.exp(-rates))
    )

    # Probability of no photon in the receiver gate
    no_detection_probability = np.exp(
        -np.sum(rates)
    )

    probabilities = np.append(
        first_photon_probabilities,
        no_detection_probability
    )

    probabilities /= np.sum(probabilities)

    # One outcome per laser shot:
    # a first photon in one bin, or no detection
    outcomes = rng.multinomial(
        N_SHOTS,
        probabilities
    )

    single_histogram = outcomes[:-1]

    return multi_histogram, single_histogram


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
# 5. GAUSSIAN SMOOTHING
# ============================================================

def smooth_histogram(histogram):

    radius = int(4 * SMOOTHING_SIGMA)

    kernel_x = np.arange(-radius, radius + 1)

    kernel = np.exp(
        -0.5 * (
            kernel_x / SMOOTHING_SIGMA
        ) ** 2
    )

    kernel /= np.sum(kernel)

    return np.convolve(
        histogram,
        kernel,
        mode="same"
    )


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
    "Single-hit",
    "Corrected raw",
    "Corrected smoothed"
]

results = {
    method: {
        "bias": [],
        "std": [],
        "rmse": []
    }
    for method in methods
}

print("\nStarting background noise analysis...")

print(f"Signal level: {SIGNAL_LEVEL} photons/shot")
print(f"Laser shots per experiment: {N_SHOTS}")
print(f"Independent experiments: {N_REPEATS}")

for background_rate in BACKGROUND_RATES:

    print(
        f"\nBackground rate: {background_rate} photons/ns"
    )

    errors = {
        method: []
        for method in methods
    }

    for repeat in range(N_REPEATS):

        multi_hist, single_hist = generate_histograms(
            background_rate
        )

        corrected_raw = correct_pileup(
            single_hist
        )

        corrected_smooth = smooth_histogram(
            corrected_raw
        )

        estimates = {
            "Ideal multi-hit": estimate_range(multi_hist),
            "Single-hit": estimate_range(single_hist),
            "Corrected raw": estimate_range(corrected_raw),
            "Corrected smoothed": estimate_range(corrected_smooth)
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
# 8. PRINT RESULTS TABLE
# ============================================================

print("\n")
print("=" * 90)
print("BACKGROUND NOISE PERFORMANCE RESULTS")
print("=" * 90)

print(
    f"{'Background':>12}"
    f"{'Method':<23}"
    f"{'Bias (m)':>14}"
    f"{'Std (m)':>14}"
    f"{'RMSE (m)':>14}"
)

print("-" * 90)

for i, background_rate in enumerate(BACKGROUND_RATES):

    for method in methods:

        print(
            f"{background_rate:>12.3f}"
            f"{method:<23}"
            f"{results[method]['bias'][i]:>14.6f}"
            f"{results[method]['std'][i]:>14.6f}"
            f"{results[method]['rmse'][i]:>14.6f}"
        )

    print("-" * 90)


# ============================================================
# 9. PLOT RANGE RMSE VS BACKGROUND RATE
# ============================================================

plt.figure(figsize=(10, 6))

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
    "Range RMSE vs Background Photon Rate\n"
    f"Signal level: {SIGNAL_LEVEL} photons/shot"
)

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/background_range_rmse.png",
    dpi=300
)

plt.show()


# ============================================================
# 10. PLOT RANGE PRECISION VS BACKGROUND RATE
# ============================================================

plt.figure(figsize=(10, 6))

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
    "Range Precision vs Background Photon Rate\n"
    f"Signal level: {SIGNAL_LEVEL} photons/shot"
)

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/background_range_precision.png",
    dpi=300
)

plt.show()


# ============================================================
# 11. PLOT RANGE BIAS VS BACKGROUND RATE
# ============================================================

plt.figure(figsize=(10, 6))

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
    "Range Bias vs Background Photon Rate\n"
    f"Signal level: {SIGNAL_LEVEL} photons/shot"
)

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/background_range_bias.png",
    dpi=300
)

plt.show()


# ============================================================
# 12. COMPLETION
# ============================================================

print("\nBackground noise analysis completed.")

print("Generated plots:")
print("1. background_range_rmse.png")
print("2. background_range_precision.png")
print("3. background_range_bias.png")
