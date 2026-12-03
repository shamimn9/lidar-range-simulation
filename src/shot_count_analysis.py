
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. SIMULATION PARAMETERS
# ============================================================

C = 299792458  # Speed of light (m/s)

TRUE_DISTANCE = 100.0
TRUE_TIME_NS = (2 * TRUE_DISTANCE / C) * 1e9

SIGNAL_LEVELS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5]

SHOT_COUNTS = [1000, 5000, 10000, 50000, 100000]

N_REPEATS = 100

BACKGROUND_RATE = 0.05  # photons/ns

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
# 2. EXPECTED PHOTON RATE PER BIN
# ============================================================

def calculate_bin_rates(signal_level):

    # Gaussian signal photon distribution
    gaussian_pdf = (
        np.exp(
            -0.5 * ((BIN_CENTRES - TRUE_TIME_NS) / SIGMA_NS) ** 2
        )
        / (SIGMA_NS * np.sqrt(2 * np.pi))
    )

    signal_bin_rates = (
        signal_level * gaussian_pdf * BIN_WIDTH_NS
    )

    # Background photons are uniformly distributed
    background_bin_rates = (
        BACKGROUND_RATE * BIN_WIDTH_NS
        * np.ones(len(BIN_CENTRES))
    )

    # Total expected photons per shot in each bin
    total_bin_rates = (
        signal_bin_rates + background_bin_rates
    )

    return total_bin_rates


# ============================================================
# 3. SIMULATE IDEAL MULTI-HIT AND SINGLE-HIT HISTOGRAMS
# ============================================================

def generate_histograms(signal_level, n_shots):

    rates = calculate_bin_rates(signal_level)

    # Ideal multi-hit detector:
    # Each bin receives Poisson-distributed photon counts
    multi_histogram = rng.poisson(
        n_shots * rates
    )

    # Single-hit detector:
    # Probability that the first detected photon is in each bin
    cumulative_before = np.concatenate([
        [0.0],
        np.cumsum(rates)[:-1]
    ])

    first_photon_probabilities = (
        np.exp(-cumulative_before)
        * (1 - np.exp(-rates))
    )

    # Probability that no photon is detected in the gate
    no_detection_probability = np.exp(-np.sum(rates))

    probabilities = np.append(
        first_photon_probabilities,
        no_detection_probability
    )

    # Normalize to protect against numerical rounding
    probabilities = probabilities / np.sum(probabilities)

    # One outcome per laser shot:
    # one first-photon bin, or no detection
    outcomes = rng.multinomial(
        n_shots,
        probabilities
    )

    single_histogram = outcomes[:-1]

    return multi_histogram, single_histogram


# ============================================================
# 4. PILE-UP CORRECTION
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

        corrected_histogram[i] = (
            -n_shots * np.log(1 - probability)
        )

        detected_before += observed_count

    return corrected_histogram


# ============================================================
# 5. RANGE ESTIMATION
# ============================================================

def estimate_range(histogram):

    total_counts = np.sum(histogram)

    if total_counts <= 0:
        return np.nan

    estimated_time_ns = (
        np.sum(histogram * BIN_CENTRES) / total_counts
    )

    return C * estimated_time_ns * 1e-9 / 2


# ============================================================
# 6. MONTE CARLO ANALYSIS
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

print("\nStarting laser shot-count analysis...")
print(f"Independent experiments per configuration: {N_REPEATS}")

for signal_level in SIGNAL_LEVELS:

    print(f"\nSignal level: {signal_level} photons/shot")

    for method in methods:

        results[method]["bias"].append([])
        results[method]["std"].append([])
        results[method]["rmse"].append([])

    for n_shots in SHOT_COUNTS:

        errors = {
            method: []
            for method in methods
        }

        for repeat in range(N_REPEATS):

            multi_hist, single_hist = generate_histograms(
                signal_level,
                n_shots
            )

            corrected_raw = correct_pileup(
                single_hist,
                n_shots
            )

            corrected_smooth = np.convolve(
                corrected_raw,
                np.array([0.0])  # placeholder, replaced below
            ) if False else corrected_raw

            # Gaussian smoothing using a discrete Gaussian kernel
            radius = int(4 * SMOOTHING_SIGMA)

            kernel_x = np.arange(-radius, radius + 1)

            kernel = np.exp(
                -0.5 * (kernel_x / SMOOTHING_SIGMA) ** 2
            )

            kernel = kernel / np.sum(kernel)

            corrected_smooth = np.convolve(
                corrected_raw,
                kernel,
                mode="same"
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
                    ) if False else None

                    # Store errors separately for each method
                    if method == "Ideal multi-hit":
                        errors[method].append(
                            estimate - TRUE_DISTANCE
                        )
                    elif method == "Single-hit":
                        errors[method].append(
                            estimate - TRUE_DISTANCE
                        )
                    elif method == "Corrected raw":
                        errors[method].append(
                            estimate - TRUE_DISTANCE
                        )
                    else:
                        errors[method].append(
                            estimate - TRUE_DISTANCE
                        )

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

            results[method]["bias"][-1].append(bias)
            results[method]["std"][-1].append(std)
            results[method]["rmse"][-1].append(rmse)

        print(
            f"  {n_shots:>7} shots completed"
        )


# ============================================================
# 7. PRINT RESULTS FOR 5 SIGNAL PHOTONS PER SHOT
# ============================================================

selected_signal = 5.0
selected_index = SIGNAL_LEVELS.index(selected_signal)

print("\n")
print("=" * 75)
print(f"RESULTS AT {selected_signal} SIGNAL PHOTONS PER SHOT")
print("=" * 75)

print(
    f"{'Shots':>10}"
    f"{'Method':<23}"
    f"{'Bias (m)':>14}"
    f"{'Std (m)':>14}"
    f"{'RMSE (m)':>14}"
)

for shot_index, n_shots in enumerate(SHOT_COUNTS):

    for method in methods:

        print(
            f"{n_shots:>10}"
            f"{method:<23}"
            f"{results[method]['bias'][selected_index][shot_index]:>14.6f}"
            f"{results[method]['std'][selected_index][shot_index]:>14.6f}"
            f"{results[method]['rmse'][selected_index][shot_index]:>14.6f}"
        )

    print("-" * 75)


# ============================================================
# 8. PLOT RMSE VS NUMBER OF LASER SHOTS
# ============================================================

plt.figure(figsize=(10, 6))

for method in methods:

    plt.plot(
        SHOT_COUNTS,
        results[method]["rmse"][selected_index],
        marker="o",
        label=method
    )

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Number of laser shots")
plt.ylabel("Range RMSE (m)")

plt.title(
    "Range RMSE vs Number of Laser Shots\n"
    f"Signal level: {selected_signal} photons/shot"
)

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/shot_count_rmse.png",
    dpi=300
)

plt.show()


# ============================================================
# 9. PLOT STANDARD DEVIATION VS NUMBER OF LASER SHOTS
# ============================================================

plt.figure(figsize=(10, 6))

for method in methods:

    plt.plot(
        SHOT_COUNTS,
        results[method]["std"][selected_index],
        marker="o",
        label=method
    )

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Number of laser shots")
plt.ylabel("Range standard deviation (m)")

plt.title(
    "Range Precision vs Number of Laser Shots\n"
    f"Signal level: {selected_signal} photons/shot"
)

plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/shot_count_precision.png",
    dpi=300
)

plt.show()


# ============================================================
# 10. PLOT BIAS VS NUMBER OF LASER SHOTS
# ============================================================

plt.figure(figsize=(10, 6))

for method in methods:

    plt.plot(
        SHOT_COUNTS,
        results[method]["bias"][selected_index],
        marker="o",
        label=method
    )

plt.axhline(0, color="black", linestyle="--")

plt.xscale("log")

plt.xlabel("Number of laser shots")
plt.ylabel("Mean range bias (m)")

plt.title(
    "Range Bias vs Number of Laser Shots\n"
    f"Signal level: {selected_signal} photons/shot"
)

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/shot_count_bias.png",
    dpi=300
)

plt.show()

print("\nShot-count analysis completed.")
print("Three plots saved in the project root directory.")
