
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. SIMULATION PARAMETERS
# ============================================================

C = 299792458

TRUE_DISTANCE = 100.0
TRUE_TIME_NS = (2 * TRUE_DISTANCE / C) * 1e9

SIGNAL_LEVEL = 5.0
BACKGROUND_RATE = 0.05

DETECTOR_PDE = 0.25

N_SHOTS = 10000
N_REPEATS = 100

# Transmitted/received optical pulse width
PULSE_FWHM_NS = 1.0
PULSE_SIGMA_NS = PULSE_FWHM_NS / 2.355

# Detector timing jitter values in picoseconds (FWHM)
JITTER_VALUES_PS = [0, 50, 100, 200]

BIN_WIDTH_NS = 0.1

rng = np.random.default_rng(seed=42)


# ============================================================
# 2. CALCULATE EFFECTIVE TIMING RESPONSE
# ============================================================

def calculate_effective_sigma(jitter_ps):

    jitter_ns = jitter_ps / 1000.0

    jitter_sigma_ns = jitter_ns / 2.355

    effective_sigma_ns = np.sqrt(
        PULSE_SIGMA_NS**2 + jitter_sigma_ns**2
    )

    return effective_sigma_ns


# Use a common time window for all detector cases
MAX_SIGMA_NS = calculate_effective_sigma(
    max(JITTER_VALUES_PS)
)

GATE_START_NS = TRUE_TIME_NS - 5 * MAX_SIGMA_NS
GATE_END_NS = TRUE_TIME_NS + 5 * MAX_SIGMA_NS

BIN_EDGES = np.arange(
    GATE_START_NS,
    GATE_END_NS + BIN_WIDTH_NS,
    BIN_WIDTH_NS
)

BIN_CENTRES = (
    BIN_EDGES[:-1] + BIN_EDGES[1:]
) / 2


# ============================================================
# 3. GENERATE EXPECTED PHOTON RATES
# ============================================================

def calculate_bin_rates(jitter_ps):

    effective_sigma_ns = calculate_effective_sigma(
        jitter_ps
    )

    gaussian_pdf = (
        np.exp(
            -0.5 * (
                (BIN_CENTRES - TRUE_TIME_NS)
                / effective_sigma_ns
            ) ** 2
        )
        / (
            effective_sigma_ns * np.sqrt(2 * np.pi)
        )
    )

    signal_rates = (
        DETECTOR_PDE
        * SIGNAL_LEVEL
        * gaussian_pdf
        * BIN_WIDTH_NS
    )

    background_rates = (
        DETECTOR_PDE
        * BACKGROUND_RATE
        * BIN_WIDTH_NS
        * np.ones(len(BIN_CENTRES))
    )

    return signal_rates, background_rates


# ============================================================
# 4. GENERATE DETECTED PHOTON HISTOGRAM
# ============================================================

def generate_histogram(jitter_ps):

    signal_rates, background_rates = (
        calculate_bin_rates(jitter_ps)
    )

    total_rates = signal_rates + background_rates

    detected_histogram = rng.poisson(
        N_SHOTS * total_rates
    )

    return (
        detected_histogram,
        signal_rates,
        background_rates
    )


# ============================================================
# 5. RANGE ESTIMATION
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
# 6. MONTE CARLO ANALYSIS
# ============================================================

results = {}

mean_histograms = {}

print("\nDETECTOR TIMING JITTER COMPARISON")
print("=" * 65)

print(f"True target distance: {TRUE_DISTANCE:.3f} m")
print(f"Signal photons per shot: {SIGNAL_LEVEL:.2f}")
print(f"Background rate: {BACKGROUND_RATE:.3f} photons/ns")
print(f"Detector PDE: {DETECTOR_PDE * 100:.1f}%")
print(f"Laser shots per experiment: {N_SHOTS}")
print(f"Independent experiments: {N_REPEATS}")


for jitter_ps in JITTER_VALUES_PS:

    print(f"\nTesting detector jitter: {jitter_ps} ps")

    range_estimates = []
    histograms = []

    for repeat in range(N_REPEATS):

        histogram, signal_rates, background_rates = (
            generate_histogram(jitter_ps)
        )

        # Subtract the known expected background.
        expected_background = (
            N_SHOTS * background_rates
        )

        signal_histogram = np.maximum(
            histogram - expected_background,
            0
        )

        estimated_distance = estimate_range(
            signal_histogram
        )

        range_estimates.append(estimated_distance)

        histograms.append(histogram)

    range_estimates = np.array(range_estimates)

    valid_estimates = range_estimates[
        np.isfinite(range_estimates)
    ]

    errors = valid_estimates - TRUE_DISTANCE

    bias = np.mean(errors)

    precision = (
        np.std(errors, ddof=1)
        if len(errors) > 1
        else np.nan
    )

    rmse = np.sqrt(np.mean(errors**2))

    results[jitter_ps] = {
        "bias": bias,
        "precision": precision,
        "rmse": rmse,
        "estimates": valid_estimates
    }

    mean_histograms[jitter_ps] = np.mean(
        histograms,
        axis=0
    )

    print(f"Mean range bias: {bias:.6f} m")
    print(f"Range precision: {precision:.6f} m")
    print(f"Range RMSE: {rmse:.6f} m")


# ============================================================
# 7. PRINT PERFORMANCE TABLE
# ============================================================

print("\n")
print("=" * 75)
print("DETECTOR TIMING JITTER PERFORMANCE")
print("=" * 75)

print(
    f"{'Jitter (ps)':>15}"
    f"{'Bias (m)':>18}"
    f"{'Precision (m)':>18}"
    f"{'RMSE (m)':>18}"
)

print("-" * 75)

for jitter_ps in JITTER_VALUES_PS:

    result = results[jitter_ps]

    print(
        f"{jitter_ps:>15}"
        f"{result['bias']:>18.6f}"
        f"{result['precision']:>18.6f}"
        f"{result['rmse']:>18.6f}"
    )


# ============================================================
# 8. PLOT PHOTON HISTOGRAMS
# ============================================================

plt.figure(figsize=(11, 6))

for jitter_ps in JITTER_VALUES_PS:

    plt.plot(
        BIN_CENTRES,
        mean_histograms[jitter_ps],
        label=f"{jitter_ps} ps jitter"
    )

plt.axvline(
    TRUE_TIME_NS,
    color="black",
    linestyle="--",
    label="True target return"
)

plt.xlabel("Photon arrival time (ns)")
plt.ylabel("Mean detected photons")

plt.title("Effect of Detector Timing Jitter on LiDAR Photon Histogram")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/detector_jitter_histograms.png",
    dpi=300
)

plt.show()


# ============================================================
# 9. PLOT RANGE RMSE
# ============================================================

plt.figure(figsize=(9, 6))

jitter_values = np.array(JITTER_VALUES_PS)

rmse_values = [
    results[j]["rmse"]
    for j in JITTER_VALUES_PS
]

plt.plot(
    jitter_values,
    rmse_values,
    marker="o",
    linewidth=2
)

plt.xlabel("Detector timing jitter (ps FWHM)")
plt.ylabel("Range RMSE (m)")

plt.title("Effect of Detector Timing Jitter on LiDAR Range RMSE")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/detector_jitter_rmse.png",
    dpi=300
)

plt.show()


# ============================================================
# 10. PLOT RANGE ESTIMATION DISTRIBUTIONS
# ============================================================

plt.figure(figsize=(10, 6))

for jitter_ps in JITTER_VALUES_PS:

    plt.hist(
        results[jitter_ps]["estimates"],
        bins=20,
        alpha=0.4,
        label=f"{jitter_ps} ps"
    )

plt.axvline(
    TRUE_DISTANCE,
    color="black",
    linestyle="--",
    label="True distance"
)

plt.xlabel("Estimated distance (m)")
plt.ylabel("Number of experiments")

plt.title("Range Estimation Distribution for Different Detector Jitters")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/detector_jitter_range_distribution.png",
    dpi=300
)

plt.show()


# ============================================================
# 11. COMPLETION
# ============================================================

print("\nSimulation completed.")

print("\nGenerated plots:")
print("1. detector_jitter_histograms.png")
print("2. detector_jitter_rmse.png")
print("3. detector_jitter_range_distribution.png")
