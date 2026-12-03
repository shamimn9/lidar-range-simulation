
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

N_SHOTS = 5000
N_REPEATS = 50

PULSE_FWHM_NS = 1.0
SIGMA_NS = PULSE_FWHM_NS / 2.355

# Detector characteristics
DETECTOR_PDE = 0.25
DETECTOR_JITTER_FWHM_NS = 0.30

DETECTOR_JITTER_SIGMA_NS = (
    DETECTOR_JITTER_FWHM_NS / 2.355
)

EFFECTIVE_SIGMA_NS = np.sqrt(
    SIGMA_NS**2 + DETECTOR_JITTER_SIGMA_NS**2
)

# Dead time values to investigate
DEAD_TIMES_NS = [
    0.0, 0.1, 0.25, 0.5, 1.0, 2.0
]

# Simulation time window
GATE_START_NS = TRUE_TIME_NS - 5 * EFFECTIVE_SIGMA_NS
GATE_END_NS = TRUE_TIME_NS + 5 * EFFECTIVE_SIGMA_NS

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
# 2. GENERATE PHOTON ARRIVALS
# ============================================================

def generate_photon_arrivals():

    # Expected detected signal photons per shot
    detected_signal_mean = (
        DETECTOR_PDE * SIGNAL_LEVEL
    )

    # Expected detected background photons per shot
    detected_background_mean = (
        DETECTOR_PDE
        * BACKGROUND_RATE
        * (GATE_END_NS - GATE_START_NS)
    )

    signal_counts = rng.poisson(
        detected_signal_mean,
        N_SHOTS
    )

    background_counts = rng.poisson(
        detected_background_mean,
        N_SHOTS
    )

    # Generate signal photon arrival times
    signal_times = rng.normal(
        TRUE_TIME_NS,
        EFFECTIVE_SIGMA_NS,
        np.sum(signal_counts)
    )

    signal_shot_ids = np.repeat(
        np.arange(N_SHOTS),
        signal_counts
    )

    # Generate background photon arrival times
    background_times = rng.uniform(
        GATE_START_NS,
        GATE_END_NS,
        np.sum(background_counts)
    )

    background_shot_ids = np.repeat(
        np.arange(N_SHOTS),
        background_counts
    )

    # Combine signal and background photons
    arrival_times = np.concatenate([
        signal_times,
        background_times
    ])

    shot_ids = np.concatenate([
        signal_shot_ids,
        background_shot_ids
    ])

    # Keep photons inside the detector gate
    valid = (
        (arrival_times >= GATE_START_NS)
        & (arrival_times < GATE_END_NS)
    )

    arrival_times = arrival_times[valid]
    shot_ids = shot_ids[valid]

    return arrival_times, shot_ids


# ============================================================
# 3. APPLY DETECTOR DEAD TIME
# ============================================================

def apply_detector_dead_time(
    arrival_times,
    shot_ids,
    dead_time_ns
):

    # Sort photons by laser shot and arrival time
    order = np.lexsort((
        arrival_times,
        shot_ids
    ))

    sorted_times = arrival_times[order]
    sorted_shots = shot_ids[order]

    accepted_times = []

    current_shot = -1
    last_detection_time = -np.inf

    for shot_id, photon_time in zip(
        sorted_shots,
        sorted_times
    ):

        # Assume the detector has recovered before
        # the next laser shot begins.
        if shot_id != current_shot:
            current_shot = shot_id
            last_detection_time = -np.inf

        # Accept the photon only if the detector
        # has recovered from its previous detection.
        if (
            photon_time - last_detection_time
            >= dead_time_ns
        ):

            accepted_times.append(photon_time)

            last_detection_time = photon_time

    return np.array(accepted_times)


# ============================================================
# 4. RANGE ESTIMATION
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
# 5. MONTE CARLO SIMULATION
# ============================================================

results = {}

print("\nLIDAR DETECTOR DEAD-TIME SIMULATION")
print("=" * 60)

print(f"True target distance: {TRUE_DISTANCE:.2f} m")
print(f"Signal level: {SIGNAL_LEVEL:.2f} photons/shot")
print(f"Background rate: {BACKGROUND_RATE:.3f} photons/ns")
print(f"Detector PDE: {DETECTOR_PDE * 100:.1f}%")
print(f"Timing jitter: {DETECTOR_JITTER_FWHM_NS:.0f} ps FWHM")
print(f"Shots per experiment: {N_SHOTS}")
print(f"Independent experiments: {N_REPEATS}")

for dead_time in DEAD_TIMES_NS:

    print(
        f"\nSimulating dead time: {dead_time:.2f} ns"
    )

    range_estimates = []
    detected_counts = []
    experiment_histograms = []

    for repeat in range(N_REPEATS):

        # Generate the same type of incident photon events
        arrival_times, shot_ids = (
            generate_photon_arrivals()
        )

        # Apply the detector dead time
        detected_times = apply_detector_dead_time(
            arrival_times,
            shot_ids,
            dead_time
        )

        # Create detected photon histogram
        histogram, _ = np.histogram(
            detected_times,
            bins=BIN_EDGES
        )

        # Estimate target distance
        estimated_distance = estimate_range(
            histogram
        )

        if np.isfinite(estimated_distance):
            range_estimates.append(
                estimated_distance
            )

        detected_counts.append(
            len(detected_times)
        )

        experiment_histograms.append(
            histogram
        )

    range_estimates = np.array(range_estimates)

    errors = range_estimates - TRUE_DISTANCE

    bias = np.mean(errors)

    precision = np.std(
        errors,
        ddof=1
    )

    rmse = np.sqrt(
        np.mean(errors**2)
    )

    mean_detected = np.mean(detected_counts)

    mean_histogram = np.mean(
        experiment_histograms,
        axis=0
    )

    results[dead_time] = {
        "bias": bias,
        "precision": precision,
        "rmse": rmse,
        "detected_counts": mean_detected,
        "histogram": mean_histogram,
        "range_estimates": range_estimates
    }

    print(
        f"Mean detected photons: {mean_detected:.1f}"
    )

    print(
        f"Range bias: {bias:.6f} m"
    )

    print(
        f"Range precision: {precision:.6f} m"
    )

    print(
        f"Range RMSE: {rmse:.6f} m"
    )


# ============================================================
# 6. PRINT PERFORMANCE TABLE
# ============================================================

print("\n")
print("=" * 85)
print("DETECTOR DEAD-TIME PERFORMANCE")
print("=" * 85)

print(
    f"{'Dead time (ns)':>16}"
    f"{'Mean photons':>16}"
    f"{'Bias (m)':>16}"
    f"{'Precision (m)':>18}"
    f"{'RMSE (m)':>16}"
)

print("-" * 85)

for dead_time in DEAD_TIMES_NS:

    result = results[dead_time]

    print(
        f"{dead_time:>16.2f}"
        f"{result['detected_counts']:>16.1f}"
        f"{result['bias']:>16.6f}"
        f"{result['precision']:>18.6f}"
        f"{result['rmse']:>16.6f}"
    )


# ============================================================
# 7. PLOT DETECTED PHOTON HISTOGRAMS
# ============================================================

plt.figure(figsize=(11, 6))

for dead_time in DEAD_TIMES_NS:

    plt.plot(
        BIN_CENTRES,
        results[dead_time]["histogram"],
        label=f"{dead_time:.2f} ns dead time"
    )

plt.axvline(
    TRUE_TIME_NS,
    color="black",
    linestyle="--",
    label="True target return"
)

plt.xlabel("Photon arrival time (ns)")
plt.ylabel("Mean detected photons")

plt.title("Effect of Detector Dead Time on LiDAR Photon Histogram")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    "results/detector_dead_time_histogram.png",
    dpi=300
)

plt.show()


# ============================================================
# 8. PLOT DETECTED PHOTON COUNTS
# ============================================================

mean_counts = [
    results[d]["detected_counts"]
    for d in DEAD_TIMES_NS
]

plt.figure(figsize=(9, 5))

plt.plot(
    DEAD_TIMES_NS,
    mean_counts,
    marker="o"
)

plt.xlabel("Detector dead time (ns)")
plt.ylabel("Mean detected photons per experiment")

plt.title("Effect of Dead Time on Detected Photon Counts")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/detector_dead_time_counts.png",
    dpi=300
)

plt.show()


# ============================================================
# 9. PLOT RANGE RMSE
# ============================================================

rmse_values = [
    results[d]["rmse"]
    for d in DEAD_TIMES_NS
]

plt.figure(figsize=(9, 5))

plt.plot(
    DEAD_TIMES_NS,
    rmse_values,
    marker="o"
)

plt.xlabel("Detector dead time (ns)")
plt.ylabel("Range RMSE (m)")

plt.title("Effect of Detector Dead Time on Range RMSE")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/detector_dead_time_rmse.png",
    dpi=300
)

plt.show()


# ============================================================
# 10. PLOT RANGE BIAS
# ============================================================

bias_values = [
    results[d]["bias"]
    for d in DEAD_TIMES_NS
]

plt.figure(figsize=(9, 5))

plt.plot(
    DEAD_TIMES_NS,
    bias_values,
    marker="o"
)

plt.axhline(
    0,
    color="black",
    linestyle="--"
)

plt.xlabel("Detector dead time (ns)")
plt.ylabel("Mean range bias (m)")

plt.title("Effect of Detector Dead Time on Range Bias")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/detector_dead_time_bias.png",
    dpi=300
)

plt.show()


# ============================================================
# 11. COMPLETION
# ============================================================

print("\nDetector dead-time simulation completed.")

print("\nGenerated plots:")
print("1. detector_dead_time_histogram.png")
print("2. detector_dead_time_counts.png")
print("3. detector_dead_time_rmse.png")
print("4. detector_dead_time_bias.png")
