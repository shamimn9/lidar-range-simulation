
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

N_SHOTS = 10000
N_REPEATS = 30

DETECTOR_PDE = 0.25
JITTER_FWHM_NS = 0.10

DEAD_TIMES_NS = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]

PULSE_FWHM_NS = 1.0
PULSE_SIGMA_NS = PULSE_FWHM_NS / 2.355
JITTER_SIGMA_NS = JITTER_FWHM_NS / 2.355

EFFECTIVE_SIGMA_NS = np.sqrt(
    PULSE_SIGMA_NS**2 + JITTER_SIGMA_NS**2
)

GATE_START_NS = TRUE_TIME_NS - 5 * EFFECTIVE_SIGMA_NS
GATE_END_NS = TRUE_TIME_NS + 5 * EFFECTIVE_SIGMA_NS

BIN_WIDTH_NS = 0.1

BIN_EDGES = np.arange(
    GATE_START_NS,
    GATE_END_NS + BIN_WIDTH_NS,
    BIN_WIDTH_NS
)

BIN_CENTRES = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2

# Pulse repetition interval: 10 microseconds (100 kHz)
PULSE_INTERVAL_NS = 10000.0

rng = np.random.default_rng(42)


# ============================================================
# 2. GENERATE PHOTON ARRIVALS
# ============================================================

def generate_photon_events():

    signal_events = []
    background_events = []

    for shot in range(N_SHOTS):

        shot_start = shot * PULSE_INTERVAL_NS

        # Generate signal photons
        n_signal = rng.poisson(SIGNAL_LEVEL)

        signal_times = rng.normal(
            TRUE_TIME_NS,
            PULSE_SIGMA_NS,
            n_signal
        )

        # Generate background photons inside the gate
        gate_duration = GATE_END_NS - GATE_START_NS

        n_background = rng.poisson(
            BACKGROUND_RATE * gate_duration
        )

        background_times = rng.uniform(
            GATE_START_NS,
            GATE_END_NS,
            n_background
        )

        if n_signal > 0:
            signal_events.extend(shot_start + signal_times)

        if n_background > 0:
            background_events.extend(shot_start + background_times)

    signal_events = np.array(signal_events)
    background_events = np.array(background_events)

    # Combine signal and background
    all_events = np.concatenate([
        signal_events,
        background_events
    ])

    # Apply photon detection efficiency (PDE)
    detected_mask = rng.random(len(all_events)) < DETECTOR_PDE
    detected_events = all_events[detected_mask]

    # Apply detector timing jitter
    detected_events += rng.normal(
        0,
        JITTER_SIGMA_NS,
        len(detected_events)
    )

    return np.sort(detected_events)


# ============================================================
# 3. APPLY DETECTOR DEAD TIME
# ============================================================

def apply_dead_time(events, dead_time_ns):

    if len(events) == 0:
        return np.array([])

    accepted = []
    last_detection_time = -np.inf

    for event_time in events:

        if event_time >= last_detection_time + dead_time_ns:

            accepted.append(event_time)
            last_detection_time = event_time

    return np.array(accepted)


# ============================================================
# 4. BUILD DETECTED PHOTON HISTOGRAM
# ============================================================

def build_histogram(detected_events):

    relative_times = detected_events % PULSE_INTERVAL_NS

    # Keep only photons inside the receiver gate
    in_gate = (
        (relative_times >= GATE_START_NS)
        & (relative_times <= GATE_END_NS)
    )

    relative_times = relative_times[in_gate]

    histogram, _ = np.histogram(
        relative_times,
        bins=BIN_EDGES
    )

    return histogram


# ============================================================
# 5. ESTIMATE RANGE
# ============================================================

def estimate_range(histogram):

    total_counts = np.sum(histogram)

    if total_counts == 0:
        return np.nan

    estimated_time_ns = (
        np.sum(histogram * BIN_CENTRES) / total_counts
    )

    return C * estimated_time_ns * 1e-9 / 2


# ============================================================
# 6. MONTE CARLO SIMULATION
# ============================================================

results = {}
example_histograms = {}

for dead_time in DEAD_TIMES_NS:

    print(f"Simulating dead time: {dead_time:.2f} ns")

    range_estimates = []
    detected_counts = []
    histograms = []

    for repeat in range(N_REPEATS):

        photon_events = generate_photon_events()

        detected_events = apply_dead_time(
            photon_events,
            dead_time
        )

        histogram = build_histogram(detected_events)

        estimated_distance = estimate_range(histogram)

        range_estimates.append(estimated_distance)
        detected_counts.append(np.sum(histogram))
        histograms.append(histogram)

    range_estimates = np.array(range_estimates)
    detected_counts = np.array(detected_counts)

    valid = np.isfinite(range_estimates)

    errors = range_estimates[valid] - TRUE_DISTANCE

    bias = np.mean(errors)
    precision = np.std(errors, ddof=1) if len(errors) > 1 else np.nan
    rmse = np.sqrt(np.mean(errors**2))

    results[dead_time] = {
        "bias": bias,
        "precision": precision,
        "rmse": rmse,
        "mean_counts": np.mean(detected_counts)
    }

    example_histograms[dead_time] = np.mean(
        histograms,
        axis=0
    )


# ============================================================
# 7. PRINT RESULTS
# ============================================================

print("\nCOMBINED DETECTOR MODEL")
print("=" * 75)

print(f"PDE: {DETECTOR_PDE * 100:.1f}%")
print(f"Timing jitter: {JITTER_FWHM_NS * 1000:.1f} ps FWHM")
print(f"Signal photons per shot: {SIGNAL_LEVEL:.2f}")
print(f"Background rate: {BACKGROUND_RATE:.3f} photons/ns")
print(f"Monte Carlo experiments: {N_REPEATS}")

print("\nDead time | Mean counts | Bias (m) | Precision (m) | RMSE (m)")
print("-" * 75)

for dead_time, values in results.items():

    print(
        f"{dead_time:8.2f} | "
        f"{values['mean_counts']:11.1f} | "
        f"{values['bias']:8.5f} | "
        f"{values['precision']:13.5f} | "
        f"{values['rmse']:8.5f}"
    )


# ============================================================
# 8. PLOT PHOTON HISTOGRAMS
# ============================================================

plt.figure(figsize=(10, 5))

for dead_time in DEAD_TIMES_NS:

    plt.plot(
        BIN_CENTRES,
        example_histograms[dead_time],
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

plt.title("Combined Detector Effects on LiDAR Photon Histogram")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig("results/combined_detector_histograms.png", dpi=300)
plt.show()


# ============================================================
# 9. PLOT RANGE RMSE
# ============================================================

rmse_values = [
    results[d]["rmse"] for d in DEAD_TIMES_NS
]

plt.figure(figsize=(8, 5))

plt.plot(
    DEAD_TIMES_NS,
    rmse_values,
    marker="o"
)

plt.xlabel("Detector dead time (ns)")
plt.ylabel("Range RMSE (m)")

plt.title("Combined Detector Effects on LiDAR Range RMSE")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("results/combined_detector_rmse.png", dpi=300)
plt.show()


# ============================================================
# 10. PLOT RANGE BIAS
# ============================================================

bias_values = [
    results[d]["bias"] for d in DEAD_TIMES_NS
]

plt.figure(figsize=(8, 5))

plt.plot(
    DEAD_TIMES_NS,
    bias_values,
    marker="o"
)

plt.axhline(0, color="black", linestyle="--")

plt.xlabel("Detector dead time (ns)")
plt.ylabel("Mean range bias (m)")

plt.title("Combined Detector Effects on LiDAR Range Bias")

plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig("results/combined_detector_bias.png", dpi=300)
plt.show()


print("\nGenerated plots:")
print("1. combined_detector_histograms.png")
print("2. combined_detector_rmse.png")
print("3. combined_detector_bias.png")
print("\nSimulation completed.")
