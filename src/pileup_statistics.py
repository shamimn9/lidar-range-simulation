
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# LiDAR PHOTON PILE-UP: MONTE CARLO STATISTICAL ANALYSIS
# ============================================================

# System parameters
C = 299792458.0                 # Speed of light (m/s)
TRUE_DISTANCE = 100.0           # Target distance (m)
TRUE_RETURN_TIME = 2 * TRUE_DISTANCE / C  # Round-trip time (s)

# Simulation parameters
SIGNAL_LEVELS = [0.05, 0.1, 0.2, 0.5, 1, 2, 5]
BACKGROUND_RATE = 0.05          # Background photons per ns
N_SHOTS = 1000                  # Laser shots per experiment
N_REPEATS = 100                 # Independent experiments

# Time axis
TIME_MIN_NS = 0.0
TIME_MAX_NS = 800.0
DT_NS = 0.1

time_ns = np.arange(TIME_MIN_NS, TIME_MAX_NS, DT_NS)
true_time_ns = TRUE_RETURN_TIME * 1e9

# Gaussian laser return pulse
PULSE_WIDTH_NS = 1.0
PULSE_SIGMA_NS = PULSE_WIDTH_NS / 2.355

# ============================================================
# GENERATE PHOTON ARRIVALS
# ============================================================

def generate_photons(signal_photons):
    """
    Generate photon arrival times for one laser shot.
    Signal photons follow a Gaussian return pulse.
    Background photons arrive uniformly in time.
    """

    n_signal = np.random.poisson(signal_photons)
    n_background = np.random.poisson(
        BACKGROUND_RATE * (TIME_MAX_NS - TIME_MIN_NS)
    )

    signal_times = np.random.normal(
        true_time_ns,
        PULSE_SIGMA_NS,
        n_signal
    )

    background_times = np.random.uniform(
        TIME_MIN_NS,
        TIME_MAX_NS,
        n_background
    )

    arrivals = np.concatenate((signal_times, background_times))

    arrivals = arrivals[
        (arrivals >= TIME_MIN_NS) &
        (arrivals < TIME_MAX_NS)
    ]

    return np.sort(arrivals)


# ============================================================
# DETECTOR MODELS
# ============================================================

def multi_hit_detector(arrivals):
    """
    Ideal multi-hit detector records every photon.
    """

    return arrivals


def single_hit_detector(arrivals):
    """
    Single-hit detector records only the first photon
    inside the receiver detection gate.
    """

    gate_start = true_time_ns - 5 * PULSE_SIGMA_NS
    gate_end = true_time_ns + 5 * PULSE_SIGMA_NS

    gated_arrivals = arrivals[
        (arrivals >= gate_start) &
        (arrivals <= gate_end)
    ]

    if len(gated_arrivals) == 0:
        return np.array([])

    return np.array([gated_arrivals[0]])


# ============================================================
# RANGE ESTIMATION
# ============================================================

def estimate_range(arrivals):
    """
    Estimate target distance from photon arrival times.
    Use a return window around the expected target return.
    """

    if len(arrivals) == 0:
        return np.nan

    # Select photons close to the expected return pulse
    return_window = arrivals[
        (arrivals >= true_time_ns - 5 * PULSE_SIGMA_NS) &
        (arrivals <= true_time_ns + 5 * PULSE_SIGMA_NS)
    ]

    if len(return_window) == 0:
        return np.nan

    estimated_time_ns = np.mean(return_window)

    estimated_distance = (
        C * estimated_time_ns * 1e-9
    ) / 2

    return estimated_distance


# ============================================================
# MONTE CARLO SIMULATION
# ============================================================

results = {
    "multi_hit": {"bias": [], "rmse": []},
    "single_hit": {"bias": [], "rmse": []}
}

for signal_level in SIGNAL_LEVELS:

    print(f"\nSignal photons per shot: {signal_level}")

    multi_hit_errors = []
    single_hit_errors = []

    for repeat in range(N_REPEATS):

        multi_hit_estimates = []
        single_hit_estimates = []

        for shot in range(N_SHOTS):

            photons = generate_photons(signal_level)

            # Ideal multi-hit detector
            multi_arrivals = multi_hit_detector(photons)
            multi_range = estimate_range(multi_arrivals)

            # Single-hit detector
            single_arrivals = single_hit_detector(photons)
            single_range = estimate_range(single_arrivals)

            if not np.isnan(multi_range):
                multi_hit_estimates.append(multi_range)

            if not np.isnan(single_range):
                single_hit_estimates.append(single_range)

        if len(multi_hit_estimates) > 0:
            multi_hit_errors.append(
                np.mean(multi_hit_estimates) - TRUE_DISTANCE
            )

        if len(single_hit_estimates) > 0:
            single_hit_errors.append(
                np.mean(single_hit_estimates) - TRUE_DISTANCE
            )

    # Calculate statistical performance
    for detector, errors in [
        ("multi_hit", multi_hit_errors),
        ("single_hit", single_hit_errors)
    ]:

        errors = np.array(errors)

        bias = np.mean(errors)
        rmse = np.sqrt(np.mean(errors ** 2))

        results[detector]["bias"].append(bias)
        results[detector]["rmse"].append(rmse)

        print(
            f"{detector}: "
            f"Bias = {bias:.5f} m, "
            f"RMSE = {rmse:.5f} m"
        )


# ============================================================
# PLOT 1: RANGE BIAS
# ============================================================

plt.figure(figsize=(9, 6))

plt.semilogx(
    SIGNAL_LEVELS,
    results["multi_hit"]["bias"],
    "o-",
    label="Ideal multi-hit detector"
)

plt.semilogx(
    SIGNAL_LEVELS,
    results["single_hit"]["bias"],
    "s-",
    label="Single-hit detector"
)

plt.axhline(0, color="black", linestyle="--")

plt.xlabel("Signal photons per laser shot")
plt.ylabel("Range bias (m)")
plt.title("Effect of Photon Pile-Up on LiDAR Range Bias")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/pileup_range_bias.png", dpi=300)
plt.show()


# ============================================================
# PLOT 2: RANGE RMSE
# ============================================================

plt.figure(figsize=(9, 6))

plt.semilogx(
    SIGNAL_LEVELS,
    results["multi_hit"]["rmse"],
    "o-",
    label="Ideal multi-hit detector"
)

plt.semilogx(
    SIGNAL_LEVELS,
    results["single_hit"]["rmse"],
    "s-",
    label="Single-hit detector"
)

plt.xlabel("Signal photons per laser shot")
plt.ylabel("Range RMSE (m)")
plt.title("LiDAR Range Accuracy Under Photon Pile-Up")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("results/pileup_range_rmse.png", dpi=300)
plt.show()

print("\nSimulation completed.")
