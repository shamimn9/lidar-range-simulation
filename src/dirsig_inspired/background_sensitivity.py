"""
Stage 7: Background sensitivity and constant-false-alarm analysis.

This module evaluates target detection under increasing uniform Poisson
background rates. For each background rate, it selects the smallest
integer count threshold whose analytical full-acquisition-window Pfa
does not exceed the requested Pfa target. Detection probability is then
estimated using independent signal-plus-background Monte Carlo trials.

Assumptions:
- Uniform Poisson background.
- Independent time-bin background counts.
- Gaussian signal arrival-time distribution.
- Pulse width and detector timing jitter combine in quadrature.
- No detector dead time, afterpulsing, pile-up, or background gradients.
- The target range/time is known, so detection is evaluated in a target gate.
"""

from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson


# ============================================================
# CONFIGURATION
# ============================================================

ACQUISITION_START_NS = 0.0
ACQUISITION_END_NS = 4000.0

BIN_WIDTH_NS = 0.1

PULSE_FWHM_NS = 2.0
DETECTOR_JITTER_NS = 0.15

BACKGROUND_RATES = [0.02, 0.1, 0.5, 1.0, 2.0, 5.0]

TARGET_PFA = 0.01
N_TRIALS = 500
TARGET_WINDOW_HALF_WIDTH_NS = 5.0
RANDOM_SEED = 789

PULSE_SIGMA_NS = PULSE_FWHM_NS / 2.354820045
TOTAL_SIGMA_NS = np.sqrt(
    PULSE_SIGMA_NS**2 + DETECTOR_JITTER_NS**2
)

ACQUISITION_DURATION_NS = (
    ACQUISITION_END_NS - ACQUISITION_START_NS
)

NUMBER_OF_ACQUISITION_BINS = int(
    round(ACQUISITION_DURATION_NS / BIN_WIDTH_NS)
)

# The file is expected at:
# project_root/src/dirsig_inspired/background_sensitivity.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "results" / "dirsig_inspired"


# ============================================================
# FALSE-ALARM PROBABILITY
# ============================================================

def calculate_false_alarm_probability(background_rate, threshold):
    """
    Probability of at least one background-only threshold crossing
    anywhere in the complete acquisition window.

    A bin triggers when its count is >= threshold.
    """
    if background_rate < 0:
        raise ValueError("background_rate must be non-negative.")
    if threshold < 1:
        raise ValueError("threshold must be at least 1.")

    mean_background_per_bin = background_rate * BIN_WIDTH_NS

    probability_one_bin = poisson.sf(
        threshold - 1,
        mean_background_per_bin
    )

    if probability_one_bin <= 0.0:
        return 0.0
    if probability_one_bin >= 1.0:
        return 1.0

    probability_false_alarm = -np.expm1(
        NUMBER_OF_ACQUISITION_BINS
        * np.log1p(-probability_one_bin)
    )

    return float(np.clip(probability_false_alarm, 0.0, 1.0))


def calculate_target_window_false_alarm_probability(
    background_rate,
    threshold
):
    """Background-only Pfa in the target gate, not the full acquisition."""
    number_of_gate_bins = int(
        round(
            (2.0 * TARGET_WINDOW_HALF_WIDTH_NS)
            / BIN_WIDTH_NS
        )
    )

    mean_background_per_bin = background_rate * BIN_WIDTH_NS
    probability_one_bin = poisson.sf(
        threshold - 1,
        mean_background_per_bin
    )

    if probability_one_bin <= 0.0:
        return 0.0
    if probability_one_bin >= 1.0:
        return 1.0

    return float(
        -np.expm1(
            number_of_gate_bins * np.log1p(-probability_one_bin)
        )
    )


def calibrate_threshold(background_rate, target_pfa=TARGET_PFA):
    """
    Select the smallest integer threshold whose full-window analytical
    Pfa is <= target_pfa. Because the threshold is integer-valued, the
    achieved Pfa may be lower than the requested target.
    """
    if not 0.0 < target_pfa < 1.0:
        raise ValueError("target_pfa must be between 0 and 1.")

    threshold = 1
    while threshold < 10000:
        pfa = calculate_false_alarm_probability(
            background_rate,
            threshold
        )
        if pfa <= target_pfa:
            return threshold, pfa
        threshold += 1

    raise RuntimeError(
        "Could not find a threshold below the safety limit of 10000."
    )


# ============================================================
# TARGET-WINDOW DETECTION PROBABILITY
# ============================================================

def calculate_detection_probability(
    photon_results,
    background_rate,
    threshold,
    trials=N_TRIALS,
    random_seed=RANDOM_SEED
):
    """
    Estimate Pd using independent signal-plus-background trials.

    Each valid hit contributes `trials` independent pulse realizations.
    A trial is detected if at least one bin in the target gate reaches
    the calibrated count threshold.
    """
    if trials < 1:
        raise ValueError("trials must be at least 1.")

    rng = np.random.default_rng(random_seed)

    bin_edges = np.arange(
        -TARGET_WINDOW_HALF_WIDTH_NS,
        TARGET_WINDOW_HALF_WIDTH_NS + BIN_WIDTH_NS * 0.5,
        BIN_WIDTH_NS
    )
    number_of_bins = len(bin_edges) - 1

    mean_background_per_bin = background_rate * BIN_WIDTH_NS

    detected_trials = 0
    total_trials = 0
    valid_targets = 0

    for item in photon_results:
        true_range = item.get("range_m", np.nan)
        expected_signal_photons = item.get("expected_photons", np.nan)

        if (
            not np.isfinite(true_range)
            or not np.isfinite(expected_signal_photons)
            or expected_signal_photons <= 0
        ):
            continue

        valid_targets += 1

        for _ in range(trials):
            signal_count = rng.poisson(expected_signal_photons)

            signal_offsets = rng.normal(
                loc=0.0,
                scale=TOTAL_SIGMA_NS,
                size=signal_count
            )

            signal_histogram, _ = np.histogram(
                signal_offsets,
                bins=bin_edges
            )

            background_histogram = rng.poisson(
                mean_background_per_bin,
                size=number_of_bins
            )

            combined_histogram = (
                signal_histogram + background_histogram
            )

            if np.max(combined_histogram) >= threshold:
                detected_trials += 1

            total_trials += 1

    if total_trials == 0:
        return {
            "detection_probability": np.nan,
            "pd_ci_lower": np.nan,
            "pd_ci_upper": np.nan,
            "valid_target_returns": 0,
            "total_trials": 0
        }

    pd_value = detected_trials / total_trials

    # 95% Wilson score interval for the Monte Carlo estimate.
    z = 1.959963984540054
    denominator = 1.0 + z**2 / total_trials
    centre = (
        pd_value + z**2 / (2.0 * total_trials)
    ) / denominator
    half_width = (
        z
        * np.sqrt(
            pd_value * (1.0 - pd_value) / total_trials
            + z**2 / (4.0 * total_trials**2)
        )
        / denominator
    )

    return {
        "detection_probability": float(pd_value),
        "pd_ci_lower": float(max(0.0, centre - half_width)),
        "pd_ci_upper": float(min(1.0, centre + half_width)),
        "valid_target_returns": valid_targets,
        "total_trials": total_trials
    }


# ============================================================
# RUN STAGE 7
# ============================================================

def run_sensitivity_analysis(photon_results):
    """
    Run the background sweep at a fixed full-acquisition Pfa target.

    Returns one result row per background rate. The function name and
    argument are retained for compatibility with the main simulation.
    """
    results = []

    print("\nSTAGE 7: BACKGROUND SENSITIVITY / CONSTANT-PFA ANALYSIS")
    print("=" * 112)
    print(f"Target full-acquisition Pfa: {TARGET_PFA:.2%}")
    print(
        f"{'Background':>13}"
        f"{'Threshold':>12}"
        f"{'Pd':>12}"
        f"{'Pd 95% CI':>23}"
        f"{'Full Pfa':>14}"
    )
    print("-" * 112)

    for rate_index, background_rate in enumerate(BACKGROUND_RATES):
        threshold, full_pfa = calibrate_threshold(
            background_rate,
            TARGET_PFA
        )

        pd_result = calculate_detection_probability(
            photon_results=photon_results,
            background_rate=background_rate,
            threshold=threshold,
            trials=N_TRIALS,
            random_seed=RANDOM_SEED + rate_index * 10000
        )

        target_gate_pfa = calculate_target_window_false_alarm_probability(
            background_rate,
            threshold
        )

        result = {
            "background_rate": background_rate,
            "threshold": threshold,
            "target_pfa": TARGET_PFA,
            "detection_probability": pd_result["detection_probability"],
            "pd_ci_lower": pd_result["pd_ci_lower"],
            "pd_ci_upper": pd_result["pd_ci_upper"],
            "false_alarm_probability": full_pfa,
            "target_window_false_alarm_probability": target_gate_pfa,
            "valid_target_returns": pd_result["valid_target_returns"],
            "total_trials": pd_result["total_trials"]
        }

        results.append(result)

        ci_text = (
            f"[{result['pd_ci_lower']:.3f}, "
            f"{result['pd_ci_upper']:.3f}]"
            if np.isfinite(result["pd_ci_lower"])
            else "not available"
        )

        print(
            f"{background_rate:>13.3f}"
            f"{threshold:>12d}"
            f"{result['detection_probability']:>12.4f}"
            f"{ci_text:>23}"
            f"{full_pfa:>14.6g}"
        )

    print("-" * 112)
    print(
        "Note: thresholds are integer counts per bin. "
        "Achieved Pfa can be below the requested 1% because of "
        "the discrete threshold."
    )

    return results


# ============================================================
# PLOT DETECTION PROBABILITY
# ============================================================

def plot_detection_probability(results, save_path=None):
    if save_path is None:
        save_path = RESULTS_DIR / "stage7_detection_probability.png"

    rates = [item["background_rate"] for item in results]
    pd_values = [item["detection_probability"] for item in results]
    lower = [item["pd_ci_lower"] for item in results]
    upper = [item["pd_ci_upper"] for item in results]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.errorbar(
        rates,
        pd_values,
        yerr=[
            np.asarray(pd_values) - np.asarray(lower),
            np.asarray(upper) - np.asarray(pd_values)
        ],
        marker="o",
        linewidth=2,
        capsize=4,
        label=f"Pd at full-window Pfa ≤ {TARGET_PFA:.0%}"
    )

    ax.set_xscale("log")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Background rate (photons/ns)")
    ax.set_ylabel("Detection probability (Pd)")
    ax.set_title("Detection Probability at a Controlled False-Alarm Rate")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print("\nDetection probability plot saved:", save_path)
    plt.show()


# ============================================================
# PLOT FALSE-ALARM PROBABILITY
# ============================================================

def plot_false_alarm_probability(results, save_path=None):
    if save_path is None:
        save_path = RESULTS_DIR / "stage7_false_alarm_probability.png"

    rates = [item["background_rate"] for item in results]
    full_pfa = [item["false_alarm_probability"] for item in results]
    gate_pfa = [
        item["target_window_false_alarm_probability"]
        for item in results
    ]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        rates,
        full_pfa,
        marker="s",
        linewidth=2,
        label="Full acquisition window"
    )
    ax.plot(
        rates,
        gate_pfa,
        marker="^",
        linewidth=2,
        label="Target gate only"
    )
    ax.axhline(
        TARGET_PFA,
        linestyle="--",
        linewidth=1.5,
        label=f"Requested full-window Pfa = {TARGET_PFA:.0%}"
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Background rate (photons/ns)")
    ax.set_ylabel("False-alarm probability (Pfa)")
    ax.set_title("False-Alarm Probability with Calibrated Thresholds")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print("\nFalse-alarm probability plot saved:", save_path)
    plt.show()


# ============================================================
# PLOT CALIBRATED THRESHOLD
# ============================================================

def plot_calibrated_threshold(results, save_path=None):
    if save_path is None:
        save_path = RESULTS_DIR / "stage7_calibrated_threshold.png"

    rates = [item["background_rate"] for item in results]
    thresholds = [item["threshold"] for item in results]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.step(rates, thresholds, where="mid", linewidth=2, marker="o")

    ax.set_xscale("log")
    ax.set_xlabel("Background rate (photons/ns)")
    ax.set_ylabel("Selected count threshold (photons/bin)")
    ax.set_title("Calibrated Detection Threshold versus Background Intensity")
    ax.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    print("\nCalibrated-threshold plot saved:", save_path)
    plt.show()


# ============================================================
# SAVE RESULTS
# ============================================================

def save_sensitivity_results(results, save_path=None):
    if save_path is None:
        save_path = RESULTS_DIR / "stage7_sensitivity_results.csv"

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    if not results:
        raise ValueError("No Stage 7 results to save.")

    fields = list(results[0].keys())

    with save_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)

    print("Sensitivity results saved:", save_path)


# ============================================================
# OPTIONAL STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":
    print(
        "This module is designed to be called by the main LiDAR "
        "simulation with photon_results from the photon-return stage."
    )
    print("No photon_results were supplied; Stage 7 was not executed.")
