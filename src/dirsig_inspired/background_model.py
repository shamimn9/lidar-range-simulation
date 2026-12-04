
"""
Stage 6: Background photon simulation and return detection.

The model adds uniformly distributed background photons to
the signal photon stream, then detects returns using a
histogram peak threshold.

This is an idealised photon-counting detector model.
"""

from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt


# ------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------

SPEED_OF_LIGHT = 299792458.0

ACQUISITION_START_NS = 0.0
ACQUISITION_END_NS = 4000.0

BIN_WIDTH_NS = 0.1

PULSE_FWHM_NS = 2.0
DETECTOR_JITTER_NS = 0.15

BACKGROUND_RATE = 0.02  # photons per ns
DETECTION_THRESHOLD = 5  # photons in one histogram bin

RANDOM_SEED = 123


# ------------------------------------------------------------
# SIMULATE SIGNAL + BACKGROUND
# ------------------------------------------------------------

def simulate_background_detection(
    photon_results,
    background_rate=BACKGROUND_RATE,
    threshold=DETECTION_THRESHOLD,
    random_seed=RANDOM_SEED
):
    rng = np.random.default_rng(random_seed)

    bin_edges = np.arange(
        ACQUISITION_START_NS,
        ACQUISITION_END_NS + BIN_WIDTH_NS,
        BIN_WIDTH_NS
    )

    bin_centres = (
        bin_edges[:-1] + bin_edges[1:]
    ) / 2.0

    pulse_sigma = PULSE_FWHM_NS / 2.354820045

    total_sigma = np.sqrt(
        pulse_sigma**2 + DETECTOR_JITTER_NS**2
    )

    output = []

    for item in photon_results:

        true_range = item["range_m"]
        signal_count = int(item["detected_photons"])

        if not np.isfinite(true_range) or signal_count <= 0:

            output.append({
                **item,
                "background_photons": 0,
                "total_photons": 0,
                "peak_bin_count": 0,
                "detected": False,
                "estimated_range_m": np.nan,
                "range_error_m": np.nan,
                "histogram": np.zeros(len(bin_centres))
            })

            continue

        true_tof = (
            2.0 * true_range / SPEED_OF_LIGHT * 1e9
        )

        # Signal photon arrival times
        signal_times = rng.normal(
            loc=true_tof,
            scale=total_sigma,
            size=signal_count
        )

        # Uniformly distributed background photons
        expected_background = (
            background_rate
            * (ACQUISITION_END_NS - ACQUISITION_START_NS)
        )

        background_count = rng.poisson(expected_background)

        background_times = rng.uniform(
            ACQUISITION_START_NS,
            ACQUISITION_END_NS,
            size=background_count
        )

        # Combine signal and background
        all_times = np.concatenate([
            signal_times,
            background_times
        ])

        # Keep photons inside the acquisition gate
        all_times = all_times[
            (all_times >= ACQUISITION_START_NS)
            & (all_times < ACQUISITION_END_NS)
        ]

        histogram, _ = np.histogram(
            all_times,
            bins=bin_edges
        )

        peak_index = int(np.argmax(histogram))
        peak_count = int(histogram[peak_index])

        detected = peak_count >= threshold

        estimated_range = np.nan
        range_error = np.nan

        if detected:

            # Calculate centroid in a local window around the peak.
            # This avoids including the entire acquisition gate.
            local_mask = (
                np.abs(bin_centres - bin_centres[peak_index])
                <= 2.0
            )

            local_counts = histogram[local_mask]
            local_times = bin_centres[local_mask]

            if np.sum(local_counts) > 0:

                estimated_tof = np.average(
                    local_times,
                    weights=local_counts
                )

                estimated_range = (
                    SPEED_OF_LIGHT
                    * estimated_tof
                    * 1e-9
                    / 2.0
                )

                range_error = estimated_range - true_range

        output.append({
            **item,
            "true_tof_ns": true_tof,
            "background_photons": int(background_count),
            "total_photons": len(all_times),
            "peak_bin_count": peak_count,
            "detected": bool(detected),
            "estimated_range_m": estimated_range,
            "range_error_m": range_error,
            "histogram": histogram,
            "bin_centres_ns": bin_centres
        })

    return output


# ------------------------------------------------------------
# BACKGROUND-ONLY FALSE ALARM TEST
# ------------------------------------------------------------

def estimate_false_alarm_probability(
    background_rate=BACKGROUND_RATE,
    threshold=DETECTION_THRESHOLD,
    trials=1000,
    random_seed=456
):

    rng = np.random.default_rng(random_seed)

    bin_count = int(
        (ACQUISITION_END_NS - ACQUISITION_START_NS)
        / BIN_WIDTH_NS
    )

    mean_per_bin = background_rate * BIN_WIDTH_NS

    false_alarms = 0

    for _ in range(trials):

        background_histogram = rng.poisson(
            mean_per_bin,
            size=bin_count
        )

        if np.max(background_histogram) >= threshold:
            false_alarms += 1

    probability = false_alarms / trials

    return probability, false_alarms, trials


# ------------------------------------------------------------
# PRINT RESULTS
# ------------------------------------------------------------

def print_background_results(results):

    valid = [
        item for item in results
        if np.isfinite(item["range_m"])
    ]

    detected = [
        item for item in valid
        if item["detected"]
    ]

    errors = np.array([
        item["range_error_m"]
        for item in detected
    ])

    print("\nSTAGE 6: BACKGROUND PHOTON DETECTION")
    print("=" * 110)

    print(
        f"{'Line':<7}"
        f"{'Beam':<7}"
        f"{'Material':<16}"
        f"{'Signal':>10}"
        f"{'Background':>13}"
        f"{'Peak bin':>12}"
        f"{'Detected':>12}"
    )

    print("-" * 110)

    for item in valid:

        print(
            f"{item['scan_line']:<7}"
            f"{item['beam_number']:<7}"
            f"{item['material']:<16}"
            f"{item['detected_photons']:>10d}"
            f"{item['background_photons']:>13d}"
            f"{item['peak_bin_count']:>12d}"
            f"{str(item['detected']):>12}"
        )

    print("-" * 110)

    detection_probability = (
        len(detected) / len(valid)
        if valid else 0.0
    )

    print("Valid signal returns:", len(valid))
    print("Detected signal returns:", len(detected))
    print(f"Detection fraction: {detection_probability:.4f}")

    if len(errors) > 0:
        print(f"Mean range error: {np.mean(errors):.5f} m")
        print(f"Range RMSE: {np.sqrt(np.mean(errors**2)):.5f} m")


# ------------------------------------------------------------
# PLOT REPRESENTATIVE HISTOGRAMS
# ------------------------------------------------------------

def plot_background_histograms(results, save_path):

    selected = {}

    for item in results:

        material = item["material"]

        if (
            material != "none"
            and material not in selected
            and np.isfinite(item["range_m"])
        ):
            selected[material] = item

    if not selected:
        print("No valid histograms to plot.")
        return

    fig, axes = plt.subplots(
        len(selected),
        1,
        figsize=(11, 3.5 * len(selected)),
        squeeze=False
    )

    for ax, (material, item) in zip(
        axes[:, 0],
        selected.items()
    ):

        ax.bar(
            item["bin_centres_ns"],
            item["histogram"],
            width=BIN_WIDTH_NS,
            color="steelblue",
            alpha=0.8,
            label="Signal + background"
        )

        true_tof = item["true_tof_ns"]

        ax.axvline(
            true_tof,
            color="#D55E00",
            linestyle="--",
            linewidth=2,
            label="True time of flight"
        )

        ax.axhline(
            DETECTION_THRESHOLD,
            color="#009E73",
            linestyle=":",
            linewidth=2,
            label="Detection threshold"
        )

        # Display only the region around the return
        ax.set_xlim(
            true_tof - 8,
            true_tof + 8
        )

        ax.set_title(
            f"{material} | "
            f"Line {item['scan_line']} | "
            f"Beam {item['beam_number']}"
        )

        ax.set_xlabel("Photon arrival time (ns)")
        ax.set_ylabel("Photon counts per bin")
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle(
        "Airborne Photon-Counting LiDAR: "
        "Background and Signal Detection",
        fontsize=14
    )

    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nBackground histogram saved to:", save_path)

    plt.show()


# ------------------------------------------------------------
# SAVE RESULTS
# ------------------------------------------------------------

def save_background_results(results, save_path):

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "scan_line",
        "beam_number",
        "material",
        "range_m",
        "detected_photons",
        "background_photons",
        "total_photons",
        "peak_bin_count",
        "detected",
        "estimated_range_m",
        "range_error_m"
    ]

    with save_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for item in results:
            writer.writerow({
                key: item.get(key, "")
                for key in fields
            })

    print("Background results saved to:", save_path)
