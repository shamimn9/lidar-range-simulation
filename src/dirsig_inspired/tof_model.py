
"""
Stage 5: Photon arrival-time and time-of-flight simulation.

Input:
    Photon counts and target ranges from Stage 4.

Output:
    Simulated photon timestamps,
    arrival-time histograms,
    reconstructed ranges,
    range errors.
"""

from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# PHYSICAL CONSTANTS
# ============================================================

SPEED_OF_LIGHT = 299792458.0


# ============================================================
# PHOTON ARRIVAL-TIME SIMULATION
# ============================================================

def simulate_arrival_times(
    photon_results,
    pulse_fwhm_ns=2.0,
    detector_jitter_sigma_ns=0.15,
    bin_width_ns=0.1,
    random_seed=42
):
    """
    Simulate photon arrival times for each detected beam.

    The return pulse is modelled as Gaussian.

    Combined timing standard deviation:

        sigma_total = sqrt(sigma_pulse**2 + sigma_jitter**2)

    No background photons, dead time or pile-up are included yet.
    """

    if pulse_fwhm_ns <= 0:
        raise ValueError("Pulse FWHM must be positive.")

    if detector_jitter_sigma_ns < 0:
        raise ValueError("Detector jitter cannot be negative.")

    if bin_width_ns <= 0:
        raise ValueError("Histogram bin width must be positive.")

    rng = np.random.default_rng(random_seed)

    pulse_sigma_ns = pulse_fwhm_ns / 2.354820045

    total_sigma_ns = np.sqrt(
        pulse_sigma_ns**2
        + detector_jitter_sigma_ns**2
    )

    results = []

    for item in photon_results:

        true_range_m = item["range_m"]
        photon_count = item["detected_photons"]

        if not np.isfinite(true_range_m) or photon_count <= 0:

            results.append({
                **item,
                "true_tof_ns": np.nan,
                "arrival_times_ns": np.array([]),
                "estimated_tof_ns": np.nan,
                "estimated_range_m": np.nan,
                "range_error_m": np.nan,
                "histogram": np.array([]),
                "bin_centres_ns": np.array([])
            })

            continue

        # Round-trip time of flight
        true_tof_ns = (
            2.0 * true_range_m
            / SPEED_OF_LIGHT
            * 1e9
        )

        # Generate individual photon arrival timestamps
        arrival_times_ns = rng.normal(
            loc=true_tof_ns,
            scale=total_sigma_ns,
            size=photon_count
        )

        # Build a histogram around the expected return
        histogram_half_width = max(
            5.0 * total_sigma_ns,
            1.0
        )

        bin_edges = np.arange(
            true_tof_ns - histogram_half_width,
            true_tof_ns + histogram_half_width + bin_width_ns,
            bin_width_ns
        )

        histogram, _ = np.histogram(
            arrival_times_ns,
            bins=bin_edges
        )

        bin_centres_ns = (
            bin_edges[:-1] + bin_edges[1:]
        ) / 2.0

        # Estimate ToF using the mean arrival time
        estimated_tof_ns = float(
            np.mean(arrival_times_ns)
        )

        # Convert estimated round-trip time to range
        estimated_range_m = (
            SPEED_OF_LIGHT
            * estimated_tof_ns
            * 1e-9
            / 2.0
        )

        range_error_m = (
            estimated_range_m - true_range_m
        )

        results.append({
            **item,
            "true_tof_ns": true_tof_ns,
            "arrival_times_ns": arrival_times_ns,
            "estimated_tof_ns": estimated_tof_ns,
            "estimated_range_m": estimated_range_m,
            "range_error_m": range_error_m,
            "histogram": histogram,
            "bin_centres_ns": bin_centres_ns
        })

    return results


# ============================================================
# PRINT RANGE RECONSTRUCTION RESULTS
# ============================================================

def print_tof_results(tof_results):

    valid_results = [
        item for item in tof_results
        if np.isfinite(item["estimated_range_m"])
    ]

    print("\nSTAGE 5: TIME-OF-FLIGHT RANGE RECONSTRUCTION")
    print("=" * 112)

    print(
        f"{'Line':<7}"
        f"{'Beam':<7}"
        f"{'Object':<24}"
        f"{'Photons':>10}"
        f"{'True R (m)':>14}"
        f"{'Estimated R (m)':>18}"
        f"{'Error (m)':>14}"
    )

    print("-" * 112)

    for item in valid_results:

        print(
            f"{item['scan_line']:<7}"
            f"{item['beam_number']:<7}"
            f"{item['object']:<24}"
            f"{item['detected_photons']:>10d}"
            f"{item['range_m']:>14.3f}"
            f"{item['estimated_range_m']:>18.3f}"
            f"{item['range_error_m']:>14.4f}"
        )

    if not valid_results:
        print("No valid photon returns were available.")
        return

    errors = np.array([
        item["range_error_m"]
        for item in valid_results
    ])

    print("-" * 112)

    print("Valid reconstructed ranges:", len(valid_results))
    print(f"Mean range error (bias): {np.mean(errors):.5f} m")
    print(f"Range error standard deviation: {np.std(errors, ddof=1):.5f} m")
    print(f"Range RMSE: {np.sqrt(np.mean(errors**2)):.5f} m")


# ============================================================
# PLOT REPRESENTATIVE ARRIVAL-TIME HISTOGRAMS
# ============================================================

def plot_arrival_histograms(
    tof_results,
    save_path
):
    """
    Plot one representative photon return for each material.
    """

    selected = {}

    for item in tof_results:

        material = item["material"]

        if (
            material != "none"
            and material not in selected
            and len(item["arrival_times_ns"]) > 0
        ):
            selected[material] = item

    if not selected:
        print("No arrival-time histograms to plot.")
        return

    number_of_plots = len(selected)

    fig, axes = plt.subplots(
        number_of_plots,
        1,
        figsize=(11, 3.5 * number_of_plots),
        squeeze=False
    )

    for ax, (material, item) in zip(
        axes[:, 0],
        selected.items()
    ):

        ax.bar(
            item["bin_centres_ns"],
            item["histogram"],
            width=0.09,
            align="center",
            alpha=0.75
        )
        # Theoretical time of flight
        ax.axvline(
            item["true_tof_ns"],
            color="#D55E00",
            linestyle="--",
            linewidth=2.5,
            label="True time of flight"
        )
        # Reconstructed time of flight
        ax.axvline(
            item["estimated_tof_ns"],
            color="#009E73",
            linestyle=":",
            linewidth=2.5,
            label="Estimated time of flight"
        )

        ax.set_title(
            f"{material} | "
            f"Line {item['scan_line']} | "
            f"Beam {item['beam_number']} | "
            f"Range {item['range_m']:.2f} m"
        )

        ax.set_xlabel("Photon arrival time (ns)")
        ax.set_ylabel("Photon counts")
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle(
        "Airborne Photon-Counting LiDAR: "
        "Photon Arrival-Time Histograms",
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

    print("\nArrival-time histogram saved to:", save_path)

    plt.show()


# ============================================================
# SAVE RANGE RECONSTRUCTION RESULTS
# ============================================================

def save_tof_results(
    tof_results,
    save_path
):

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "scan_line",
        "beam_number",
        "angle_deg",
        "object",
        "material",
        "range_m",
        "detected_photons",
        "true_tof_ns",
        "estimated_tof_ns",
        "estimated_range_m",
        "range_error_m"
    ]

    with save_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for item in tof_results:

            writer.writerow({
                key: item.get(key, "")
                for key in fieldnames
            })

    print("ToF results saved to:", save_path)
