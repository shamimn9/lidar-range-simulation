
"""
DIRSIG-inspired airborne LiDAR simulator

Stage 1: 3D scene
Stage 2: Airborne scanning geometry
Stage 3: Ray tracing
Stage 4: Optical signal and photon returns
"""

from pathlib import Path

from scene import create_demo_scene

from lidar_sensor import AirborneLidarSensor

from ray_tracing import trace_multiple_scan_lines

from photon_model import (
    PhotonSensor,
    simulate_photon_returns,
    print_photon_results
)
from tof_model import (
    simulate_arrival_times,
    print_tof_results,
    plot_arrival_histograms,
    save_tof_results
)
from background_model import (
    simulate_background_detection,
    estimate_false_alarm_probability,
    print_background_results,
    plot_background_histograms,
    save_background_results
)
from background_sensitivity import (
    run_sensitivity_analysis,
    plot_detection_probability,
    plot_false_alarm_probability,
    save_sensitivity_results
)
# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "dirsig_inspired"
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# MAIN SIMULATION
# ============================================================

def main():

    print("=" * 75)
    print("DIRSIG-INSPIRED AIRBORNE PHOTON-COUNTING LiDAR")
    print("STAGES 1 TO 4")
    print("=" * 75)

    # --------------------------------------------------------
    # Stage 1: Generate scene
    # --------------------------------------------------------

    scene = create_demo_scene()

    print("\n3D scene generated.")

    # --------------------------------------------------------
    # Stage 2 and 3: Generate and trace laser beams
    # --------------------------------------------------------

    sensor_positions = [
        (0.0, -15.0),
        (0.0, -30.0)
    ]

    traced_results = trace_multiple_scan_lines(
        scene,
        sensor_positions,
        AirborneLidarSensor
    )

    print(
        f"\nRay tracing completed: "
        f"{len(traced_results)} beams processed."
    )

    # --------------------------------------------------------
    # Stage 4: Configure photon-counting sensor
    # --------------------------------------------------------

    photon_sensor = PhotonSensor(
        wavelength_nm=1064.0,
        pulse_energy_j=10e-6,
        receiver_diameter_m=0.05,
        optical_efficiency=0.20,
        atmospheric_extinction_per_m=1e-4
    )

    # --------------------------------------------------------
    # Calculate expected and simulated photons
    # --------------------------------------------------------

    photon_results = simulate_photon_returns(
        traced_results,
        photon_sensor,
        random_seed=42
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print_photon_results(
        photon_results,
        photon_sensor
    )

    print("\nStage 4 completed successfully.")
    # --------------------------------------------------------
    # Stage 5: Photon arrival times and range reconstruction
    # --------------------------------------------------------

    tof_results = simulate_arrival_times(
        photon_results,
        pulse_fwhm_ns=2.0,
        detector_jitter_sigma_ns=0.15,
        bin_width_ns=0.1,
        random_seed=42
    )

    print_tof_results(tof_results)

    plot_arrival_histograms(
        tof_results,
        RESULTS_DIR / "stage5_arrival_histograms.png"
    )

    save_tof_results(
        tof_results,
        RESULTS_DIR / "stage5_range_results.csv"
    )

    print("\nStage 5 completed successfully.")

    # --------------------------------------------------------
    # Stage 6: Background photons and detection threshold
    # --------------------------------------------------------

    background_results = simulate_background_detection(
        photon_results,
        background_rate=0.02,
        threshold=5,
        random_seed=123
    )

    print_background_results(background_results)

    pfa, false_alarms, trials = estimate_false_alarm_probability(
        background_rate=0.02,
        threshold=5,
        trials=1000
    )

    print("\nBACKGROUND-ONLY FALSE ALARM TEST")
    print("--------------------------------")
    print("False alarms:", false_alarms)
    print("Trials:", trials)
    print(f"Estimated false-alarm probability: {pfa:.6f}")

    plot_background_histograms(
        background_results,
        RESULTS_DIR / "stage6_background_histograms.png"
    )

    save_background_results(
        background_results,
        RESULTS_DIR / "stage6_background_results.csv"
    )

    print("\nStage 6 completed successfully.")

    # --------------------------------------------------------
    # Stage 7: Background sensitivity analysis
    # --------------------------------------------------------

    sensitivity_results = run_sensitivity_analysis(
        photon_results
    )

    plot_detection_probability(
        sensitivity_results,
        RESULTS_DIR / "stage7_detection_probability.png"
    )

    plot_false_alarm_probability(
        sensitivity_results,
        RESULTS_DIR / "stage7_false_alarm_probability.png"
    )

    save_sensitivity_results(
        sensitivity_results,
        RESULTS_DIR / "stage7_sensitivity_results.csv"
    )

    print("\nStage 7 completed successfully.")
    
if __name__ == "__main__":
    main()
