# LiDAR Photon-Counting Simulation

A Python-based simulation framework for modelling and analysing photon-counting LiDAR systems. The project investigates laser pulse propagation, target interaction, photon statistics, background illumination, time-of-flight measurement, detection probability, and detector-related effects.

It also includes a DIRSIG-inspired airborne LiDAR simulation featuring synthetic 3D terrain, buildings, vegetation, scanning geometry, ray tracing, photon generation, and detection-performance analysis.

**Author:** Mohammad Shamir, M.Sc. Lasers & Photonics  
**Language:** Python  
**Application area:** Photon-counting LiDAR and airborne laser scanning

---

## 1. Project Overview

The project consists of two complementary simulation components.

### A. Photon-counting LiDAR analysis

A collection of Python simulations investigating:

- Photon detection and Poisson statistics
- Signal and background photon distributions
- Detection probability and false-alarm probability
- Signal-to-noise ratio (SNR)
- Photon-count dependence and shot-count analysis
- Background subtraction
- Time-of-flight range estimation
- Photon pile-up and correction
- Detector photon detection efficiency (PDE)
- Detector timing jitter
- Detector dead time
- Combined detector effects
- Monte Carlo performance evaluation

### B. DIRSIG-inspired airborne LiDAR simulation

An integrated simulation of an airborne LiDAR system operating over a synthetic 3D environment.

The simulation includes:

1. 3D scene generation
2. Airborne sensor configuration and scanning geometry
3. Laser ray tracing and target intersection
4. Optical signal and photon-return modelling
5. Photon arrival-time simulation and range reconstruction
6. Background photon modelling and threshold detection
7. Detection-probability and background-sensitivity analysis

The environment contains synthetic terrain, buildings, and vegetation represented using triangular meshes.

---

## 2. Physical and Statistical Models

### Time-of-flight measurement

The target range is calculated using the round-trip travel time of the laser pulse:


$$
t = \frac{2R}{c}
$$

where:

- $t$ is the round-trip time of flight (seconds)
- $R$ is the target distance (metres)
- $c$ is the speed of light (approximately 299,792,458 m/s)

### Poisson photon statistics

Photon arrivals are modelled using Poisson statistics:

$$
P(k;\lambda)=\frac{\lambda^k e^{-\lambda}}{k!}
$$

where:

- $k$ = number of detected photons
- $lambda$ = expected photon count

### Signal arrival-time distribution

Signal photon arrival times are represented using a Gaussian temporal distribution. Detector timing jitter is included in the time-of-flight model.

### Background photon model

Background photons are generated using a Poisson process with configurable background rates.

The background model is used to investigate its influence on signal detection and range reconstruction.

---

## 3. Stage 7 – Detection Performance Analysis

Stage 7 investigates target detection under increasing background illumination.

The analysis includes:

- Detection probability (Pd)
- False-alarm probability (Pfa)
- Calibrated detection thresholds
- Full-acquisition-window false-alarm probability
- Target-gate false-alarm probability
- Signal-strength sensitivity
- Background-intensity sensitivity

The threshold calibration selects the smallest integer count threshold for which the analytical full-acquisition-window false-alarm probability does not exceed the specified target.

The current model uses a requested false-alarm probability of 1%.

Detection probability is then evaluated using independent signal-plus-background Monte Carlo trials.

**Important:** Detection probability depends on the simulated signal strength, background conditions, acquisition window, target gate, and detection threshold. The current results should not be interpreted as universal performance specifications for real LiDAR systems.

---

## 4. Project Structure

```text
lidar-range-simulation/
│
├── src/
│   ├── adaptive_background_analysis.py
│   ├── background_noise_analysis.py
│   ├── background_subtraction_analysis.py
│   ├── combined_detector_model.py
│   ├── detection_methods_comparison.py
│   ├── detection_probability.py
│   ├── detector_characteristics.py
│   ├── detector_dead_time.py
│   ├── main.py
│   ├── monte_carlo_evaluation.py
│   ├── photon_detection.py
│   ├── photon_pileup.py
│   ├── pileup_correction.py
│   ├── pileup_statistics.py
│   ├── range_accuracy.py
│   ├── range_estimation.py
│   ├── shot_count_analysis.py
│   ├── snr_analysis.py
│   │
│   ├── dirsig_inspired/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── scene.py
│   │   ├── lidar_sensor.py
│   │   ├── ray_tracing.py
│   │   ├── photon_model.py
│   │   ├── tof_model.py
│   │   ├── background_model.py
│   │   └── background_sensitivity.py
│   │
│   └── results/
│       ├── stage7_calibrated_threshold_and_pfa.png
│       ├── stage7_pd_vs_background_and_signal.png
│       ├── stage7_pd_vs_signal_strength.png
│       └── stage7_signal_background_sensitivity.csv
│
├── results/
│   ├── background_noise_analysis.png
│   ├── detection_probability.png
│   ├── false_alarm_probability.png
│   ├── detection_range_rmse.png
│   ├── pileup_corrected_histogram.png
│   ├── pileup_correction_bias.png
│   ├── pileup_correction_bias_comparison.png
│   ├── pileup_correction_error_comparison.png
│   ├── pileup_correction_histogram_comparison.png
│   ├── pileup_range_bias.png
│   ├── pileup_range_rmse.png
│   ├── background_range_bias.png
│   ├── background_range_precision.png
│   ├── background_range_rmse.png
│   ├── combined_detector_bias.png
│   ├── combined_detector_histograms.png
│   ├── combined_detector_rmse.png
│   ├── detector_jitter_histograms.png
│   ├── detector_jitter_range_distribution.png
│   ├── detector_jitter_rmse.png
│   │
│   └── dirsig_inspired/
│       ├── stage1_3d_scene.png
│       ├── stage2_airborne_lidar_scan.png
│       ├── stage3_ray_tracing.png
│       ├── stage5_arrival_histograms.png
│       ├── stage5_range_results.csv
│       ├── stage6_background_histograms.png
│       ├── stage6_background_results.csv
│       ├── stage7_detection_probability.png
│       ├── stage7_false_alarm_probability.png
│       └── stage7_sensitivity_results.csv
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 5. Technologies and Dependencies

The project uses:

- **Python 3** – simulation and programming
- **NumPy** – numerical calculations and random sampling
- **Matplotlib** – data visualisation
- **SciPy** – scientific computing and statistical distributions
- **Conda** – environment management
- **Git and GitHub** – version control

---

## 6. Installation

Clone the repository:

```bash
git clone https://github.com/shamimn9/lidar-range-simulation.git
cd lidar-range-simulation
```

Create a Conda environment:

```bash
conda create -n lidar-simulation python=3.11
```

Activate the environment:

```bash
conda activate lidar-simulation
```

Install the required packages:

```bash
pip install -r requirements.txt
```

---

## 7. Running the Simulations

Run commands from the project root directory.

### Individual photon-counting simulations

For example:

```bash
python src/detection_probability.py
```

```bash
python src/background_noise_analysis.py
```

```bash
python src/combined_detector_model.py
```

### Integrated DIRSIG-inspired airborne LiDAR simulation

Run:

```bash
python src/dirsig_inspired/main.py
```

This executes the integrated workflow, including scene generation, airborne scanning, ray tracing, photon-return simulation, time-of-flight analysis, background detection, and Stage 7 sensitivity analysis.

Generated figures and CSV files are saved in the corresponding results directories.

---

## 8. Performance Metrics

The simulation framework evaluates several performance parameters.

| Parameter | Description |
|---|---|
| Detection probability (Pd) | Probability of correctly detecting a target |
| False-alarm probability (Pfa) | Probability of declaring a target when only background is present |
| Range bias | Mean difference between estimated and true range |
| Range precision | Standard deviation of repeated range estimates |
| Range RMSE | Root mean square range estimation error |
| SNR | Signal-to-noise ratio |
| Photon count | Number of detected photons |
| Timing distribution | Distribution of photon arrival times |

---

## 9. Model Assumptions and Limitations

This project is a numerical simulation framework and does not represent a complete commercial LiDAR system.

The models use simplified assumptions, including:

- Poisson-distributed photon arrivals
- Gaussian temporal signal distributions
- Configurable optical and detector parameters
- Simplified target and material properties
- Uniform background illumination in the Stage 7 sensitivity model
- Idealised or simplified detector behaviour in individual analyses

The current framework does not fully represent all real-world effects, including:

- Complete atmospheric propagation and scattering
- A fully validated optical link budget
- Complex detector afterpulsing and saturation behaviour
- Realistic electronic readout noise
- Full hardware calibration and experimental validation

Some analyses use idealised knowledge of simulated background rates for comparison. In a real measurement, background rates generally need to be estimated from measurements or calibration data.

Results must therefore be interpreted in the context of the assumptions and parameters of each simulation.

---

## 10. Potential Future Development

Possible extensions include:

- More detailed atmospheric attenuation and scattering
- Target reflectivity and material-dependent optical models
- More realistic detector response and photon detection efficiency
- Detector afterpulsing and saturation
- More advanced background estimation
- Multi-target and multi-return photon detection
- Comparison with experimental photon-counting LiDAR data
- Validation against real airborne LiDAR measurements

---

## 11. Author

**Mohammad Shamir, M.Sc.**  
Lasers & Photonics Engineer

Technical interests:

- LiDAR systems and laser technology
- Photon-counting detection
- Laser characterisation
- Optical measurement systems
- Signal processing
- Monte Carlo simulation
- Photonics and optical engineering

---

## License

This repository is intended for scientific, educational, and engineering research.

A formal open-source license can be added separately to define permissions for reuse, modification, and distribution.


