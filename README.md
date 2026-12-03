# LiDAR Photon-Counting Simulation

A Python-based simulation framework for studying photon-counting LiDAR performance, photon detection statistics, background noise, range estimation and detector limitations.

## Project Overview

This project investigates how photon statistics and detector characteristics influence the performance of a simplified photon-counting LiDAR system.

The simulations explore:

- Photon arrival-time distributions
- Signal and background photon statistics
- Detection probability
- Range estimation and measurement error
- Single-hit and multi-hit detection
- Photon pile-up and correction
- Detector photon detection efficiency (PDE)
- Detector timing jitter
- Detector dead time
- Combined detector effects on range accuracy

## Physical Model

The simulated target is located at a configurable distance. The expected round-trip time of flight is calculated using:

$$
t = \frac{2R}{c}
$$

where:

- $t$ is the round-trip time of flight (seconds)
- $R$ is the target distance (metres)
- $c$ is the speed of light (approximately 299,792,458 m/s)

Signal photon arrival times are modelled using a Gaussian temporal distribution. Background photons are generated using a Poisson process.

Detector effects are incorporated through configurable detection efficiency, timing jitter and dead-time parameters.

## Project Structure

```text
lidar-simulation/
│
├── results/
│   ├── background_noise_analysis.png
│   ├── detection_probability.png
│   ├── pileup_corrected_histogram.png
│   ├── pileup_correction_bias_comparison.png
│   ├── pileup_correction_bias.png
│   ├── pileup_correction_error_comparison.png
│   ├── pileup_correction_histogram_comparison.png
│   ├── pileup_range_bias.png
│   └── pileup_range_rmse.png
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
│   └── snr_analysis.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

The filenames above illustrate the intended organization. Refer to the actual filenames in the repository.

## Installation

Clone the repository:

```bash
git clone https://github.com/shamimn9/lidar-range-simulation.git
cd lidar-simulation
```

Create and activate a Conda environment:

```bash
conda create -n lidar-simulation python=3.11
conda activate lidar-simulation
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Running the Simulations

Run scripts from the project root. For example:

```bash
python src/detector_characteristics.py
```

```bash
python src/combined_detector_model.py
```

Other scripts in the `src` directory can be run in the same way, using their actual filenames.

## Key Performance Metrics

The simulations calculate and compare:

- **Range bias:** Mean difference between estimated and true target distance.
- **Range precision:** Standard deviation of repeated range estimates.
- **Range RMSE:** Root mean square error of repeated range estimates.
- **Detection counts:** Number of photons accepted by the simulated detector.
- **Timing distribution:** Distribution of detected photon arrival times.

## Detector Model Assumptions and Limitations

This repository is an educational and engineering simulation framework, not a complete commercial LiDAR system model.

The current models use simplified assumptions:

- Gaussian temporal signal pulses
- Poisson-distributed signal and background photon counts
- A configurable, constant photon detection efficiency
- Gaussian-distributed detector timing jitter
- A simplified non-paralyzable dead-time model in the combined detector simulation
- A simplified photon pile-up correction approach

Some simulations use idealized detector assumptions for comparison. Background subtraction may use known simulated background rates, which would not generally be available exactly in a real measurement.

The simulations do not yet represent a complete optical link budget, realistic atmospheric propagation, target reflectivity, detector afterpulsing, saturation behaviour, or a full electronic readout chain.

Results should therefore be interpreted within the assumptions of each individual model.

## Applications

The project provides a foundation for investigating:

- Photon-counting LiDAR
- Low-signal detection
- Background-light effects
- Detector performance evaluation
- Time-of-flight measurement
- Range estimation algorithms
- Monte Carlo simulation methods

## Technologies

- Python
- NumPy
- Matplotlib
- SciPy
- Conda
- Git and GitHub

## Author

**Mohammad Shamir**  
M.Sc. Lasers & Photonics

