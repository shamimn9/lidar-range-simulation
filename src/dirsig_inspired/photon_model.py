
"""
DIRSIG-inspired airborne LiDAR simulator
Stage 4: Optical link budget and photon-return model.

Assumptions:
- One transmitted pulse per simulated beam.
- Extended Lambertian diffuse target.
- Target fills the illuminated footprint.
- Opaque surfaces.
- No multiple scattering.
- No detector noise or photon timing yet.
"""

from dataclasses import dataclass

import numpy as np


# ============================================================
# 1. PHYSICAL CONSTANTS
# ============================================================

PLANCK_CONSTANT = 6.62607015e-34
SPEED_OF_LIGHT = 299792458.0


# ============================================================
# 2. MATERIAL REFLECTANCE ASSUMPTIONS
# ============================================================

# Illustrative values only.
# Replace with measured or literature-supported values
# when the simulator is calibrated.

MATERIAL_REFLECTANCE = {
    "terrain": 0.20,
    "concrete": 0.35,
    "wood": 0.25,
    "vegetation": 0.15
}


# ============================================================
# 3. LASER AND RECEIVER CONFIGURATION
# ============================================================

@dataclass
class PhotonSensor:

    wavelength_nm: float = 1064.0
    pulse_energy_j: float = 10e-6

    receiver_diameter_m: float = 0.05

    optical_efficiency: float = 0.20

    atmospheric_extinction_per_m: float = 1e-4

    def __post_init__(self):

        if self.wavelength_nm <= 0:
            raise ValueError("Wavelength must be positive.")

        if self.pulse_energy_j <= 0:
            raise ValueError("Pulse energy must be positive.")

        if self.receiver_diameter_m <= 0:
            raise ValueError("Receiver diameter must be positive.")

        if not 0 <= self.optical_efficiency <= 1:
            raise ValueError(
                "Optical efficiency must be between 0 and 1."
            )

        if self.atmospheric_extinction_per_m < 0:
            raise ValueError(
                "Atmospheric extinction cannot be negative."
            )

        self.wavelength_m = self.wavelength_nm * 1e-9

        self.receiver_area_m2 = (
            np.pi * (self.receiver_diameter_m / 2) ** 2
        )

        self.photon_energy_j = (
            PLANCK_CONSTANT
            * SPEED_OF_LIGHT
            / self.wavelength_m
        )

        self.transmitted_photons = (
            self.pulse_energy_j
            / self.photon_energy_j
        )


# ============================================================
# 4. ATMOSPHERIC TRANSMISSION
# ============================================================

def atmospheric_transmission(
    distance_m,
    extinction_per_m
):
    """
    Calculate two-way atmospheric transmission.

    Beer-Lambert law:

        T = exp(-2 * alpha * R)

    where:
        alpha = atmospheric extinction coefficient
        R = one-way slant range
    """

    return np.exp(
        -2.0 * extinction_per_m * distance_m
    )


# ============================================================
# 5. CALCULATE EXPECTED RETURN PHOTONS
# ============================================================

def calculate_expected_photons(
    hit,
    beam_direction,
    sensor
):
    """
    Estimate detected photons for one surface intersection.

    Lambertian extended-target model:

        N_detected =
            N_transmitted
            * reflectance
            * receiver_area / (pi * range^2)
            * incidence_cosine
            * optical_efficiency
            * atmospheric_transmission

    This is an idealised link budget, not a complete
    DIRSIG radiometric or bidirectional reflectance model.
    """

    if hit is None:
        return 0.0

    distance = hit["distance"]

    material = hit["material"]

    if material not in MATERIAL_REFLECTANCE:
        raise ValueError(
            f"Unknown material: {material}"
        )

    reflectance = MATERIAL_REFLECTANCE[material]

    surface_normal = hit["normal"]

    # Two-sided geometric surface convention
    incidence_cosine = abs(
        np.dot(beam_direction, surface_normal)
    )

    incidence_cosine = np.clip(
        incidence_cosine,
        0.0,
        1.0
    )

    if distance <= 0 or incidence_cosine <= 0:
        return 0.0

    transmission = atmospheric_transmission(
        distance,
        sensor.atmospheric_extinction_per_m
    )

    geometric_factor = (
        sensor.receiver_area_m2
        / (np.pi * distance ** 2)
    )

    expected_photons = (
        sensor.transmitted_photons
        * reflectance
        * geometric_factor
        * incidence_cosine
        * sensor.optical_efficiency
        * transmission
    )

    return float(expected_photons)


# ============================================================
# 6. SIMULATE PHOTON COUNTS
# ============================================================

def simulate_photon_returns(
    traced_results,
    sensor,
    random_seed=42
):
    """
    Generate Poisson-distributed photon counts.

    Each beam is treated as one independent laser pulse.
    """

    rng = np.random.default_rng(random_seed)

    photon_results = []

    for result in traced_results:

        hit = result["hit"]

        expected_photons = calculate_expected_photons(
            hit,
            result["direction"],
            sensor
        )

        detected_photons = int(
            rng.poisson(expected_photons)
        )

        if hit is None:
            object_name = "no_hit"
            material = "none"
            distance = np.nan
        else:
            object_name = hit["object"]
            material = hit["material"]
            distance = hit["distance"]

        photon_results.append({

            "scan_line": result["scan_line"],

            "beam_number": result["beam_number"],

            "angle_deg": result["angle_deg"],

            "object": object_name,

            "material": material,

            "range_m": distance,

            "expected_photons": expected_photons,

            "detected_photons": detected_photons

        })

    return photon_results


# ============================================================
# 7. PRINT PHOTON RETURN RESULTS
# ============================================================

def print_photon_results(
    photon_results,
    sensor
):
    """Print the optical and photon simulation summary."""

    print("\nPHOTON SENSOR CONFIGURATION")
    print("=" * 75)

    print(
        f"Wavelength: {sensor.wavelength_nm:.1f} nm"
    )

    print(
        f"Pulse energy: {sensor.pulse_energy_j * 1e6:.2f} µJ"
    )

    print(
        f"Photons transmitted per pulse: "
        f"{sensor.transmitted_photons:.3e}"
    )

    print(
        f"Receiver diameter: "
        f"{sensor.receiver_diameter_m * 1000:.1f} mm"
    )

    print(
        f"Receiver area: "
        f"{sensor.receiver_area_m2:.6e} m²"
    )

    print(
        f"Optical efficiency: "
        f"{sensor.optical_efficiency:.2f}"
    )

    print("\nPHOTON RETURN RESULTS")
    print("=" * 110)

    print(
        f"{'Line':<8}"
        f"{'Beam':<8}"
        f"{'Object':<25}"
        f"{'Material':<15}"
        f"{'Range (m)':>14}"
        f"{'Expected':>15}"
        f"{'Detected':>12}"
    )

    print("-" * 110)

    for result in photon_results:

        range_value = result["range_m"]

        range_text = (
            f"{range_value:.3f}"
            if np.isfinite(range_value)
            else "N/A"
        )

        print(
            f"{result['scan_line']:<8}"
            f"{result['beam_number']:<8}"
            f"{result['object']:<25}"
            f"{result['material']:<15}"
            f"{range_text:>14}"
            f"{result['expected_photons']:>15.3f}"
            f"{result['detected_photons']:>12d}"
        )

    total_expected = sum(
        item["expected_photons"]
        for item in photon_results
    )

    total_detected = sum(
        item["detected_photons"]
        for item in photon_results
    )

    print("-" * 105)

    print(
        f"Total expected photons: {total_expected:.2f}"
    )

    print(
        f"Total simulated detected photons: {total_detected}"
    )
