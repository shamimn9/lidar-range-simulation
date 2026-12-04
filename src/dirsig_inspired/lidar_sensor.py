
"""
DIRSIG-inspired airborne LiDAR simulator
Stage 2: Airborne sensor and scanning geometry

Coordinate convention:
    X = Across-track direction
    Y = Along-track / flight direction
    Z = Vertical direction

The sensor scans across-track in the X-Z plane.
"""

from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from scene import (
    MATERIAL_COLORS,
    terrain_height
)


# ============================================================
# 1. AIRBORNE LIDAR SENSOR CONFIGURATION
# ============================================================

@dataclass
class AirborneLidarSensor:

    altitude: float = 500.0
    max_scan_angle_deg: float = 20.0
    number_of_beams: int = 9

    sensor_x: float = 0.0
    sensor_y: float = 0.0

    def __post_init__(self):

        if self.altitude <= 0:
            raise ValueError("Altitude must be positive.")

        if not 0 <= self.max_scan_angle_deg < 90:
            raise ValueError(
                "Maximum scan angle must be between 0 and 90 degrees."
            )

        if self.number_of_beams < 1:
            raise ValueError("At least one beam is required.")

        # Sensor altitude is defined above the terrain
        # directly below the aircraft.
        ground_elevation = terrain_height(
            self.sensor_x,
            self.sensor_y
        )

        self.sensor_z = (
            ground_elevation + self.altitude
        )

        self.position = np.array([
            self.sensor_x,
            self.sensor_y,
            self.sensor_z
        ])

    # ========================================================
    # 2. GENERATE LASER SCAN ANGLES
    # ========================================================

    def generate_scan_angles(self):
        """
        Generate equally spaced scan angles.

        Negative angles point towards negative X.
        Positive angles point towards positive X.
        """

        return np.linspace(
            -self.max_scan_angle_deg,
            self.max_scan_angle_deg,
            self.number_of_beams
        )

    # ========================================================
    # 3. CALCULATE LASER BEAM DIRECTIONS
    # ========================================================

    def calculate_beam_direction(self, angle_deg):
        """
        Calculate the unit direction vector for a laser beam.

        The sensor points downward.

        Beam direction:
            dx = sin(theta)
            dy = 0
            dz = -cos(theta)
        """

        angle_rad = np.radians(angle_deg)

        direction = np.array([
            np.sin(angle_rad),
            0.0,
            -np.cos(angle_rad)
        ])

        # Normalize the vector
        direction = direction / np.linalg.norm(direction)

        return direction

    # ========================================================
    # 4. INTERSECT BEAM WITH TERRAIN
    # ========================================================

    def intersect_terrain(
        self,
        direction,
        max_distance=2000.0,
        iterations=60
    ):
        """
        Find the intersection of a laser ray with the terrain.

        Uses bisection to solve:

            sensor_z + t * direction_z
            =
            terrain_height(sensor_x + t * direction_x,
                           sensor_y + t * direction_y)

        This considers terrain only. Buildings and vegetation
        are not yet included in the intersection calculation.
        """

        def height_difference(distance):

            point = (
                self.position
                + distance * direction
            )

            terrain_z = terrain_height(
                point[0],
                point[1]
            )

            return point[2] - terrain_z

        lower = 0.0
        upper = max_distance

        f_lower = height_difference(lower)
        f_upper = height_difference(upper)

        if f_lower * f_upper > 0:
            raise RuntimeError(
                "Terrain intersection not found. "
                "Increase max_distance or check the beam direction."
            )

        # Bisection method
        for _ in range(iterations):

            middle = (lower + upper) / 2

            f_middle = height_difference(middle)

            if abs(f_middle) < 1e-8:
                break

            if f_lower * f_middle > 0:
                lower = middle
                f_lower = f_middle
            else:
                upper = middle
                f_upper = f_middle

        intersection_distance = (lower + upper) / 2

        intersection_point = (
            self.position
            + intersection_distance * direction
        )

        return intersection_point, intersection_distance

    # ========================================================
    # 5. GENERATE COMPLETE SCAN
    # ========================================================

    def generate_scan(self):
        """
        Generate all scan beams and calculate their
        terrain intersection points.
        """

        scan_angles = self.generate_scan_angles()

        scan_results = []

        for angle in scan_angles:

            direction = self.calculate_beam_direction(
                angle
            )

            point, distance = self.intersect_terrain(
                direction
            )

            scan_results.append({

                "angle_deg": float(angle),

                "direction": direction,

                "intersection": point,

                "slant_range_m": float(distance)

            })

        return scan_results


# ============================================================
# 6. VISUALIZE AIRBORNE LIDAR SCANNING
# ============================================================

def plot_airborne_scan(
    scene,
    sensor,
    scan_results,
    save_path=None
):
    """
    Display the 3D scene, airborne sensor and laser beams.

    The vertical dimension is visually compressed so that
    both the 500 m flight altitude and the ground scene
    remain visible in one figure.
    """

    fig = plt.figure(figsize=(13, 10))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    # --------------------------------------------------------
    # Draw scene geometry
    # --------------------------------------------------------

    vertices, faces = scene.get_mesh()

    triangles = vertices[faces]

    face_colors = [
        MATERIAL_COLORS[material]
        for material in scene.face_materials
    ]

    mesh = Poly3DCollection(
        triangles,
        facecolors=face_colors,
        edgecolors="none",
        alpha=0.85
    )

    ax.add_collection3d(mesh)

    # --------------------------------------------------------
    # Draw airborne sensor
    # --------------------------------------------------------

    sensor_position = sensor.position

    ax.scatter(
        sensor_position[0],
        sensor_position[1],
        sensor_position[2],
        color="red",
        marker="^",
        s=180,
        label="Airborne LiDAR sensor"
    )

    # --------------------------------------------------------
    # Draw laser beams and terrain footprints
    # --------------------------------------------------------

    for result in scan_results:

        point = result["intersection"]

        ax.plot(
            [
                sensor_position[0],
                point[0]
            ],
            [
                sensor_position[1],
                point[1]
            ],
            [
                sensor_position[2],
                point[2]
            ],
            color="blue",
            linewidth=1.5,
            alpha=0.8
        )

        ax.scatter(
            point[0],
            point[1],
            point[2],
            color="red",
            s=25
        )

    # --------------------------------------------------------
    # Show flight direction
    # --------------------------------------------------------

    ax.quiver(
        sensor_position[0],
        sensor_position[1],
        sensor_position[2],
        0,
        30,
        0,
        color="black",
        linewidth=2,
        arrow_length_ratio=0.15
    )

    # --------------------------------------------------------
    # Configure plot
    # --------------------------------------------------------

    ax.set_xlim(-220, 220)
    ax.set_ylim(-220, 220)

    ax.set_zlim(
        -5,
        sensor_position[2] + 30
    )

    ax.set_xlabel("Across-track X (m)")
    ax.set_ylabel("Along-track Y (m)")
    ax.set_zlabel("Elevation Z (m)")

    ax.set_title(
        "Airborne LiDAR Sensor and Scan Geometry\n"
        f"Altitude: {sensor.altitude:.0f} m | "
        f"Scan angle: ±{sensor.max_scan_angle_deg:.0f}° | "
        f"Beams: {sensor.number_of_beams}"
    )

    # Vertical compression for visualization only
    ax.set_box_aspect((100, 100, 300))

    ax.view_init(
        elev=18,
        azim=-55
    )

    ax.legend(loc="upper left")

    plt.tight_layout()

    if save_path is not None:

        from pathlib import Path

        save_path = Path(save_path)

        save_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        plt.savefig(
            save_path,
            dpi=300,
            bbox_inches="tight"
        )

        print(f"Scan visualization saved to: {save_path}")

    plt.show()
