
"""
DIRSIG-inspired airborne LiDAR simulator
Stage 1: 3D scene geometry

This module creates a synthetic landscape consisting of:
- A sloped terrain surface
- Two buildings
- Trees with trunks and canopy geometry

All scene objects are represented by triangular meshes.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ============================================================
# 1. MATERIAL DEFINITIONS
# ============================================================

MATERIAL_COLORS = {
    "terrain": "#9B8B68",
    "concrete": "#A7A9AC",
    "wood": "#795548",
    "vegetation": "#3D7A45",
}


# ============================================================
# 2. SCENE DATA STRUCTURE
# ============================================================

@dataclass
class Scene:
    """
    Stores all triangular meshes belonging to a 3D scene.

    vertices:
        List of arrays containing XYZ coordinates.

    faces:
        List of arrays containing triangle vertex indices.

    face_materials:
        Material assigned to every triangle.

    face_objects:
        Object name assigned to every triangle.
    """

    vertices: list = field(default_factory=list)
    faces: list = field(default_factory=list)
    face_materials: list = field(default_factory=list)
    face_objects: list = field(default_factory=list)

    def add_mesh(
        self,
        vertices,
        faces,
        material,
        object_name
    ):
        """Add a triangular mesh to the scene."""

        vertices = np.asarray(vertices, dtype=float)
        faces = np.asarray(faces, dtype=int)

        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("Vertices must have shape (N, 3).")

        if faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("Faces must have shape (M, 3).")

        if len(faces) > 0:
            if np.min(faces) < 0 or np.max(faces) >= len(vertices):
                raise ValueError("Face indices are outside the vertex array.")

        self.vertices.append(vertices)
        self.faces.append(faces)

        self.face_materials.extend(
            [material] * len(faces)
        )

        self.face_objects.extend(
            [object_name] * len(faces)
        )

    def get_mesh(self):
        """
        Combine all scene objects into one mesh.

        Returns
        -------
        vertices : ndarray
            Combined XYZ coordinates.

        faces : ndarray
            Triangle indices referring to combined vertices.
        """

        if not self.vertices:
            return (
                np.empty((0, 3)),
                np.empty((0, 3), dtype=int)
            )

        combined_vertices = []
        combined_faces = []

        vertex_offset = 0

        for vertices, faces in zip(
            self.vertices,
            self.faces
        ):

            combined_vertices.append(vertices)

            combined_faces.append(
                faces + vertex_offset
            )

            vertex_offset += len(vertices)

        return (
            np.vstack(combined_vertices),
            np.vstack(combined_faces)
        )


# ============================================================
# 3. TERRAIN MODEL
# ============================================================

def terrain_height(x, y):
    """
    Calculate terrain elevation at coordinates x and y.

    The terrain includes:
    - A gentle slope
    - A Gaussian-shaped hill

    Units: metres.
    """

    slope = (
        0.04 * x
        + 0.015 * y
    )

    hill = (
        1.5
        * np.exp(
            -(
                (x - 20.0) ** 2
                + (y - 15.0) ** 2
            ) / 700.0
        )
    )

    return slope + hill


def create_terrain(
    scene,
    x_limits=(-220, 220),
    y_limits=(-220, 220),
    resolution=100
):
    """Generate a triangulated terrain surface."""

    x = np.linspace(
        x_limits[0],
        x_limits[1],
        resolution
    )

    y = np.linspace(
        y_limits[0],
        y_limits[1],
        resolution
    )

    X, Y = np.meshgrid(x, y)

    Z = terrain_height(X, Y)

    vertices = np.column_stack([
        X.ravel(),
        Y.ravel(),
        Z.ravel()
    ])

    faces = []

    for row in range(resolution - 1):

        for col in range(resolution - 1):

            v00 = row * resolution + col
            v10 = v00 + 1
            v01 = (row + 1) * resolution + col
            v11 = v01 + 1

            # Split each grid square into two triangles
            faces.append([v00, v10, v11])
            faces.append([v00, v11, v01])

    scene.add_mesh(
        vertices,
        faces,
        material="terrain",
        object_name="ground_terrain"
    )


# ============================================================
# 4. BUILDING GEOMETRY
# ============================================================

def create_box(
    scene,
    x,
    y,
    width,
    depth,
    height,
    object_name
):
    """
    Create a rectangular building.

    x, y:
        Centre of building footprint.

    width, depth:
        Horizontal dimensions.

    height:
        Building height above terrain.
    """

    x_min = x - width / 2
    x_max = x + width / 2

    y_min = y - depth / 2
    y_max = y + depth / 2

    z_base = terrain_height(x, y)
    z_top = z_base + height

    vertices = np.array([
        [x_min, y_min, z_base],
        [x_max, y_min, z_base],
        [x_max, y_max, z_base],
        [x_min, y_max, z_base],

        [x_min, y_min, z_top],
        [x_max, y_min, z_top],
        [x_max, y_max, z_top],
        [x_min, y_max, z_top],
    ])

    faces = np.array([

        # Bottom
        [0, 2, 1],
        [0, 3, 2],

        # Top
        [4, 5, 6],
        [4, 6, 7],

        # Front
        [0, 1, 5],
        [0, 5, 4],

        # Right
        [1, 2, 6],
        [1, 6, 5],

        # Back
        [2, 3, 7],
        [2, 7, 6],

        # Left
        [3, 0, 4],
        [3, 4, 7],
    ])

    scene.add_mesh(
        vertices,
        faces,
        material="concrete",
        object_name=object_name
    )


# ============================================================
# 5. TREE TRUNK GEOMETRY
# ============================================================

def create_cylinder(
    scene,
    x,
    y,
    z_base,
    radius,
    height,
    object_name,
    segments=12
):
    """Create a vertical cylindrical tree trunk."""

    angles = np.linspace(
        0,
        2 * np.pi,
        segments,
        endpoint=False
    )

    vertices = []

    # Bottom ring
    for angle in angles:

        vertices.append([
            x + radius * np.cos(angle),
            y + radius * np.sin(angle),
            z_base
        ])

    # Top ring
    for angle in angles:

        vertices.append([
            x + radius * np.cos(angle),
            y + radius * np.sin(angle),
            z_base + height
        ])

    faces = []

    for i in range(segments):

        next_i = (i + 1) % segments

        # Two triangles per cylinder side
        faces.append([
            i,
            next_i,
            segments + next_i
        ])

        faces.append([
            i,
            segments + next_i,
            segments + i
        ])

    scene.add_mesh(
        vertices,
        faces,
        material="wood",
        object_name=object_name
    )


# ============================================================
# 6. TREE CANOPY GEOMETRY
# ============================================================

def create_cone(
    scene,
    x,
    y,
    z_base,
    radius,
    height,
    object_name,
    segments=16
):
    """Create a conical vegetation canopy."""

    angles = np.linspace(
        0,
        2 * np.pi,
        segments,
        endpoint=False
    )

    vertices = []

    # Circular canopy base
    for angle in angles:

        vertices.append([
            x + radius * np.cos(angle),
            y + radius * np.sin(angle),
            z_base
        ])

    # Apex
    vertices.append([
        x,
        y,
        z_base + height
    ])

    apex_index = segments

    faces = []

    for i in range(segments):

        next_i = (i + 1) % segments

        faces.append([
            i,
            next_i,
            apex_index
        ])

    scene.add_mesh(
        vertices,
        faces,
        material="vegetation",
        object_name=object_name
    )


# ============================================================
# 7. COMPLETE TREE MODEL
# ============================================================

def create_tree(
    scene,
    x,
    y,
    trunk_height=2.0,
    canopy_height=5.0,
    canopy_radius=2.0,
    object_name="tree"
):
    """Create a tree with a trunk and conical canopy."""

    z_ground = terrain_height(x, y)

    create_cylinder(
        scene,
        x,
        y,
        z_ground,
        radius=0.25,
        height=trunk_height,
        object_name=f"{object_name}_trunk"
    )

    create_cone(
        scene,
        x,
        y,
        z_ground + trunk_height,
        radius=canopy_radius,
        height=canopy_height,
        object_name=f"{object_name}_canopy"
    )


# ============================================================
# 8. CREATE COMPLETE TEST SCENE
# ============================================================

def create_demo_scene():
    """
    Build the initial airborne LiDAR test environment.
    """

    scene = Scene()

    # Terrain
    create_terrain(
        scene,
        x_limits=(-50, 50),
        y_limits=(-50, 50),
        resolution=60
    )

    # Building 1
    create_box(
        scene,
        x=-20,
        y=-10,
        width=15,
        depth=12,
        height=8,
        object_name="building_1"
    )

    # Building 2
    create_box(
        scene,
        x=15,
        y=-15,
        width=12,
        depth=10,
        height=12,
        object_name="building_2"
    )

    # Trees
    tree_positions = [
        (-35, 20),
        (-30, 30),
        (-10, 25),
        (0, 30),
        (30, 20),
        (35, 30),
        (25, -35),
        (-35, -30),
        (5, -35),
    ]

    for i, (x, y) in enumerate(tree_positions):

        create_tree(
            scene,
            x,
            y,
            trunk_height=2.0,
            canopy_height=5.0,
            canopy_radius=2.0,
            object_name=f"tree_{i + 1}"
        )

    return scene



# ============================================================
# 9. 3D SCENE VISUALIZATION
# ============================================================

def plot_scene(scene, save_path=None):
    """Display and optionally save the complete 3D scene."""

    from matplotlib.patches import Patch

    vertices, faces = scene.get_mesh()

    if len(vertices) == 0 or len(faces) == 0:
        raise ValueError("Cannot plot an empty scene.")

    fig = plt.figure(figsize=(12, 9))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

    # Create one triangle for each mesh face
    triangles = vertices[faces]

    # Assign the appropriate material colour to each triangle
    face_colors = [
        MATERIAL_COLORS[material]
        for material in scene.face_materials
    ]

    mesh = Poly3DCollection(
        triangles,
        facecolors=face_colors,
        edgecolors="none",
        alpha=0.95
    )

    ax.add_collection3d(mesh)

    # Scene dimensions
    ax.set_xlim(-50, 50)
    ax.set_ylim(-50, 50)

    z_min = np.min(vertices[:, 2])
    z_max = np.max(vertices[:, 2])

    ax.set_zlim(
        z_min - 1,
        z_max + 3
    )

    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_zlabel("Elevation (m)")

    ax.set_title(
        "Synthetic Airborne LiDAR Scene - Stage 1",
        pad=20
    )

    # Keep the scene proportions visually reasonable
    ax.set_box_aspect((100, 100, 35))

    ax.view_init(
        elev=35,
        azim=-55
    )

    # Material legend
    legend_items = [
        Patch(
            facecolor=color,
            label=material.capitalize()
        )
        for material, color in MATERIAL_COLORS.items()
    ]

    ax.legend(
        handles=legend_items,
        loc="upper left"
    )

    plt.tight_layout()

    if save_path is not None:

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

        print(f"Scene visualization saved to: {save_path}")

    plt.show()
