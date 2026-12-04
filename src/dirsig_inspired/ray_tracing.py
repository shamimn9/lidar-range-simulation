
"""
DIRSIG-inspired airborne LiDAR simulator
Stage 3: 3D ray tracing and first-surface detection.
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from scene import MATERIAL_COLORS


# ============================================================
# 1. RAY-TRIANGLE INTERSECTION
# ============================================================

def intersect_ray_mesh(
    ray_origin,
    ray_direction,
    vertices,
    faces,
    epsilon=1e-9
):
    """Find the nearest ray-triangle intersection."""

    if len(faces) == 0:
        return None

    triangles = vertices[faces]

    v0 = triangles[:, 0]
    v1 = triangles[:, 1]
    v2 = triangles[:, 2]

    edge1 = v1 - v0
    edge2 = v2 - v0

    h = np.cross(
        np.broadcast_to(ray_direction, edge2.shape),
        edge2
    )

    a = np.einsum("ij,ij->i", edge1, h)

    valid = np.abs(a) > epsilon

    f = np.zeros_like(a)
    f[valid] = 1.0 / a[valid]

    s = ray_origin - v0

    u = f * np.einsum("ij,ij->i", s, h)

    q = np.cross(s, edge1)

    v = f * np.einsum("ij,j->i", q, ray_direction)

    t = f * np.einsum("ij,ij->i", edge2, q)

    valid &= u >= -epsilon
    valid &= v >= -epsilon
    valid &= u + v <= 1.0 + epsilon
    valid &= t > epsilon

    if not np.any(valid):
        return None

    valid_indices = np.flatnonzero(valid)

    nearest_index = valid_indices[
        np.argmin(t[valid_indices])
    ]

    nearest_distance = float(t[nearest_index])

    intersection_point = (
        ray_origin + nearest_distance * ray_direction
    )

    # Calculate triangle surface normal
    triangle = triangles[nearest_index]

    edge_a = triangle[1] - triangle[0]
    edge_b = triangle[2] - triangle[0]

    surface_normal = np.cross(edge_a, edge_b)

    normal_length = np.linalg.norm(surface_normal)

    if normal_length > epsilon:
        surface_normal = surface_normal / normal_length
    else:
        surface_normal = np.array([0.0, 0.0, 1.0])

    return {
        "point": intersection_point,
        "distance": nearest_distance,
        "triangle_index": int(nearest_index),
        "normal": surface_normal
    }


# ============================================================
# 2. SPLIT SCENE METADATA BY MESH
# ============================================================

def split_materials(scene):

    result = []
    offset = 0

    for faces in scene.faces:

        count = len(faces)

        result.append(
            scene.face_materials[offset:offset + count]
        )

        offset += count

    return result


def split_objects(scene):

    result = []
    offset = 0

    for faces in scene.faces:

        count = len(faces)

        result.append(
            scene.face_objects[offset:offset + count]
        )

        offset += count

    return result


# ============================================================
# 3. TRACE ONE RAY AGAINST THE COMPLETE SCENE
# ============================================================

def trace_single_ray(
    scene,
    ray_origin,
    ray_direction
):

    nearest_hit = None

    materials_by_mesh = split_materials(scene)
    objects_by_mesh = split_objects(scene)

    for vertices, faces, materials, objects in zip(
        scene.vertices,
        scene.faces,
        materials_by_mesh,
        objects_by_mesh
    ):

        hit = intersect_ray_mesh(
            ray_origin,
            ray_direction,
            vertices,
            faces
        )

        if hit is None:
            continue

        if (
            nearest_hit is None
            or hit["distance"] < nearest_hit["distance"]
        ):

            triangle_index = hit["triangle_index"]

            nearest_hit = {
                "point": hit["point"],
                "distance": hit["distance"],
                "object": objects[triangle_index],
                "material": materials[triangle_index],
                "triangle_index": triangle_index,
                "normal": hit["normal"]
            }

    return nearest_hit


# ============================================================
# 4. TRACE A COMPLETE SCAN
# ============================================================

def trace_scan(scene, sensor, scan_results):

    traced_results = []

    for beam_number, beam in enumerate(
        scan_results,
        start=1
    ):

        hit = trace_single_ray(
            scene,
            sensor.position,
            beam["direction"]
        )

        traced_results.append({

            "beam_number": beam_number,

            "angle_deg": beam["angle_deg"],

            "direction": beam["direction"],

            "hit": hit

        })

    return traced_results


# ============================================================
# 5. TRACE MULTIPLE SCAN LINES
# ============================================================

def trace_multiple_scan_lines(
    scene,
    sensor_positions,
    sensor_class
):

    all_results = []

    for line_number, (sensor_x, sensor_y) in enumerate(
        sensor_positions,
        start=1
    ):

        sensor = sensor_class(
            altitude=500.0,
            max_scan_angle_deg=20.0,
            number_of_beams=81,
            sensor_x=sensor_x,
            sensor_y=sensor_y
        )

        scan_results = sensor.generate_scan()

        traced_results = trace_scan(
            scene,
            sensor,
            scan_results
        )

        for result in traced_results:

            result["scan_line"] = line_number

            result["sensor_position"] = (
                sensor.position.copy()
            )

        all_results.extend(traced_results)

    return all_results


# ============================================================
# 6. PRINT RAY-TRACING RESULTS
# ============================================================

def print_trace_results(traced_results):

    print("\nFIRST-SURFACE DETECTION RESULTS")
    print("=" * 105)

    hit_count = 0

    for result in traced_results:

        hit = result["hit"]

        if hit is None:
            continue

        hit_count += 1

        point = hit["point"]

        print(
            f"Line {result['scan_line']} | "
            f"Beam {result['beam_number']} | "
            f"Angle {result['angle_deg']:.2f} deg | "
            f"Object {hit['object']} | "
            f"Material {hit['material']} | "
            f"Range {hit['distance']:.3f} m | "
            f"XYZ {point}"
        )

    total = len(traced_results)

    print("\nTotal beams:", total)
    print("Surface intersections:", hit_count)
    print("Missed beams:", total - hit_count)

    if total:
        print(
            "Geometric hit percentage:",
            f"{100 * hit_count / total:.2f}%"
        )


# ============================================================
# 7. VISUALIZE RAY-TRACING RESULTS
# ============================================================

def plot_ray_tracing(
    scene,
    traced_results,
    save_path=None
):

    fig = plt.figure(figsize=(14, 10))

    ax = fig.add_subplot(
        111,
        projection="3d"
    )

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
        alpha=0.75
    )

    ax.add_collection3d(mesh)

    sensor_positions = {}

    for result in traced_results:

        line_number = result["scan_line"]

        origin = result["sensor_position"]

        sensor_positions[line_number] = origin

        hit = result["hit"]

        if hit is None:
            continue

        point = hit["point"]

        ax.plot(
            [origin[0], point[0]],
            [origin[1], point[1]],
            [origin[2], point[2]],
            color="blue",
            linewidth=0.8,
            alpha=0.25
        )

        ax.scatter(
            point[0],
            point[1],
            point[2],
            color=MATERIAL_COLORS[hit["material"]],
            edgecolors="black",
            s=18
        )

    for line_number, origin in sensor_positions.items():

        ax.scatter(
            origin[0],
            origin[1],
            origin[2],
            color="red",
            marker="^",
            s=130,
            label=f"Sensor line {line_number}"
        )

    ax.set_xlim(-220, 220)
    ax.set_ylim(-220, 220)
    ax.set_zlim(-5, 550)

    ax.set_xlabel("Across-track X (m)")
    ax.set_ylabel("Along-track Y (m)")
    ax.set_zlabel("Elevation Z (m)")

    ax.set_title(
        "Airborne LiDAR - 3D Ray Tracing\n"
        "Nearest Surface Intersection"
    )

    ax.set_box_aspect((440, 440, 555))

    ax.view_init(
        elev=22,
        azim=-55
    )

    ax.legend(loc="upper left")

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

        print(
            "\nRay-tracing visualization saved to:",
            save_path
        )

    plt.show()
