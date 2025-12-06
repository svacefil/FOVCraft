"""
Core routines for generating sensor-placement instances and optimising them with NSGA-II.
The module keeps the core logic free of CLI/UI code so it can be imported and reused.
"""
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from deap import algorithms, base, creator, tools
from numba import njit

EPS = 1e-9


class LayoutValidationError(ValueError):
    """Raised when a layout file is syntactically correct JSON but semantically invalid."""


def json_default_encoder(obj: Any):
    """Make numpy and boolean scalars JSON serialisable."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serialisable")


def load_layout_file(layout_file_path: Path) -> List[dict]:
    """
    Load and validate a JSON layout file.

    Returns:
        The validated list of area dictionaries.
    Raises:
        FileNotFoundError: if the file cannot be found.
        json.JSONDecodeError: if the file is not valid JSON.
        LayoutValidationError: if required keys or values are missing/invalid.
    """
    layout_file_path = Path(layout_file_path)
    print(f"Loading layout from: {layout_file_path}")
    with open(layout_file_path, "r") as f:
        loaded_data = json.load(f)

    try:
        if not isinstance(loaded_data, dict) or "areas" not in loaded_data:
            raise LayoutValidationError("JSON root must be an object with an 'areas' key.")
        if not isinstance(loaded_data["areas"], list):
            raise LayoutValidationError("'areas' must be a list.")

        validated_areas = []
        required_keys = ["id", "type", "shape"]
        for i, area_dict in enumerate(loaded_data["areas"]):
            if not isinstance(area_dict, dict):
                raise LayoutValidationError(f"Item {i} in 'areas' is not an object.")
            if not all(k in area_dict for k in required_keys):
                raise LayoutValidationError(
                    f"Area {i} (ID: {area_dict.get('id', 'N/A')}) missing required keys: {required_keys}"
                )
            area_type = area_dict["type"]
            if area_type not in ["active", "dead"]:
                raise LayoutValidationError(
                    f"Area {i} (ID: {area_dict['id']}) has invalid type '{area_type}'. "
                    "Must be 'active' or 'dead'."
                )
            shape_dict = area_dict["shape"]
            if not isinstance(shape_dict, dict) or "type" not in shape_dict or "coords" not in shape_dict:
                raise LayoutValidationError(
                    f"Area {i} (ID: {area_dict['id']}) has invalid 'shape' object. Needs 'type' and 'coords'."
                )
            shape_type = shape_dict["type"]
            coords = shape_dict["coords"]
            if shape_type != "rectangle":
                raise LayoutValidationError(
                    f"Area {i} (ID: {area_dict['id']}): Only 'rectangle' shape type is currently supported."
                )
            if not isinstance(coords, list) or len(coords) != 4 or not all(isinstance(n, (int, float)) for n in coords):
                raise LayoutValidationError(
                    f"Area {i} (ID: {area_dict['id']}): Rectangle 'coords' must be a list of "
                    f"4 numbers [x, y, w, h]. Found: {coords}"
                )
            if coords[2] <= 0 or coords[3] <= 0:
                raise LayoutValidationError(
                    f"Area {i} (ID: {area_dict['id']}): Rectangle width (coords[2]) and height (coords[3]) "
                    "must be positive."
                )
            validated_areas.append(area_dict)

        if not validated_areas:
            raise LayoutValidationError("No valid areas found in the layout file.")

        return validated_areas
    except LayoutValidationError as exc:
        raise LayoutValidationError(f"{layout_file_path}: {exc}") from exc


def _is_point_inside_rectangle(px: float, py: float, rect: list, eps: float = EPS) -> bool:
    x, y, w, h = rect
    return (x - eps <= px <= x + w + eps) and (y - eps <= py <= y + h + eps)


def _sector_mask(targets: np.ndarray, sensor_xy: np.ndarray, theta: float,
                 radius: float, fov_deg: float) -> np.ndarray:
    if targets.shape[0] == 0:
        return np.zeros(0, dtype=np.bool_)
    vecs = targets - sensor_xy
    dists_sq = vecs[:, 0] ** 2 + vecs[:, 1] ** 2
    radius_sq = radius ** 2
    mask_radius = dists_sq <= radius_sq
    relevant_indices = np.where(mask_radius)[0]
    if relevant_indices.shape[0] == 0:
        return mask_radius
    vecs_relevant = vecs[relevant_indices, :]
    angs = np.arctan2(vecs_relevant[:, 1], vecs_relevant[:, 0])
    diff = (angs - theta + math.pi) % (2 * math.pi) - math.pi
    fov_rad_half = math.radians(fov_deg) / 2.0
    mask_fov = np.abs(diff) <= fov_rad_half
    final_mask = np.zeros(targets.shape[0], dtype=np.bool_)
    final_mask[relevant_indices] = mask_fov
    return final_mask


def _generate_wall_points(x: float, y: float, w: float, h: float, step: float) -> np.ndarray:
    pts = []
    eps = EPS
    for dx in np.arange(0, w + eps, step):
        pts.append((x + dx, y))
        pts.append((x + dx, y + h))
    for dy in np.arange(step, h - eps, step):
        pts.append((x, y + dy))
        pts.append((x + w, y + dy))
    return np.array(pts, dtype=np.float64)


@njit
def _survival_probability(lam: float, time_period: float) -> float:
    return math.exp(-lam * time_period)


@njit
def _calculate_min_reliability(chosen_sensor_indices: np.ndarray,
                               sensor_lambdas: np.ndarray,
                               all_covered_targets_flat: np.ndarray,
                               sensor_coverage_offsets: np.ndarray,
                               num_targets: int,
                               time_period: float) -> float:
    if num_targets == 0: return 1.0
    if chosen_sensor_indices.shape[0] == 0: return 0.0
    worst_target_reliability = 1.0
    p_fail_chosen = np.empty(chosen_sensor_indices.shape[0], dtype=np.float64)
    for i, sensor_idx in enumerate(chosen_sensor_indices):
        if sensor_idx < 0 or sensor_idx >= sensor_lambdas.shape[0]:
            return -1.0
        p_fail_chosen[i] = 1.0 - _survival_probability(sensor_lambdas[sensor_idx], time_period)

    for target_idx in range(num_targets):
        prob_all_chosen_covering_sensors_fail = 1.0
        target_is_covered_by_at_least_one_chosen = False
        for i, sensor_idx in enumerate(chosen_sensor_indices):
            start = sensor_coverage_offsets[sensor_idx]
            end = sensor_coverage_offsets[sensor_idx + 1]
            target_found_for_this_sensor = False
            for k in range(start, end):
                if all_covered_targets_flat[k] == target_idx:
                    target_found_for_this_sensor = True
                    break
            if target_found_for_this_sensor:
                target_is_covered_by_at_least_one_chosen = True
                prob_all_chosen_covering_sensors_fail *= p_fail_chosen[i]

        reliability_target = 0.0
        if target_is_covered_by_at_least_one_chosen:
            reliability_target = 1.0 - prob_all_chosen_covering_sensors_fail
        worst_target_reliability = min(worst_target_reliability, reliability_target)
    return worst_target_reliability


@njit
def _evaluate_individual(individual_array: np.ndarray,
                         sensor_lambdas: np.ndarray,
                         sensor_costs: np.ndarray,
                         all_covered_targets_flat: np.ndarray,
                         sensor_coverage_offsets: np.ndarray,
                         num_targets: int,
                         time_period: float,
                         min_coverage_per_target: int,
                         min_required_reliability: float
                         ) -> tuple[float, float]:
    chosen_sensor_indices = np.where(individual_array == 1)[0]
    num_chosen_sensors = len(chosen_sensor_indices)
    total_cost = np.sum(sensor_costs[chosen_sensor_indices])

    if min_coverage_per_target > 0 and num_targets > 0:
        for target_idx in range(num_targets):
            coverage_count = 0
            for sensor_idx in chosen_sensor_indices:
                start = sensor_coverage_offsets[sensor_idx]
                end = sensor_coverage_offsets[sensor_idx + 1]
                for k in range(start, end):
                    if all_covered_targets_flat[k] == target_idx:
                        coverage_count += 1
                        break
            if coverage_count < min_coverage_per_target:
                return float('inf'), 0.0

    calculated_min_reliability = 0.0
    if num_chosen_sensors > 0 and num_targets > 0:
        calculated_min_reliability = _calculate_min_reliability(
            chosen_sensor_indices, sensor_lambdas, all_covered_targets_flat,
            sensor_coverage_offsets, num_targets, time_period
        )
        if calculated_min_reliability < 0:
            return float('inf'), 0.0
    elif num_targets == 0:
        calculated_min_reliability = 1.0

    if calculated_min_reliability < min_required_reliability:
        return float('inf'), 0.0
    return total_cost, calculated_min_reliability


def _extract_geometric_areas_from_layout(layout_areas: list) -> Tuple[list, list]:
    active_room_rects = []
    dead_zone_rects = []
    for area in layout_areas:
        shape_info = area.get('shape', {})
        if area.get('type') == 'dead' and shape_info.get('type') == 'rectangle' and shape_info.get('coords'):
            dead_zone_rects.append(shape_info['coords'])
        elif area.get('type') == 'active' and shape_info.get('type') == 'rectangle' and shape_info.get('coords'):
            active_room_rects.append(list(shape_info['coords']))
    print(f"  Identified {len(dead_zone_rects)} dead zone rectangles.")
    print(f"  Identified {len(active_room_rects)} active rectangles.")
    return active_room_rects, dead_zone_rects


def _generate_targets_in_active_areas(
        active_room_rects: list, dead_zone_rects: list, grid_spacing: float
) -> Tuple[list, np.ndarray, int]:
    print("  Generating targets in 'active' areas (excluding dead zones)...")
    targets_list = []
    skipped_targets_count = 0
    for x_rect, y_rect, w_rect, h_rect in active_room_rects:
        xs = np.arange(x_rect + grid_spacing / 2.0, x_rect + w_rect - grid_spacing / 2.0 + EPS, grid_spacing)
        ys = np.arange(y_rect + grid_spacing / 2.0, y_rect + h_rect - grid_spacing / 2.0 + EPS, grid_spacing)
        for xi in xs:
            for yi in ys:
                is_in_dead_zone = any(_is_point_inside_rectangle(xi, yi, dead_rect) for dead_rect in dead_zone_rects)
                if is_in_dead_zone:
                    skipped_targets_count += 1
                else:
                    targets_list.append((xi, yi))
    targets_array = np.array(targets_list, dtype=np.float64) if targets_list else np.empty((0, 2), dtype=np.float64)
    print(f"  Generated {targets_array.shape[0]} target points.")
    if skipped_targets_count > 0:
        print(f"  Skipped {skipped_targets_count} potential targets in dead zones.")
    return targets_list, targets_array, skipped_targets_count


def _generate_sensor_candidates_on_walls(
        active_room_rects: list, dead_zone_rects: list, targets_array: np.ndarray,
        wall_sensor_step: float, sensor_radius: float, sensor_fov_deg: float, sensor_lambda: float
) -> Tuple[dict, int]:
    print("  Generating sensor candidates on walls of 'active' areas (excluding dead zones)...")
    sensors_dict: Dict[str, Dict[str, Any]] = {}
    sensor_count = 0
    skipped_sensors_count = 0
    for x_rect, y_rect, w_rect, h_rect in active_room_rects:
        room_center_x, room_center_y = x_rect + w_rect / 2.0, y_rect + h_rect / 2.0
        wall_pts_array = _generate_wall_points(x_rect, y_rect, w_rect, h_rect, wall_sensor_step)
        for sx_base, sy_base in wall_pts_array:
            if any(_is_point_inside_rectangle(sx_base, sy_base, dead_rect) for dead_rect in dead_zone_rects):
                skipped_sensors_count += 1
                continue
            delta_x, delta_y = room_center_x - sx_base, room_center_y - sy_base
            theta = math.atan2(delta_y, delta_x) if abs(delta_x) > EPS or abs(delta_y) > EPS else 0.0
            sensor_xy = np.array([sx_base, sy_base], dtype=np.float64)
            coverage_mask = _sector_mask(targets_array, sensor_xy, theta, sensor_radius, sensor_fov_deg)
            covered_target_indices = np.where(coverage_mask)[0].tolist()
            if covered_target_indices:
                sensor_count += 1
                sensors_dict[f"S{sensor_count}"] = {
                    "covers": covered_target_indices, "lambda": float(sensor_lambda), "cost": 1.0,
                    "xy": (float(sx_base), float(sy_base)), "theta": float(theta), "fov": float(sensor_fov_deg)}
    print(f"  Generated {len(sensors_dict)} sensor candidates.")
    if skipped_sensors_count > 0:
        print(f"  Skipped {skipped_sensors_count} potential sensors in dead zones.")
    return sensors_dict, skipped_sensors_count


def _compute_target_coverage_counts(targets_list: list, sensors_dict: dict) -> List[int]:
    """Count how many sensors can see each target."""
    coverage_counts = [0] * len(targets_list)
    if not coverage_counts:
        return coverage_counts
    for s_data in sensors_dict.values():
        for idx in s_data.get("covers", []):
            if 0 <= idx < len(coverage_counts):
                coverage_counts[idx] += 1
    return coverage_counts


def _coverage_summary(coverage_counts: List[int]) -> Dict[str, Any]:
    """Produce simple statistics from per-target coverage counts."""
    if not coverage_counts:
        return {"targets": 0, "uncovered": 0, "min": 0, "max": 0, "avg": 0.0}
    counts_array = np.array(coverage_counts, dtype=np.int_)
    return {
        "targets": int(len(coverage_counts)),
        "uncovered": int((counts_array == 0).sum()),
        "min": int(counts_array.min()),
        "max": int(counts_array.max()),
        "avg": float(counts_array.mean())
    }


def _validate_all_targets_potentially_covered(targets_list: list, sensors_dict: dict) -> List[int]:
    """Ensure every target has at least one candidate covering it."""
    coverage_counts = _compute_target_coverage_counts(targets_list, sensors_dict)
    uncovered_target_indices = [idx for idx, count in enumerate(coverage_counts) if count == 0]
    if uncovered_target_indices:
        example_idx = uncovered_target_indices[0]
        example_coord = targets_list[example_idx]
        error_msg = (f"Coverage Error: {len(uncovered_target_indices)} target(s) are not covered by any "
                     f"generated sensor candidate. Example: Target {example_idx} at "
                     f"({example_coord[0]:.2f}, {example_coord[1]:.2f}). Check parameters/layout.")
        raise RuntimeError(error_msg)
    return coverage_counts


def draw_instance(instance_data: dict, output_png_path: Path, *, dpi: int = 150):
    """Visualise layout, targets, and sensor candidates to a PNG file."""
    # Local import to avoid requiring matplotlib for non-plotting workflows.
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 9))
    layout_def = instance_data.get('layout_definition', [])
    targets_coords = instance_data.get('targets', [])
    sensors_dict = instance_data.get('sensors', {})
    has_plotted_active = False
    has_plotted_dead = False
    all_coords_x, all_coords_y = [], []
    if layout_def:
        for area in layout_def:
            area_type = area.get("type", "unknown")
            shape_info = area.get("shape", {})
            shape_type = shape_info.get("type")
            coords = shape_info.get("coords")
            patch = None
            label = None
            if shape_type == 'rectangle' and coords and len(coords) == 4:
                x, y, w, h = coords
                all_coords_x.extend([x, x + w])
                all_coords_y.extend([y, y + h])
                if area_type == 'active':
                    label = 'Active Areas' if not has_plotted_active else None
                    has_plotted_active = True
                    patch = patches.Rectangle((x, y), w, h, fill=False, edgecolor='black', lw=1.5, label=label,
                                              zorder=3)
                elif area_type == 'dead':
                    label = 'Dead Zones' if not has_plotted_dead else None
                    has_plotted_dead = True
                    patch = patches.Rectangle((x, y), w, h, fill=True, edgecolor='gray', facecolor='#EEEEEE', lw=1,
                                              hatch='//', label=label, zorder=2)
                else:
                    patch = patches.Rectangle((x, y), w, h, fill=False, edgecolor='orange', lw=1, linestyle='--',
                                              label='Unknown Area Type', zorder=3)
            if patch:
                ax.add_patch(patch)
    else:
        if not has_plotted_active: ax.plot([], [], color='black', lw=1.5, label='Active Areas (None)')
        if not has_plotted_dead: ax.plot([], [], color='gray', lw=1, hatch='//', label='Dead Zones (None)')
    if targets_coords:
        targets_array = np.array(targets_coords)
        ax.scatter(targets_array[:, 0], targets_array[:, 1], s=10, label=f"Targets ({len(targets_array)})", c='blue',
                   alpha=0.7, zorder=5)
        all_coords_x.extend(targets_array[:, 0])
        all_coords_y.extend(targets_array[:, 1])
    else:
        ax.scatter([], [], s=10, label="Targets (0)", c='blue', alpha=0.7)
    if sensors_dict:
        sensor_coords = np.array([info["xy"] for info in sensors_dict.values()])
        if sensor_coords.size > 0:
            ax.scatter(sensor_coords[:, 0], sensor_coords[:, 1], marker="x", s=50,
                       label=f"Candidates ({len(sensor_coords)})", c='red', zorder=10)
            all_coords_x.extend(sensor_coords[:, 0])
            all_coords_y.extend(sensor_coords[:, 1])
        else:
            ax.scatter([], [], marker="x", s=50, label="Candidates (0)", c='red')
    else:
        ax.scatter([], [], marker="x", s=50, label="Candidates (0)", c='red')
    if all_coords_x and all_coords_y:
        min_x, max_x = min(all_coords_x), max(all_coords_x)
        min_y, max_y = min(all_coords_y), max(all_coords_y)
        x_range = max(max_x - min_x, 1.0)
        y_range = max(max_y - min_y, 1.0)
        padding_x = x_range * 0.05
        padding_y = y_range * 0.05
        ax.set_xlim(min_x - padding_x, max_x + padding_x)
        ax.set_ylim(min_y - padding_y, max_y + padding_y)
    else:
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
    ax.set_aspect("equal")
    ax.legend(fontsize=9)
    plt.xlabel("X (meters)")
    plt.ylabel("Y (meters)")
    plt.title("Apartment Layout, Targets, and Sensor Candidates")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    try:
        fig.savefig(output_png_path, dpi=dpi)
        print(f"  Instance plot saved to: {output_png_path}")
    except Exception as e:
        print(f"ERROR: Could not save instance plot to {output_png_path}: {e}")
    plt.close(fig)


def make_instance(*,
                  layout_areas: list,
                  grid_spacing: float = 0.5,
                  wall_sensor_step: float = 1.0,
                  sensor_radius: float = 10.0,
                  sensor_fov_deg: float = 120.0,
                  sensor_lambda: float,
                  seed: Optional[int] = None
                  ) -> dict:
    """
    Build an instance with targets and candidate sensors from a validated layout.
    The resulting dict is JSON serialisable and can be fed directly to optimise_instance.
    """
    if grid_spacing <= 0:
        raise ValueError("grid_spacing must be positive.")
    if wall_sensor_step <= 0:
        raise ValueError("wall_sensor_step must be positive.")
    if sensor_radius <= 0:
        raise ValueError("sensor_radius must be positive.")
    if sensor_fov_deg <= 0 or sensor_fov_deg > 360:
        raise ValueError("sensor_fov_deg must be in (0, 360].")
    if sensor_lambda < 0:
        raise ValueError("sensor_lambda must be non-negative.")

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    print(f"  Processing layout with {len(layout_areas)} areas.")

    active_room_rects, dead_zone_rects = _extract_geometric_areas_from_layout(layout_areas)

    targets_list, targets_array, _ = _generate_targets_in_active_areas(
        active_room_rects, dead_zone_rects, grid_spacing
    )

    sensors_dict, _ = _generate_sensor_candidates_on_walls(
        active_room_rects, dead_zone_rects, targets_array,
        wall_sensor_step, sensor_radius, sensor_fov_deg, sensor_lambda
    )

    coverage_counts = _validate_all_targets_potentially_covered(targets_list, sensors_dict)
    coverage_stats = _coverage_summary(coverage_counts)
    print(
        "  Coverage summary: "
        f"{coverage_stats['targets']} target(s), "
        f"{coverage_stats['uncovered']} uncovered, "
        f"min/avg/max cover = "
        f"{coverage_stats['min']}/{coverage_stats['avg']:.2f}/{coverage_stats['max']}"
    )

    return {
        "layout_definition": layout_areas,
        "active_room_rects": active_room_rects,
        "targets": targets_list,
        "sensors": sensors_dict,
        "coverage_stats": coverage_stats
    }


def _prepare_optimisation_inputs_from_instance(instance_data: dict) -> Tuple[
    Optional[list], int, int, Optional[np.ndarray], Optional[np.ndarray],
    Optional[np.ndarray], Optional[np.ndarray]
]:
    sensor_ids = list(instance_data["sensors"])
    num_sensors = len(sensor_ids)
    num_targets = len(instance_data.get("targets", []))

    if num_sensors == 0:
        print("  Warning: No sensor candidates. Skipping optimisation.")
        return None, 0, num_targets, None, None, None, None
    if num_targets == 0:
        print("  Warning: No targets. Optimisation is trivial (solution is no sensors).")

    sensor_lambdas = np.array([instance_data["sensors"][sid]["lambda"] for sid in sensor_ids], dtype=np.float64)
    sensor_costs = np.array([instance_data["sensors"][sid]["cost"] for sid in sensor_ids], dtype=np.float64)
    list_of_covered_indices = [instance_data["sensors"][sid]["covers"] for sid in sensor_ids]

    sensor_coverage_offsets = np.zeros(num_sensors + 1, dtype=np.int64)
    current_offset = 0
    for i, covers in enumerate(list_of_covered_indices):
        sensor_coverage_offsets[i] = current_offset
        current_offset += len(covers)
    sensor_coverage_offsets[num_sensors] = current_offset

    if list_of_covered_indices and any(list_of_covered_indices):
        valid_covers = [np.array(c, dtype=np.int64) for c in list_of_covered_indices if c]
        all_covered_targets_flat = np.concatenate(valid_covers) if valid_covers else np.empty(0, dtype=np.int64)
    else:
        all_covered_targets_flat = np.empty(0, dtype=np.int64)

    return (sensor_ids, num_sensors, num_targets, sensor_lambdas, sensor_costs,
            all_covered_targets_flat, sensor_coverage_offsets)


def _initialize_deap_toolbox(
        num_sensors: int, sensor_lambdas: np.ndarray, sensor_costs: np.ndarray,
        all_covered_targets_flat: np.ndarray, sensor_coverage_offsets: np.ndarray,
        num_targets: int, time_period: float,
        min_coverage_per_target: int, min_required_reliability: float
) -> base.Toolbox:
    if not hasattr(creator, "FitnessMulti"):
        creator.create("FitnessMulti", base.Fitness, weights=(-1.0, 1.0))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMulti)

    toolbox = base.Toolbox()
    toolbox.register("attr_bool", random.randint, 0, 1)
    toolbox.register("individual", tools.initRepeat, creator.Individual, toolbox.attr_bool, num_sensors)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("evaluate",
                     lambda ind: _evaluate_individual(
                         np.array(ind, dtype=np.int_),
                         sensor_lambdas,
                         sensor_costs,
                         all_covered_targets_flat,
                         sensor_coverage_offsets,
                         num_targets,
                         time_period,
                         min_coverage_per_target,
                         min_required_reliability
                     ))

    toolbox.register("mate", tools.cxUniform, indpb=0.4)
    toolbox.register("mutate", tools.mutFlipBit, indpb=0.05)
    toolbox.register("select", tools.selNSGA2)
    return toolbox


def _execute_nsga2_algorithm(
        toolbox: base.Toolbox, population_size: int, num_generations: int
) -> tools.ParetoFront:
    population = toolbox.population(n=population_size)
    pareto_front = tools.ParetoFront()
    start_time = time.time()
    algorithms.eaMuPlusLambda(population, toolbox,
                              mu=population_size, lambda_=population_size,
                              cxpb=0.7, mutpb=0.3, ngen=num_generations,
                              stats=None, halloffame=pareto_front, verbose=False)
    end_time = time.time()
    print(f"  Optimisation duration: {end_time - start_time:.2f} seconds")
    return pareto_front


def _format_pareto_front_results(pareto_front: tools.ParetoFront, sensor_ids: list) -> list:
    pareto_solutions = []
    for individual in pareto_front:
        cost_val, rel_val = individual.fitness.values
        if cost_val == float('inf'):
            continue
        num_chosen_actual = sum(individual)
        chosen_ids = [sid for bit, sid in zip(individual, sensor_ids) if bit == 1]
        pareto_solutions.append({
            "cost": float(cost_val),
            "sensors": int(num_chosen_actual),
            "minRel": float(rel_val),
            "IDs": chosen_ids
        })
    return sorted(pareto_solutions, key=lambda x: (x["sensors"], x["cost"]))


def optimise_instance(instance_data: dict, *,
                      num_generations: int,
                      population_size: int,
                      time_period: float,
                      min_coverage_per_target: int,
                      min_required_reliability: float,
                      optimisation_seed: int) -> list:
    """
    Run NSGA-II on the provided instance and return Pareto-optimal solutions.

    Returns:
        A list of solutions (dicts) sorted by (#sensors, cost).
    """
    opt_inputs = _prepare_optimisation_inputs_from_instance(instance_data)
    (sensor_ids, num_sensors, num_targets, sensor_lambdas, sensor_costs,
     all_covered_targets_flat, sensor_coverage_offsets) = opt_inputs

    if sensor_ids is None:
        return []

    if min_coverage_per_target > 0 and num_targets > 0:
        coverage_counts = _compute_target_coverage_counts(
            instance_data.get("targets", []), instance_data.get("sensors", {})
        )
        if coverage_counts and min(coverage_counts) < min_coverage_per_target:
            raise RuntimeError(
                "Coverage requirement cannot be satisfied with generated candidates "
                f"(min required: {min_coverage_per_target}, best achievable: {min(coverage_counts)})."
            )

    random.seed(optimisation_seed)

    toolbox = _initialize_deap_toolbox(
        num_sensors, sensor_lambdas, sensor_costs, all_covered_targets_flat,
        sensor_coverage_offsets, num_targets, time_period,
        min_coverage_per_target, min_required_reliability
    )

    pareto_front = _execute_nsga2_algorithm(toolbox, population_size, num_generations)
    return _format_pareto_front_results(pareto_front, sensor_ids)
