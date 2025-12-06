import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

from core import (
    LayoutValidationError,
    draw_instance,
    json_default_encoder,
    load_layout_file,
    make_instance,
    optimise_instance,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Grid-based sensor placement using a predefined JSON layout file.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--layout_file", type=str, required=True,
                        help="Path to the JSON layout file defining building areas.")
    parser.add_argument("--outdir", type=str, default="results_layout_mode",
                        help="Directory to save output files (instance JSON, plot PNG, summary CSV)")
    parser.add_argument("--summary", type=str, default="summary_layout_mode.csv",
                        help="Filename for the summary CSV results within the output directory")
    parser.add_argument("--seed", type=int, default=None,
                        help="Base random seed for optimisation. If None, uses a random seed.")
    parser.add_argument("--draw", action="store_true",
                        help="Generate and save a PNG visualising the layout, targets, and sensors.")
    parser.add_argument("--skip_opt", action="store_true",
                        help="Generate the instance but skip NSGA-II optimisation.")

    inst_group = parser.add_argument_group("Instance Generation Parameters")
    inst_group.add_argument("--grid", type=float, default=0.5, dest="grid_spacing",
                            help="Target grid spacing for placing potential targets (m)")
    inst_group.add_argument("--wall_step", type=float, default=1.0, dest="wall_sensor_step",
                            help="Spacing between sensor candidate locations along walls (m)")
    inst_group.add_argument("--radius", type=float, default=10.0, dest="sensor_radius",
                            help="Sensor detection radius (m)")
    inst_group.add_argument("--fov", type=float, default=120.0, dest="sensor_fov_deg",
                            help="Sensor Field Of View (degrees)")
    inst_group.add_argument("--lambda", type=float, default=2.5e-3, dest="sensor_lambda",
                            help="Sensor failure rate (lambda) used for all sensors")

    opt_group = parser.add_argument_group("Optimization Parameters (NSGA-II)")
    opt_group.add_argument("--generations", "-g", type=int, default=150, dest="num_generations",
                           help="Number of generations for the evolutionary algorithm")
    opt_group.add_argument("--pop", "-p", type=int, default=120, dest="population_size",
                           help="Population size for the evolutionary algorithm")
    opt_group.add_argument("--T", type=float, default=14.0, dest="time_period",
                           help="Time period (e.g., days) for reliability calculation P(Alive) = exp(-lambda*T)")
    opt_group.add_argument("--Rmin", type=float, default=0.70, dest="min_required_reliability",
                           help="Constraint: Minimum required reliability for any target")
    opt_group.add_argument("--r", type=int, default=1, dest="min_coverage_per_target",
                           help="Constraint: Minimum number of sensors covering each target")
    return parser


def _save_instance_json(instance_data: dict, instance_json_path: Path):
    try:
        with open(instance_json_path, "w") as f:
            json.dump(instance_data, f, indent=2, default=json_default_encoder)
        print(f"  Instance data saved to: {instance_json_path}")
    except Exception as e:
        print(f"ERROR saving instance {instance_json_path.name} to JSON: {e}")


def _write_summary(summary_rows: list, summary_path: Path):
    if not summary_rows:
        print("No optimisation results were generated to save in the summary.")
        return
    try:
        fieldnames = ["instance", "sensors", "cost", "minRel", "IDs"]
        with open(summary_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Results summary saved to: {summary_path}")
    except Exception as csv_e:
        print(f"ERROR writing summary CSV to {summary_path}: {csv_e}")


def _print_coverage_stats(instance_data: dict):
    coverage_stats = instance_data.get("coverage_stats")
    if not coverage_stats:
        return
    print(
        "  Coverage stats -> "
        f"{coverage_stats['targets']} target(s), "
        f"{coverage_stats['uncovered']} uncovered, "
        f"min/avg/max cover: {coverage_stats['min']}/"
        f"{coverage_stats['avg']:.2f}/{coverage_stats['max']}"
    )


def run(args: argparse.Namespace):
    output_dir = Path(args.outdir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_seed = args.seed if args.seed is not None else random.randint(0, 2 ** 32 - 1)
    print(f"--- Sensor Placement Optimisation (Layout File Mode) ---")
    print(f"Using base random seed: {base_seed}")
    if args.seed is not None:
        random.seed(base_seed)
        np.random.seed(base_seed)

    layout_file_path = Path(args.layout_file)
    try:
        layout_data_areas = load_layout_file(layout_file_path)
        print(f"Successfully validated {len(layout_data_areas)} areas from file.")
    except (FileNotFoundError, json.JSONDecodeError, LayoutValidationError) as e:
        print(f"ERROR loading layout: {e}")
        sys.exit(1)

    instance_basename = f"instance_{layout_file_path.stem}"
    run_mode_info = f"Layout File: {layout_file_path.name}"
    instance_json_path = output_dir / f"{instance_basename}.json"
    instance_png_path = output_dir / f"{instance_basename}.png"

    summary_rows = []
    total_start_time = time.time()
    print(f"\n--- Processing Instance: {instance_basename} ---")

    try:
        instance_data = make_instance(
            layout_areas=layout_data_areas,
            grid_spacing=args.grid_spacing,
            wall_sensor_step=args.wall_sensor_step,
            sensor_radius=args.sensor_radius,
            sensor_fov_deg=args.sensor_fov_deg,
            sensor_lambda=args.sensor_lambda,
            seed=None  # reproducibility controlled by --seed
        )
        _print_coverage_stats(instance_data)
        _save_instance_json(instance_data, instance_json_path)

        if args.draw:
            draw_instance(instance_data, instance_png_path)

        if args.skip_opt:
            print("  Skipping optimisation as requested (--skip_opt).")
            summary_rows.append({
                "instance": instance_json_path.name,
                "sensors": len(instance_data.get("sensors", {})),
                "cost": "SKIPPED",
                "minRel": "SKIPPED",
                "IDs": "SKIPPED"
            })
        elif instance_data.get('sensors'):
            optimisation_seed = base_seed
            pareto_results = optimise_instance(
                instance_data,
                num_generations=args.num_generations,
                population_size=args.population_size,
                time_period=args.time_period,
                min_coverage_per_target=args.min_coverage_per_target,
                min_required_reliability=args.min_required_reliability,
                optimisation_seed=optimisation_seed
            )
            print(f"  Optimisation complete. Found {len(pareto_results)} Pareto solution(s).")
            if not pareto_results:
                print("  No feasible solutions found under the current constraints.")

            for sol in pareto_results:
                summary_rows.append({
                    "instance": instance_json_path.name,
                    "sensors": sol["sensors"],
                    "cost": f"{sol['cost']:.2f}",
                    "minRel": f"{sol['minRel']:.6f}",
                    "IDs": ";".join(sol["IDs"])
                })
        else:
            print(f"  Skipping optimisation for {instance_basename} as no sensor candidates were generated.")
            summary_rows.append({
                "instance": instance_json_path.name,
                "sensors": 0,
                "cost": "N/A",
                "minRel": "N/A",
                "IDs": "NO_SENSORS_GENERATED"
            })
    except ValueError as e:
        print(f"Invalid configuration for {instance_basename}: {e}")
        summary_rows.append({
            "instance": instance_basename, "sensors": "ERROR", "cost": "ERROR",
            "minRel": "ERROR", "IDs": f"ValueError: {e}"
        })
    except RuntimeError as e:
        print(f"ERROR processing instance {instance_basename}: {e}")
        summary_rows.append({
            "instance": instance_basename, "sensors": "ERROR", "cost": "ERROR",
            "minRel": "ERROR", "IDs": f"RuntimeError: {e}"
        })
    except Exception as e:
        print(f"UNEXPECTED ERROR processing instance {instance_basename}: {e}")
        import traceback
        traceback.print_exc()
        summary_rows.append({
            "instance": instance_basename, "sensors": "ERROR", "cost": "ERROR",
            "minRel": "ERROR", "IDs": f"UnexpectedError: {e}"
        })

    total_end_time = time.time()
    print(f"\n--- Run Summary ({run_mode_info}) ---")
    print(f"Total processing time: {total_end_time - total_start_time:.2f} seconds")
    _write_summary(summary_rows, output_dir / args.summary)


def main():
    parser = _build_parser()
    run(parser.parse_args())


if __name__ == "__main__":
    main()
