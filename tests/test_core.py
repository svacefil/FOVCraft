import unittest

from core import make_instance, optimise_instance


class TestOptimiseInstance(unittest.TestCase):
    def setUp(self):
        self.layout = [{"id": "R1", "type": "active", "shape": {"type": "rectangle", "coords": [0, 0, 2, 2]}}]
        self.instance_data = make_instance(
            layout_areas=self.layout, grid_spacing=2, wall_sensor_step=1,
            sensor_radius=3, sensor_fov_deg=360, sensor_lambda=0.01, seed=123
        )

    def test_runs_with_simple_instance(self):
        self.assertEqual(len(self.instance_data["targets"]), 1)
        self.assertTrue(len(self.instance_data["sensors"]) > 0)

        results = optimise_instance(
            self.instance_data,
            num_generations=5, population_size=10,
            time_period=10, min_coverage_per_target=1,
            min_required_reliability=0.5, optimisation_seed=123
        )
        self.assertIsInstance(results, list)
        if results:
            self.assertIsInstance(results[0], dict)
            self.assertIn("cost", results[0])
            self.assertIn("sensors", results[0])
            self.assertIn("minRel", results[0])
            self.assertIn("IDs", results[0])

    def test_no_sensors_input(self):
        instance_no_sensors = {
            "layout_definition": self.layout, "active_room_rects": [[0, 0, 2, 2]],
            "targets": [(1.0, 1.0)], "sensors": {}
        }
        results = optimise_instance(
            instance_no_sensors,
            num_generations=5, population_size=10,
            time_period=10, min_coverage_per_target=1,
            min_required_reliability=0.5, optimisation_seed=123
        )
        self.assertEqual(results, [])

    def test_no_targets_input(self):
        sensors_for_no_targets = {
            "S1": {"covers": [], "lambda": 0.01, "cost": 1.0, "xy": (0.0, 0.0), "theta": 0, "fov": 360}
        }
        instance_no_targets = {
            "layout_definition": self.layout, "active_room_rects": [[0, 0, 2, 2]],
            "targets": [], "sensors": sensors_for_no_targets
        }
        results = optimise_instance(
            instance_no_targets,
            num_generations=5, population_size=10,
            time_period=10, min_coverage_per_target=0,
            min_required_reliability=0.0, optimisation_seed=123
        )
        self.assertIsInstance(results, list)
        if results:
            found_optimal_no_target_solution = False
            for sol in results:
                if sol["sensors"] == 0 and sol["cost"] == 0.0 and abs(sol["minRel"] - 1.0) < 1e-9:
                    found_optimal_no_target_solution = True
                    break
            self.assertTrue(found_optimal_no_target_solution,
                            f"Should find a zero-sensor solution for no targets. Got: {results}")

    def test_output_format_and_feasibility(self):
        min_rel_constraint = 0.9
        # For lambda=0.01, T=10, P(Alive) = exp(-0.1) approx 0.9048. So one sensor is enough.
        results = optimise_instance(
            self.instance_data,  # 1 target, all sensors cover it
            num_generations=10, population_size=20,
            time_period=10, min_coverage_per_target=1,
            min_required_reliability=min_rel_constraint, optimisation_seed=12345
        )
        self.assertTrue(len(results) > 0, "Should find at least one solution")
        for sol in results:
            self.assertIsInstance(sol, dict)
            self.assertIn("cost", sol)
            self.assertIn("sensors", sol)
            self.assertIn("minRel", sol)
            self.assertIn("IDs", sol)
            self.assertIsInstance(sol["IDs"], list)
            self.assertAlmostEqual(sol["cost"], float(sol["sensors"]))
            self.assertGreaterEqual(sol["minRel"], min_rel_constraint - 1e-9,
                                    f"Solution {sol} failed reliability constraint")
            self.assertTrue(sol["sensors"] >= 1, "Solution should use at least one sensor for min_coverage=1")

    def test_seed_reproducibility_basic(self):
        params = {
            "num_generations": 3, "population_size": 5,
            "time_period": 10, "min_coverage_per_target": 1,
            "min_required_reliability": 0.1
        }
        simple_layout = [{"id": "R1", "type": "active", "shape": {"type": "rectangle", "coords": [0, 0, 1, 1]}}]
        repro_instance_data = make_instance(
            layout_areas=simple_layout, grid_spacing=1, wall_sensor_step=0.5,
            sensor_radius=2, sensor_fov_deg=360, sensor_lambda=0.001, seed=777
        )

        results1 = optimise_instance(repro_instance_data, **params, optimisation_seed=777)
        results2 = optimise_instance(repro_instance_data, **params, optimisation_seed=777)

        self.assertEqual(len(results1), len(results2),
                         "Number of Pareto solutions should be the same for the same seed")

        key_func = lambda s: (s["sensors"], s["cost"], s["minRel"])
        results1.sort(key=key_func)
        results2.sort(key=key_func)

        for r1, r2 in zip(results1, results2):
            self.assertEqual(r1["sensors"], r2["sensors"], "Sensor count mismatch for sorted solutions")
            self.assertAlmostEqual(r1["cost"], r2["cost"], places=5, msg="Cost mismatch")
            self.assertAlmostEqual(r1["minRel"], r2["minRel"], places=5, msg="Reliability mismatch")
            self.assertEqual(set(r1["IDs"]), set(r2["IDs"]), "Sensor ID sets mismatch")


if __name__ == "__main__":
    unittest.main()
