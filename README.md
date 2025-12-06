# FOVCraft

Sensor placement playground for indoor layouts. Given a JSON layout of active areas (rooms) and dead zones (furniture, walls), the tool generates a grid of target points, places sensor candidates along walls, and runs an NSGA-II optimisation to minimise cost while maximising reliability.

## Install
```bash
pip install -r requirements.txt
```

## Usage
Generate an instance, draw it, and optimise:
```bash
python main.py --layout_file my_complex_layout.json --draw
```

Key flags:
- `--grid` spacing between target points (m)
- `--wall_step` spacing between sensor candidates on walls (m)
- `--radius` sensor detection radius (m)
- `--fov` field of view in degrees
- `--lambda` sensor failure rate (lambda)
- `--generations` and `--pop` NSGA-II controls
- `--Rmin` minimum required reliability per target
- `--r` minimum number of sensors covering each target
- `--skip_opt` generate instances only (no optimisation)
- `--draw` save a PNG visualisation alongside the JSON instance

Results go to `--outdir` (default `results_layout_mode`):
- `instance_<layout>.json`: generated targets and sensor candidates
- `instance_<layout>.png`: optional plot when `--draw` is set
- `summary_layout_mode.csv`: Pareto summary of solutions

Reproducibility: pass `--seed` to reuse the same target grid, wall candidates, and optimisation run.

## Layout format
Layouts are JSON objects containing an `areas` array. Each area needs:
- `id`: unique name
- `type`: `"active"` (rooms) or `"dead"` (obstacles/windows)
- `shape`: only rectangles are supported: `{ "type": "rectangle", "coords": [x, y, w, h] }`

See `my_complex_layout.json` for an example.
