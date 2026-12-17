# `src/firm_ce/optimisation/` — Layer 4: Search Algorithms & Objective Routing

## Summary
The `firm_ce.optimisation` subpackage bridges `Scenario` configuration and the `scalar/` and `tensor/` evaluation backends. It routes objective function bundles according to solver type, backend, and MGA fitness space configuration, and provides solver classes for SciPy Differential Evolution (`single_time`) and Multi-Niche Hierarchical MGA (`mhmga`).

---

## Module Breakdown

### 1. [`directions.py`](./src/firm_ce/optimisation/directions.py)
- **`get_scaled_space_dim_names(scenario, config, scaled_ndim)`**: Resolves canonical dimension names for the active 3-axis MGA space (`energy`/`capacity` basis × `unit_type`/`node`/`none` aggregation × `tensor`/`scalar` backend).
- **`build_semantic_alias_map(dim_names)` & `parse_semantic_direction(expr, dim_names)`**: Translates domain-level linear expressions (e.g. `"+wind -nuclear"`, `"2*solar - 0.5*ocgt"`, or `{name: weight}` dicts) using canonical names and aliases (`wind`, `solar`, `nuclear`, `bio`, `gas`, `bess`, `phes`, `trans`, `vre`, `storage`) into unit vectors in $\mathbb{R}^{\text{scaled\_ndim}}$.
- **`resolve_firm_extrema_directions(scenario, config, scaled_ndim, rng)`**: Resolves `config.mga_extrema_directions` (falling back to legacy `config.mga_extrema_dims`) across `mga` presets (`all`, `all-min`, `all-max`, `simplex`, `diagonals:N`, `sobol-sphere:N`, `all+simplex`, etc.), semantic expressions, `;`/`|`-separated combinations, callables, numeric arrays, and `.npy`/`.csv`/`.json` files, returning a cosine-deduplicated `(K, scaled_ndim)` unit direction matrix.

### 2. [`objective_factory.py`](./src/firm_ce/optimisation/objective_factory.py)
- **`class ObjectiveBundle`**: Frozen dataclass packaging `(func, fargs, return_scaled, space_scaler, scaled_ndim, details, extrema_directions)`.
- **`build_objective_bundle(scenario, config)`**: Routes to the appropriate scalar or tensor population wrapper based on `config.type` (`single_time` vs `mhmga`), `config.backend` (`scalar` vs `tensor`), `config.save_details`, and the 3-axis MGA space configuration (`mga_space_basis`, `mga_space_norm`, `mga_space_agg`), resolving `extrema_directions` upfront so `details_buf` is sized to the exact niche count.

### 3. [`base.py`](./src/firm_ce/optimisation/base.py)
- **`graceful_sigint_handler(algorithm, logger)`**: Context manager that intercepts `SIGINT` (`Ctrl+C`) during Numba execution, sets `algorithm._stop_requested = True`, and waits for the current iteration to finish cleanly before converting binary logs to CSV (with 3x `Ctrl+C` force-kill).
- **`class BaseSolver(ABC)`**: Abstract base class that builds the `ObjectiveBundle` and initialises callback/binary log files in `scenario.solution_dir`.
- **`get_solver(scenario, initial_population=None)`**: Factory function returning `SingleTimeSolver` or `MhmgaSolver`.

### 4. [`de_solver.py`](./src/firm_ce/optimisation/de_solver.py)
- **`class DeSolverBase` & `class SingleTimeSolver`**: Wraps `scipy.optimize.differential_evolution` with deferred vectorized population evaluation, per-iteration `callback.csv` / `current_optimum.csv` / `population.bin` logging, and final CSV conversion.

### 5. [`mhmga_solver.py`](./src/firm_ce/optimisation/mhmga_solver.py)
- **`class MhmgaSolverBase` & `class MhmgaSolver`**: Orchestrates multi-step `MGAProblem` runs using the three-tier `MGAProblem` configuration interface (`configure()`, `update_settings()`, and `update_hyperparameters()`) across optimisation, optional directional extrema (`extrema_directions`, with legacy `extrema_dims` fallback), and stepped diversity niches. Derives checkpoint restart row-count expectations from resolved `extrema_directions`, supports single-niche recombination inspection (`inspect_mhmga_recombination`), `mga-alternatives.csv` export, and binary log finalisation.

### 6. [`solver.py`](./src/firm_ce/optimisation/solver.py)
- Convenience facade re-exporting `BaseSolver`, `DeSolverBase`, `SingleTimeSolver`, `MhmgaSolverBase`, `MhmgaSolver`, `get_solver`, `graceful_sigint_handler`, `convert_binary_logs_to_csv`, and `recover_interrupted_run`.
