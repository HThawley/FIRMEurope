# `src/firm_ce/tensor/` — Layer 3B: Tensor Backend

## Summary
The `firm_ce.tensor` subpackage implements the high-throughput **Tensor Backend** of FIRM_CE. Rather than iterating over dictionaries of individual asset `@jitclass` objects, it aggregates nodal capacities, time-series traces, and operational states into contiguous 2D `(N_intervals, N_nodes)` and 3D `(N_intervals, N_nodes, K)` NumPy/Numba arrays. This enables SIMD vectorisation, zero-allocation thread-local `SolutionTensor` pooling across `prange` workers, and fast forward/reverse sweep dispatch with Dijkstra pathfinding.

---

## Naming, Prefix, Suffix & Axis Conventions

All domain attributes in `StaticTensor`, `CostTensor`, `AssetTensor`, and `OperationTensor` follow a strict underscore-delimited `<Prefix>_<stem>[_<Suffix>]` scheme, allowing CamelCase for multi-character prefixes (`Ex`, `Cnew`, `Cf`, `Infl`, `Eff`, `Soc`, `Soc0`, `Spill`).

### 1. Dimension Counts (`N_*` in `StaticTensor`) & Loop Indices
| Count Attribute | Loop Index | Description |
| :--- | :---: | :--- |
| `static.N_nodes` | `n` | Number of network nodes (`0 .. N_nodes - 1`) |
| `static.N_intervals` | `t` | Number of simulation time intervals (`0 .. N_intervals - 1`) |
| `static.N_stor` | `s` | Number of storage technology tiers (`0 .. N_stor - 1`, fixed at `4`) |
| `static.N_hyd` | `h` | Number of dispatchable hydro tiers (`0 .. N_hyd - 1`, fixed at `2`) |
| `static.N_baseload` | `m` | Number of dispatchable baseload tiers (`0 .. N_baseload - 1`, currently `1`: nuclear) |
| `static.N_peak` | `k` | Number of flexible peaking tiers (`0 .. N_peak - 1`, fixed at `3`) |
| `static.N_hvi` | `l` | Number of major interconnectors (`0 .. N_hvi - 1`) |
| `static.N_years` | `y` | Number of modelled calendar years (`0 .. N_years - 1`) |

### 2. Tensor Prefixes & Suffixes
- **`N_<stem>`** (`solution.static`): Dimension and technology counts (`N_nodes`, `N_intervals`, `N_stor`, `N_hyd`, `N_peak`, `N_hvi`, `N_years`).
- **`Ex_<stem>[_<P|E>]`** (`solution.static`): Existing (initial) nodal or line capacities in GW (`_P` or generators/lines) or GWh (`_E`) (`Ex_ror`, `Ex_nuke`, `Ex_lines`, `Ex_hyd_P`, `Ex_hyd_E`, `Ex_stor_P`, `Ex_stor_E`).
- **`C_<stem>[_<P|E>]`** (`solution.assets`): Total installed nodal or line capacities (existing + candidate new build) in GW (`_P` or generators/lines) or GWh (`_E`) (`C_pfix`, `C_psat`, `C_offw`, `C_onsw`, `C_peak`, `C_nuke`, `C_nlte`, `C_stor_P`, `C_stor_E`, `C_hyd_P`, `C_hyd_E`, `C_lines`).
- **`Cnew_<stem>[_<P|E>]`** (`solution.assets`): Candidate new-build capacities where disambiguation from legacy capacity is required (`Cnew_phes_P`, `Cnew_phes_E`).
- **`F_<stem>[_<P|E>]`** (`solution.static.costs`): Annualised fixed cost coefficients (capital annuity + FOM) (`F_pfix`, `F_psat`, `F_offw`, `F_onsw`, `F_biog`, `F_biom`, `F_ocgt`, `F_nuke`, `F_nlte`, `F_aa_phes_P`, `F_aa_phes_E`, `F_e_phes_P`, `F_e_phes_E`, `F_b4_P`, `F_b2_P`, `F_lines`).
- **`V_<stem>`** (`solution.static.costs`): Variable cost coefficients (VOM + fuel) (`V_pfix`, `V_psat`, `V_offw`, `V_onsw`, `V_biog`, `V_biom`, `V_ocgt`, `V_nuke`, `V_nlte`, `V_phes`, `V_b4`, `V_b2`, `V_lines`).
- **`Cf_<stem>[_sum]`** (`solution.static`): Exogenous dimensionless capacity factor traces `(N_intervals, N_nodes)` (`Cf_pfix`, `Cf_psat`, `Cf_offw`, `Cf_onsw`, `Cf_nuke`, `Cf_nlte`) and horizon sums `(N_nodes,)` (`Cf_pfix_sum`, ...).
- **`Infl_<stem>`** (`solution.static`): Exogenous natural inflow energy traces in GWh/interval (`Infl_phes`, `Infl_hyd`).
- **`Eff_<stem>[_<chg|dis>]`** (`solution.static`): Efficiency vectors (`Eff_stor_chg`, `Eff_stor_dis`, `Eff_hyd_dis`, `Eff_lines`).
- **`B_<stem>`** (`solution.static`): Annual flexible fuel budgets `B_peak (N_years, N_peak - 1)` in GWh/year (`0` = biomass, `1` = biogas).
- **`Avail_<stem>` / `Min_<stem>` / `Init_soc_<stem>`** (`solution.static`): Generator availability derating (`Avail_base`, `Avail_peak`), baseload must-run floor (`Min_base`), and storage/hydro initial SOC fractions (`Init_soc_stor`, `Init_soc_hyd`).
- **`R_<stem>_mask`** (`solution.static`): Nodal technology presence masks (`R_nuke_mask`, `R_nlte_mask`).
- **`X_<stem>_<offset|nodes|len>`** (`solution.static`): Decision-vector (`x`) slice descriptors mapping candidate builds to nodal indices.
- **`P_<stem>`** (`solution.static` & `solution.operations`): Nodal and transmission power time-series matrices in GW (`P_load`, `P_ror`, `P_netload_ror`, `P_netload`, `P_unbalanced`, `P_deficit`, `P_curtail`, `P_import`, `P_netflow`, `P_charge`, `P_discharge`, `P_hyd`, `P_peak`, `P_pfix`, `P_psat`, `P_offw`, `P_onsw`, `P_nuke`).
- **`Soc_<stem>`** (`solution.operations`): End-of-interval stored energy (state of charge) time-series matrices in GWh (`Soc_stor`, `Soc_hyd`).
- **`Soc0_<stem>`** (`solution.operations`): Initial state-of-charge boundary conditions in GWh at `t = 0` (`Soc0_stor`, `Soc0_hyd`).
- **`Spill_<stem>`** (`solution.operations`): Overflow spillage energy time-series matrices in GWh (`Spill_phes`, `Spill_hyd`).
- **`W_<stem>`** (`solution.operations`): Pre-allocated transient single-step working/scratch buffers (`W_cap_fwd`, `W_rolling_deficits`, `W_surplus`, `W_fill`, `W_stor_min_future`, `W_stor_max_future`, `W_rem_peak_budget`, etc.).

### 3. Canonical Technology Stems & Index Axes
- **Technology Stems:** `pfix` (fixed PV), `psat` (single-axis tracking PV), `offw` (offshore wind), `onsw` (onshore wind), `nuke` (new nuclear), `nlte` (nuclear life-extension), `ror` (run-of-river), `biom` (biomass), `biog` (biogas), `ocgt` (open-cycle gas turbine), `peak` (peaking fleet), `stor` (storage fleet), `hyd` (dispatchable hydro fleet), `phes` / `aa_phes` / `e_phes` (pumped hydro), `b4` (4h battery), `b2` (2h battery), `lines` (major interconnectors).
- **Storage `s in {0..3}`** (ordered longest $\rightarrow$ shortest duration; duration ranking is assumed, not enforced):
  - `s = 0`: Open-loop pumped hydro (`olphes`) — receives natural inflow `Infl_phes` and records overflow in `Spill_phes`.
  - `s = 1`: Closed-loop / new pumped hydro (`clphes`, `aa_phes`, `e_phes`).
  - `s = 2`: 4-hour battery (`bess4h`).
  - `s = 3`: 2-hour battery (`bess2h`).
- **Hydro `h in {0..1}`**:
  - `h = 0`: Pondage hydro (`pond`) — short-duration daily/weekly buffer; dispatched before storage.
  - `h = 1`: Seasonal reservoir hydro (`hydro`) — long-duration buffer; dispatched after storage.
- **Baseload `m in {0 .. N_baseload - 1}`** (ordered by dispatch merit order; currently `N_baseload = 1`, extensible to e.g. coal):
  - `m = 0`: Nuclear (`nuke`) — must-run floor `C_base_floor = min(Min_base, Avail_base) * C_nuke` subtracted in `P_netload`, flexible band `C_base_flex = max(0, Avail_base - Min_base) * C_nuke` dispatched via `P_base_flex` in Pass 2a/2b.
- **Peak `k in {0..2}`** (ordered by dispatch merit order):
  - `k = 0`: Biomass (`biom`) — subject to shared annual fuel budget `B_peak[y, 0]`.
  - `k = 1`: Biogas (`biog`) — subject to shared annual fuel budget `B_peak[y, 1]`.
  - `k = 2`: Open-cycle gas turbine (`ocgt`) — unconstrained annual fuel.

---

## Submodules

### 1. `entities/` — Contiguous Tensor `@jitclass` Containers
- **[`entities/network.py`](./src/firm_ce/tensor/entities/network.py)**:
  - `GenerateTensorNetwork`: Compiles major transmission lines into a compressed CSR-style adjacency list (`neigh_neighbors`, `neigh_lines`, `neigh_offsets`).
- **[`entities/costs.py`](./src/firm_ce/tensor/entities/costs.py)**:
  - `CostTensor`: Pre-calculates nodal fixed (`F_*`) and variable (`V_*`) cost coefficients per technology and nodal `E_aa_max` bounds for PHES apportionment.
- **[`entities/static.py`](./src/firm_ce/tensor/entities/static.py)**:
  - `StaticTensor`: Immutable scenario-wide arrays (counts `N_*`, efficiencies `Eff_*`, capacity factor matrices `Cf_*`, inflows `Infl_*`, exogenous power traces `P_load` / `P_ror` / `P_netload_ror`, existing capacities `Ex_*`, x-vector slice descriptors `X_*`, CSR network topology, and `CostTensor`).
- **[`entities/assets.py`](./src/firm_ce/tensor/entities/assets.py)**:
  - `AssetTensor`: Maps a candidate decision vector `x` into nodal total capacities (`C_*`) and new-build PHES capacities (`Cnew_phes_P`, `Cnew_phes_E`).
- **[`entities/operations.py`](./src/firm_ce/tensor/entities/operations.py)**:
  - `OperationTensor` & `reset_operations`: Pre-allocates and resets all `(N_intervals, N_nodes, ...)` operational power (`P_*`), state-of-charge (`Soc_*`, `Soc0_*`), spillage (`Spill_*`), and working/scratch (`W_*`) buffers without heap allocation.

### 2. Simulation Engine (`dynamics.py`, `interconnection.py`, `forward_pass.py`, `reverse_pass.py`, `simulation.py`)
- **[`dynamics.py`](./src/firm_ce/tensor/dynamics.py)**:
  - Nodal power balance invariant (`UpdateUnbalancedt`), must-run hydro/open-loop PHES spill-prevention floors (`GetHydroMinGen`, `GetPhesMinGen`, `GetNaiveCurtailDeficit`), local storage charging (`_charge_local_node`, `UpdateLocalCharge`) and local reserve discharging (`_discharge_local_storage_tiers`, `_discharge_local_hydro_tier`, `_discharge_local_node`, `UpdateLocalChargeDischarge`, `UpdateLocalDischarge`).
  - Short-duration (`GetShortDurSurplust`) and long-duration (`GetLongDurSurplust`) network reserve aggregation, post-reverse-pass storage discharge & ledger reconciliation (`CommitTrickle`), end-of-interval SOC & spillage updates (`UpdateSOCt`), and shared annual flexible fuel budget management (`ResetAnnualBudgets`, `GetPeakHeadroom`, `DispatchPeak`, `GetTotalPeakHeadroomBound`).
- **[`interconnection.py`](./src/firm_ce/tensor/interconnection.py)**:
  - `Interconnection(...)`: Greedy maximum-efficiency backward Dijkstra pathfinding over the CSR transmission graph (`_update_line_dir_state`, `_restore_unmet_fills`), accounting for counter-flow loss recovery (`1 / Eff_lines[l]`) vs co-directional losses (`Eff_lines[l]`), transitive unreachability pruning on failed searches, and paused-Dijkstra tree continuation across source-limited augmentations.
- **[`forward_pass.py`](./src/firm_ce/tensor/forward_pass.py)**:
  - `ForwardPassRenewables`: 7-stage chronological sweep for must-run overflow floors, direct VRE surplus-to-deficit routing (`_route_and_update_unbalanced`), local storage/hydro cycling, short- and long-duration network reserve sharing, surplus export to remote storage charging headroom (`GetForwardStorageHeadroom`), and SOC accrual.
  - `ForwardPassBaseload` & `ForwardPassPeak`: Chronological merit-order dispatch for flexible baseload tiers (`m = 0..N_baseload-1`: `LocalDispatchBaseloadTier`, `NetworkDispatchBaseloadTier`) and flexible peaking tiers (`k = 0..2`: `LocalDispatchPeakTier`, `NetworkDispatchPeakTier`).
- **[`reverse_pass.py`](./src/firm_ce/tensor/reverse_pass.py)**:
  - `ReversePassHydro`, `ReversePassBaseload`, & `ReversePassPeak`: Backward sweeps (`t = N_intervals - 1 .. 0`) to pre-charge storage ahead of deficit events using spare longer-duration storage/hydro headroom (`TrickleStorageHydro`), spare flexible baseload (`TrickleBaseload`, `LocalTrickleBaseloadTier`, `NetworkTrickleBaseloadTier`), or spare flexible peaking (`TricklePeak`, `LocalTrickleTier`, `NetworkTrickleTier`).
  - Uses pre-pass CSR donor reachability BFS (`ComputeHydroDonorReachability`, `ComputeBaseloadDonorReachability`, `ComputePeakDonorReachability`) to prune unreachable nodes, enforces hybrid discharge-power and future-energy-envelope caps (`UpdateRollingDeficits`), deficit-scoped `W_stor_max_future` envelope tracking (`UpdateStorageMinMaxFuture`), round-trip efficiency gross-up (`SetupPrechargePools`, `FillPrechargers`), strict duration-hierarchy intra-node storage donation (`SetupStorageDonors`), eligible-step zero-transfer stall write-off (`UpdateEligibleStalls`), and chronological forward reconciliation (`UpdateDynamics`).
- **[`simulation.py`](./src/firm_ce/tensor/simulation.py)**:
  - `Simulate(solution)`: Orchestrates the 6-pass sequence (`ForwardPassRenewables` $\rightarrow$ `ReversePassHydro` + `UpdateDynamics` $\rightarrow$ `ForwardPassBaseload` $\rightarrow$ `ReversePassBaseload` + `UpdateDynamics` $\rightarrow$ `ForwardPassPeak` $\rightarrow$ `ReversePassPeak` + `UpdateDynamics`) with early-exit feasibility checks (`feasible_early_exit`) and 90% remaining headroom infeasibility pruning before both reverse baseload and reverse peak sweeps.

### 3. [`solution.py`](./src/firm_ce/tensor/solution.py)
- **`SolutionTensor` (`@jitclass`)**: Combines `StaticTensor`, `AssetTensor`, `OperationTensor`, and `nodal_energy`.
- **`EvaluateTensor` & `CalculateCost`**: Runs `Simulate(solution)`, accumulates nodal energy components in a single pass, apportions new PHES via `apportion_new_phes`, applies the pooled asymmetric LCOE-scaled end-of-horizon SOC debit/credit (`compute_soc_cost_multiplier`), and computes `total_annual_cost` and `lcoe`.
- **`ExtractDetailsTensor` / `ExtractEnergySpaceTensor` / `EvaluateTensorFromDetails` / `prep_solution_for_postprocessing`**.

### 4. [`wrappers.py`](./src/firm_ce/tensor/wrappers.py)
- **`_eval_mga_population_core`**: Allocates a per-thread pool of `SolutionTensor` instances (`NUM_THREADS`) and evaluates populations in parallel via `ResetSolution` + `EvaluateTensor` with zero per-candidate heap allocation.
- **`mga_tensor_wrapper` / `mga_tensor_wrapper_with_details` / `mga_tensor_wrapper_scaled`**.

### 5. [`to_scalar.py`](./src/firm_ce/tensor/to_scalar.py)
- **`map_tensor_to_scalar(scenario, solutionTensor)`**: Converts an evaluated `SolutionTensor` into a fully populated scalar `Solution` instance so all downstream `Statistics`, `Accessor`, `Display`, and `Behaviour` tools work seamlessly across both backends.
