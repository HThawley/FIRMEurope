# type: ignore
"""
Mutable operational state matrices and pre-allocated pathfinding/reverse-pass working buffers (`OperationTensor`).

Naming Conventions in `OperationTensor`:
- `P_<stem>`     : Operational power time-series matrices in GW:
                   - `(N_intervals, N_nodes)`: `P_netload`, `P_unbalanced`, `P_deficit`, `P_curtail`, `P_import`,
                     `P_pfix`, `P_psat`, `P_offw`, `P_onsw`, `P_nuke`.
                   - `(N_intervals, N_hvi)`: `P_netflow` (positive = flow from `network[l, 0]` to `network[l, 1]`).
                   - `(N_intervals, N_nodes, {N_stor, N_hyd, N_peak})`: `P_charge`, `P_discharge`, `P_hyd`, `P_peak`.
- `Soc_<stem>`   : End-of-interval stored energy (state of charge) time-series matrices in GWh
                   (`Soc_stor (N_intervals, N_nodes, N_stor)`, `Soc_hyd (N_intervals, N_nodes, N_hyd)`).
- `Soc0_<stem>`  : Initial state-of-charge boundary conditions in GWh at `t = 0`
                   (`Soc0_stor (N_nodes, N_stor)`, `Soc0_hyd (N_nodes, N_hyd)`).
- `Spill_<stem>` : Overflow spillage energy time-series matrices in GWh (`Spill_phes`, `Spill_hyd`).
- `W_<stem>`     : Pre-allocated transient single-step working/scratch buffers for Dijkstra routing and reverse passes.
"""

import numpy as np

from firm_ce.common.constants import JIT_ENABLED, FASTMATH, BOUNDSCHECK
from firm_ce.common.jit_overload import jitclass, njit
from firm_ce.common.typing import boolean, nbfloat, npfloat, nbintp, npint, npintp, nbint
from firm_ce.tensor.entities.assets import AssetTensorType
from firm_ce.tensor.entities.static import StaticTensorType


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def init_mnetload(
    P_netload: nbfloat[:, :],
    static: StaticTensorType,
    assets: AssetTensorType,
) -> None:
    """
    Single TxN pass: computes P_netload without any temporaries.
    Inner loop is stride-1 along n for all arrays — auto-vectorises cleanly.
    """
    for t in range(static.N_intervals):
        for n in range(static.N_nodes):
            val = (
                static.P_netload_ror[t, n]
                - assets.C_pfix[n] * static.Cf_pfix[t, n]
                - assets.C_psat[n] * static.Cf_psat[t, n]
                - assets.C_offw[n] * static.Cf_offw[t, n]
                - assets.C_onsw[n] * static.Cf_onsw[t, n]
            )
            for m in range(static.N_baseload):
                val -= assets.C_base_floor[n, m]
            P_netload[t, n] = val


if JIT_ENABLED:
    operation_spec = [
        # -- Initial State of Charge Boundary Conditions (GWh) --
        # (N_nodes, N_hyd) / (N_nodes, N_stor)
        ("Soc0_hyd", nbfloat[:, :]),
        ("Soc0_stor", nbfloat[:, :]),
        # -- Nodal Power Flow Time Series (GW) --
        # (N_intervals, N_nodes)
        ("P_netload", nbfloat[:, :]),
        ("P_deficit", nbfloat[:, :]),
        ("P_curtail", nbfloat[:, :]),
        ("P_unbalanced", nbfloat[:, :]),
        ("P_import", nbfloat[:, :]),
        ("P_pfix", nbfloat[:, :]),
        ("P_psat", nbfloat[:, :]),
        ("P_offw", nbfloat[:, :]),
        ("P_onsw", nbfloat[:, :]),
        ("P_nuke", nbfloat[:, :]),
        # (N_intervals, N_hvi)
        ("P_netflow", nbfloat[:, :]),
        # (N_intervals, N_nodes, N_stor)
        ("P_discharge", nbfloat[:, :, :]),
        ("P_charge", nbfloat[:, :, :]),
        # (N_intervals, N_nodes, N_hyd)
        ("P_hyd", nbfloat[:, :, :]),
        # (N_intervals, N_nodes, N_baseload)
        ("P_base_flex", nbfloat[:, :, :]),
        # (N_intervals, N_nodes, N_peak)
        ("P_peak", nbfloat[:, :, :]),
        # -- Stored Energy & Spillage Time Series (GWh) --
        # (N_intervals, N_nodes, N_stor)
        ("Soc_stor", nbfloat[:, :, :]),
        # (N_intervals, N_nodes, N_hyd)
        ("Soc_hyd", nbfloat[:, :, :]),
        ("Spill_hyd", nbfloat[:, :, :]),
        # (N_intervals, N_nodes)
        ("Spill_phes", nbfloat[:, :]),
        # -- Working / Scratch Buffers (`W_*`) --
        # scalar flags
        ("W_has_deficit", boolean),
        ("W_has_curtail", boolean),
        # (N_nodes,) / (N_hvi,)
        ("W_cap_fwd", nbfloat[:]),
        ("W_cap_rev", nbfloat[:]),
        ("W_eff_fwd", nbfloat[:]),
        ("W_eff_rev", nbfloat[:]),
        ("W_eff", nbfloat[:]),
        ("W_visited", boolean[:]),
        ("W_parent_node", nbintp[:]),
        ("W_parent_line", nbintp[:]),
        ("W_path_nodes", nbintp[:]),
        ("W_path_lines", nbintp[:]),
        ("W_rolling_deficits", nbfloat[:]),
        ("W_surplus", nbfloat[:]),
        ("W_surplus_orig", nbfloat[:]),
        ("W_fill", nbfloat[:]),
        ("W_fill_orig", nbfloat[:]),
        ("W_stall_fill_init", nbfloat[:]),
        ("W_stall_counter", nbint[:]),
        ("W_reachable", boolean[:]),
        # (N_nodes, N_stor) / (N_nodes, N_hyd)
        ("W_precharge_flag", boolean[:, :]),
        ("W_trickling_flag", boolean[:, :]),
        ("W_hyd_min_future", nbfloat[:, :]),
        ("W_stor_min_future", nbfloat[:, :]),
        ("W_stor_max_future", nbfloat[:, :]),
        ("W_charge_max", nbfloat[:, :]),
        ("W_discharge_max", nbfloat[:, :]),
        ("W_hyd_headroom", nbfloat[:, :]),
        # (N_years, N_peak - 1)
        ("W_rem_peak_budget", nbfloat[:, :]),
    ]

else:
    operation_spec = []


@jitclass(operation_spec)
class OperationTensor:
    def __init__(
        self,
        static: StaticTensorType,
        assets: AssetTensorType,
    ):
        nodes = static.N_nodes
        intervals = static.N_intervals
        nhvi = static.N_hvi
        nhyd = static.N_hyd
        nstor = static.N_stor

        self.P_netload = np.empty((intervals, nodes), dtype=npfloat)
        init_mnetload(self.P_netload, static, assets)
        self.P_base_flex = np.zeros((intervals, nodes, static.N_baseload), dtype=npfloat)
        self.P_peak = np.zeros((intervals, nodes, static.N_peak), dtype=npfloat)

        self.P_unbalanced = np.empty((intervals, nodes), dtype=npfloat)
        self.P_deficit = np.empty((intervals, nodes), dtype=npfloat)
        self.P_curtail = np.empty((intervals, nodes), dtype=npfloat)

        self.P_import = np.zeros((intervals, nodes), dtype=npfloat)
        self.P_netflow = np.zeros((intervals, nhvi), dtype=npfloat)

        self.P_discharge = np.zeros((intervals, nodes, nstor), dtype=npfloat)
        self.P_charge = np.zeros((intervals, nodes, nstor), dtype=npfloat)
        self.Soc_stor = np.empty((intervals, nodes, nstor), dtype=npfloat)
        self.Soc0_stor = static.Init_soc_stor * assets.C_stor_E
        self.Spill_phes = np.empty((intervals, nodes), dtype=npfloat)

        self.P_hyd = np.empty((intervals, nodes, nhyd), dtype=npfloat)
        self.Soc_hyd = np.empty((intervals, nodes, nhyd), dtype=npfloat)
        self.Soc0_hyd = static.Init_soc_hyd * assets.C_hyd_E
        self.Spill_hyd = np.empty((intervals, nodes, nhyd), dtype=npfloat)

        self.W_has_deficit = False
        self.W_has_curtail = False

        self.W_cap_fwd = np.empty(nhvi, dtype=npfloat)
        self.W_cap_rev = np.empty(nhvi, dtype=npfloat)
        self.W_eff_fwd = np.empty(nhvi, dtype=npfloat)
        self.W_eff_rev = np.empty(nhvi, dtype=npfloat)
        self.W_eff = np.empty(nodes, dtype=npfloat)
        self.W_visited = np.empty(nodes, dtype=np.bool_)
        self.W_parent_node = np.empty(nodes, dtype=npintp)
        self.W_parent_line = np.empty(nodes, dtype=npintp)
        self.W_path_nodes = np.empty(nodes, dtype=npintp)
        self.W_path_lines = np.empty(nodes, dtype=npintp)
        self.W_rolling_deficits = np.empty(nodes, dtype=npfloat)
        self.W_surplus = np.empty(nodes, dtype=npfloat)
        self.W_surplus_orig = np.empty(nodes, dtype=npfloat)
        self.W_fill = np.empty(nodes, dtype=npfloat)
        self.W_fill_orig = np.empty(nodes, dtype=npfloat)
        self.W_stall_fill_init = np.empty(nodes, dtype=npfloat)
        self.W_stall_counter = np.empty(nodes, dtype=npint)
        self.W_reachable = np.ones(nodes, dtype=np.bool_)

        self.W_hyd_headroom = np.empty((nodes, nhyd), dtype=npfloat)
        self.W_hyd_min_future = np.zeros((nodes, nhyd), dtype=npfloat)

        self.W_precharge_flag = np.zeros((nodes, nstor), dtype=np.bool_)
        self.W_trickling_flag = np.zeros((nodes, nstor), dtype=np.bool_)
        self.W_stor_min_future = np.zeros((nodes, nstor), dtype=npfloat)
        self.W_stor_max_future = np.zeros((nodes, nstor), dtype=npfloat)
        self.W_charge_max = np.zeros((nodes, nstor), dtype=npfloat)
        self.W_discharge_max = np.zeros((nodes, nstor), dtype=npfloat)

        self.W_rem_peak_budget = np.zeros((static.N_years, static.N_peak - 1), dtype=npfloat)


if JIT_ENABLED:
    OperationTensorType = OperationTensor.class_type.instance_type
else:
    OperationTensorType = OperationTensor


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def reset_operations(
    ops: OperationTensorType,
    static: StaticTensorType,
    assets: AssetTensorType,
) -> None:
    """
    Reinitialises a pre-allocated OperationTensor for a new solution vector.
    No heap allocation -- all writes go into existing arrays.
    """
    init_mnetload(ops.P_netload, static, assets)
    ops.Soc0_stor[:, :] = static.Init_soc_stor * assets.C_stor_E
    ops.Soc0_hyd[:, :] = static.Init_soc_hyd * assets.C_hyd_E

    ops.P_import.fill(npfloat(0.0))
    ops.P_netflow.fill(npfloat(0.0))
    ops.P_discharge.fill(npfloat(0.0))
    ops.P_charge.fill(npfloat(0.0))
    ops.P_base_flex.fill(npfloat(0.0))
    ops.P_peak.fill(npfloat(0.0))

    ops.W_charge_max.fill(npfloat(0.0))
    ops.W_discharge_max.fill(npfloat(0.0))
    ops.W_precharge_flag.fill(False)
    ops.W_trickling_flag.fill(False)
    ops.W_hyd_min_future.fill(npfloat(0.0))
    ops.W_stor_min_future.fill(npfloat(0.0))
    ops.W_stor_max_future.fill(npfloat(0.0))
    ops.W_reachable.fill(True)

    ops.W_has_deficit = False
    ops.W_has_curtail = False
