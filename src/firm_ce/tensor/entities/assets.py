# type: ignore
"""
Candidate asset capacity container (`AssetTensor`).

Naming Conventions in `AssetTensor`:
- `C_<stem>[_<P|E>]`    : Total installed nodal or line capacity (existing `static.Ex_*` + candidate new build)
                          in GW (`_P` or generators/lines) or GWh (`_E`).
- `Cnew_<stem>[_<P|E>]` : Candidate new-build capacity where disambiguation from legacy capacity is required
                          (`Cnew_phes_P`, `Cnew_phes_E`).
"""

import numpy as np

from firm_ce.common.constants import JIT_ENABLED, FASTMATH, BOUNDSCHECK
from firm_ce.common.jit_overload import jitclass, njit
from firm_ce.common.typing import nbfloat, npfloat
from firm_ce.tensor.entities.static import StaticTensorType

if JIT_ENABLED:
    asset_spec = [
        # Capacities in GW / GWh
        ("C_pfix", nbfloat[:]),
        ("C_psat", nbfloat[:]),
        ("C_offw", nbfloat[:]),
        ("C_onsw", nbfloat[:]),
        ("C_peak", nbfloat[:, :]),
        ("C_base_floor", nbfloat[:, :]),
        ("C_base_flex", nbfloat[:, :]),
        ("C_nuke", nbfloat[:]),
        ("C_nlte", nbfloat[:]),
        ("Cnew_phes_P", nbfloat[:]),
        ("Cnew_phes_E", nbfloat[:]),
        ("C_stor_P", nbfloat[:, :]),
        ("C_stor_E", nbfloat[:, :]),
        ("C_hyd_P", nbfloat[:, :]),
        ("C_hyd_E", nbfloat[:, :]),
        ("C_lines", nbfloat[:]),
    ]
else:
    asset_spec = []


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def reset_assets(
    assets,
    x: np.ndarray[npfloat],
    static: StaticTensorType,
) -> None:
    """
    Reinitialises a pre-allocated AssetTensor in-place for a new decision vector `x`.
    Zero heap allocations.
    """
    assets.C_pfix.fill(npfloat(0.0))
    assets.C_psat.fill(npfloat(0.0))
    assets.C_offw.fill(npfloat(0.0))
    assets.C_onsw.fill(npfloat(0.0))
    assets.C_peak.fill(npfloat(0.0))
    assets.C_base_floor.fill(npfloat(0.0))
    assets.C_base_flex.fill(npfloat(0.0))
    assets.C_nuke[:] = static.Ex_nuke
    assets.C_nlte.fill(npfloat(0.0))
    assets.C_hyd_P[:, :] = static.Ex_hyd_P
    assets.C_hyd_E[:, :] = static.Ex_hyd_E
    assets.Cnew_phes_P.fill(npfloat(0.0))
    assets.Cnew_phes_E.fill(npfloat(0.0))
    assets.C_stor_P[:, :] = static.Ex_stor_P
    assets.C_stor_E[:, :] = static.Ex_stor_E
    assets.C_lines[:] = static.Ex_lines

    rel = static.relative_param
    scaler = static.abs_rel_scaler

    for i in range(static.X_pfix_len):
        x_idx = static.X_pfix_offset + i
        node_idx = static.X_pfix_nodes[i]
        assets.C_pfix[node_idx] += x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))

    for i in range(static.X_psat_len):
        x_idx = static.X_psat_offset + i
        node_idx = static.X_psat_nodes[i]
        assets.C_psat[node_idx] += x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))

    for i in range(static.X_offw_len):
        x_idx = static.X_offw_offset + i
        node_idx = static.X_offw_nodes[i]
        assets.C_offw[node_idx] += x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))

    for i in range(static.X_onsw_len):
        x_idx = static.X_onsw_offset + i
        node_idx = static.X_onsw_nodes[i]
        assets.C_onsw[node_idx] += x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))

    for i in range(static.X_biog_len):
        x_idx = static.X_biog_offset + i
        node_idx = static.X_biog_nodes[i]
        assets.C_peak[node_idx, 1] += x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))

    for i in range(static.X_biom_len):
        x_idx = static.X_biom_offset + i
        node_idx = static.X_biom_nodes[i]
        assets.C_peak[node_idx, 0] += x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))

    for i in range(static.X_ocgt_len):
        x_idx = static.X_ocgt_offset + i
        node_idx = static.X_ocgt_nodes[i]
        assets.C_peak[node_idx, 2] += x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))

    for i in range(static.X_nuke_len):
        x_idx = static.X_nuke_offset + i
        node_idx = static.X_nuke_nodes[i]
        assets.C_nuke[node_idx] += x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))

    for i in range(static.X_nlte_len):
        x_idx = static.X_nlte_offset + i
        node_idx = static.X_nlte_nodes[i]
        _cap = x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))
        assets.C_nuke[node_idx] += _cap
        assets.C_nlte[node_idx] += _cap

    # Baseload tier m = 0 (nuclear): must-run floor & flexible load-following band
    for n in range(static.N_nodes):
        avail_cap = assets.C_nuke[n] * static.Avail_base[n, 0]
        floor_cap = assets.C_nuke[n] * min(static.Min_base[n, 0], static.Avail_base[n, 0])
        assets.C_base_floor[n, 0] = floor_cap
        assets.C_base_flex[n, 0] = avail_cap - floor_cap

    for i in range(static.X_phes_P_len):
        x_idx = static.X_phes_P_offset + i
        node_idx = static.X_phes_P_nodes[i]
        _cap = x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))
        assets.Cnew_phes_P[node_idx] = _cap
        assets.C_stor_P[node_idx, 1] += _cap

    for i in range(static.X_b4_P_len):
        x_idx = static.X_b4_P_offset + i
        node_idx = static.X_b4_P_nodes[i]
        _cap = x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))
        assets.C_stor_P[node_idx, 2] += _cap
        assets.C_stor_E[node_idx, 2] += 4.0 * _cap

    for i in range(static.X_b2_P_len):
        x_idx = static.X_b2_P_offset + i
        node_idx = static.X_b2_P_nodes[i]
        _cap = x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))
        assets.C_stor_P[node_idx, 3] += _cap
        assets.C_stor_E[node_idx, 3] += 2.0 * _cap

    for i in range(static.X_phes_E_len):
        x_idx = static.X_phes_E_offset + i
        node_idx = static.X_phes_E_nodes[i]
        _cap = x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))
        assets.Cnew_phes_E[node_idx] += _cap
        assets.C_stor_E[node_idx, 1] += _cap

    for i in range(static.N_hvi):
        x_idx = static.X_lines_offset + i
        assets.C_lines[i] += x[x_idx] * (scaler[x_idx] if rel else npfloat(1.0))


@jitclass(asset_spec)
class AssetTensor:
    def __init__(
        self,
        x: np.ndarray[npfloat],
        static: StaticTensorType,
    ):
        nodes = static.N_nodes

        self.C_pfix = np.empty(nodes, dtype=npfloat)
        self.C_psat = np.empty(nodes, dtype=npfloat)
        self.C_offw = np.empty(nodes, dtype=npfloat)
        self.C_onsw = np.empty(nodes, dtype=npfloat)
        self.C_peak = np.empty((nodes, static.N_peak), dtype=npfloat)
        self.C_base_floor = np.empty((nodes, static.N_baseload), dtype=npfloat)
        self.C_base_flex = np.empty((nodes, static.N_baseload), dtype=npfloat)
        self.C_nuke = np.empty(nodes, dtype=npfloat)
        self.C_nlte = np.empty(nodes, dtype=npfloat)
        self.C_hyd_P = np.empty((nodes, static.N_hyd), dtype=npfloat)
        self.C_hyd_E = np.empty((nodes, static.N_hyd), dtype=npfloat)
        self.Cnew_phes_P = np.empty(nodes, dtype=npfloat)
        self.Cnew_phes_E = np.empty(nodes, dtype=npfloat)
        self.C_stor_P = np.empty((nodes, static.N_stor), dtype=npfloat)
        self.C_stor_E = np.empty((nodes, static.N_stor), dtype=npfloat)
        self.C_lines = np.empty(static.N_hvi, dtype=npfloat)

        reset_assets(self, x, static)


if JIT_ENABLED:
    AssetTensorType = AssetTensor.class_type.instance_type
else:
    AssetTensorType = AssetTensor
