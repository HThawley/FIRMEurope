import numpy as np
import pytest

from firm_ce.common.typing import npfloat, npintp
from firm_ce.tensor.entities.network import GenerateTensorNetwork
from firm_ce.tensor.interconnection import Interconnection


def test_generate_tensor_network_csr():
    """Verifies CSR adjacency list construction and filtering of invalid node endpoints."""
    # Valid nodes: 0, 1, 2. Line 0: 0->1, Line 1: 1->2, Line 2: 2->99 (invalid endpoint 99)
    raw_network = np.array([[0, 1], [1, 2], [2, 99]], dtype=npintp)
    nodel_int = np.array([0, 1, 2], dtype=npintp)

    valid_net, mask, neighbors, lines, offsets = GenerateTensorNetwork(raw_network, nodel_int)

    assert list(mask) == [True, True, False]
    assert valid_net.shape == (2, 2)
    np.testing.assert_array_equal(valid_net[0], [0, 1])
    np.testing.assert_array_equal(valid_net[1], [1, 2])

    np.testing.assert_array_equal(offsets, [0, 1, 3, 4])
    np.testing.assert_array_equal(neighbors[offsets[0] : offsets[1]], [1])
    np.testing.assert_array_equal(lines[offsets[0] : offsets[1]], [0])
    np.testing.assert_array_equal(neighbors[offsets[1] : offsets[2]], [0, 2])
    np.testing.assert_array_equal(lines[offsets[1] : offsets[2]], [0, 1])
    np.testing.assert_array_equal(neighbors[offsets[2] : offsets[3]], [1])
    np.testing.assert_array_equal(lines[offsets[2] : offsets[3]], [1])


def test_interconnection_no_op_when_zero_surplus_or_zero_fill(make_solution):
    """Verifies early exit when either total surplus or total fill requirement is zero."""
    sol = make_solution(intervals=1, nodes=2, lines=[(0, 1, 0.9, 5.0)])
    netflow = sol.operations.P_netflow[0]
    imp = sol.operations.P_import[0]

    # Case 1: Zero surplus
    fill = np.array([0.0, 5.0], dtype=npfloat)
    surplus = np.array([0.0, 0.0], dtype=npfloat)
    Interconnection(sol, fill, surplus, netflow, imp)
    assert fill[1] == pytest.approx(5.0, abs=1e-6)
    assert netflow[0] == pytest.approx(0.0, abs=1e-6)

    # Case 2: Zero fill
    fill = np.array([0.0, 0.0], dtype=npfloat)
    surplus = np.array([5.0, 0.0], dtype=npfloat)
    Interconnection(sol, fill, surplus, netflow, imp)
    assert surplus[0] == pytest.approx(5.0, abs=1e-6)
    assert netflow[0] == pytest.approx(0.0, abs=1e-6)


def test_interconnection_single_line_loss_and_bottleneck(make_solution):
    """Verifies flow over a single line respects efficiency loss and line capacity bottleneck."""
    # Line 0: Node 0 -> Node 1, eff = 0.8, capacity = 5.0 GW
    sol = make_solution(intervals=1, nodes=2, lines=[(0, 1, 0.8, 5.0)])

    fill = np.array([0.0, 10.0], dtype=npfloat)
    surplus = np.array([8.0, 0.0], dtype=npfloat)
    netflow = sol.operations.P_netflow[0]
    imp = sol.operations.P_import[0]

    Interconnection(sol, fill, surplus, netflow, imp)

    # Line capacity limits send from Node 0 to 5.0 GW; Node 1 receives 5.0 * 0.8 = 4.0 GW
    assert surplus[0] == pytest.approx(3.0, abs=1e-5)
    assert fill[1] == pytest.approx(6.0, abs=1e-5)
    assert netflow[0] == pytest.approx(5.0, abs=1e-5)
    assert imp[0] == pytest.approx(-5.0, abs=1e-5)
    assert imp[1] == pytest.approx(4.0, abs=1e-5)


def test_interconnection_reverse_direction_line_traversal(make_solution):
    """Verifies reverse traversal (node_end -> node_start) records negative netflow and respects W_cap_rev."""
    # Line 0 defined as 0 -> 1 (eff = 0.8, cap = 4.0), but surplus is at Node 1 and deficit at Node 0
    sol = make_solution(intervals=1, nodes=2, lines=[(0, 1, 0.8, 4.0)])

    fill = np.array([5.0, 0.0], dtype=npfloat)
    surplus = np.array([0.0, 10.0], dtype=npfloat)
    netflow = sol.operations.P_netflow[0]
    imp = sol.operations.P_import[0]

    Interconnection(sol, fill, surplus, netflow, imp)

    assert surplus[1] == pytest.approx(6.0, abs=1e-5)
    assert fill[0] == pytest.approx(1.8, abs=1e-5)  # 5.0 - 4.0 * 0.8 = 1.8
    assert netflow[0] == pytest.approx(-4.0, abs=1e-5)
    assert imp[1] == pytest.approx(-4.0, abs=1e-5)
    assert imp[0] == pytest.approx(3.2, abs=1e-5)


def test_interconnection_multi_hop_max_efficiency_path(make_solution):
    """
    On a 3-node triangle:
      - Direct line L0 (0 -> 2) has eff = 0.70, cap = 10.0
      - 2-hop path L1 (0 -> 1, eff = 0.90, cap = 4.0) + L2 (1 -> 2, eff = 0.90, cap = 10.0)
        has cumulative eff = 0.81 > 0.70.
    Verifies Dijkstra uses the 2-hop path first until L1 saturates (4.0 sent -> 3.24 received),
    then routes remaining deficit over the direct line L0.
    """
    sol = make_solution(
        intervals=1,
        nodes=3,
        lines=[
            (0, 2, 0.70, 10.0),  # L0
            (0, 1, 0.90, 4.0),   # L1
            (1, 2, 0.90, 10.0),  # L2
        ],
    )

    # Node 2 needs 6.04 GW: 3.24 GW from 2-hop path (4.0 sent) + 2.80 GW from direct L0 (4.0 sent)
    fill = np.array([0.0, 0.0, 6.04], dtype=npfloat)
    surplus = np.array([20.0, 0.0, 0.0], dtype=npfloat)
    netflow = sol.operations.P_netflow[0]
    imp = sol.operations.P_import[0]

    Interconnection(sol, fill, surplus, netflow, imp)

    assert fill[2] == pytest.approx(0.0, abs=1e-5)
    assert surplus[0] == pytest.approx(12.0, abs=1e-5)  # 4.0 + 4.0 sent
    assert netflow[1] == pytest.approx(4.0, abs=1e-5)   # L1 saturated at 4.0
    assert netflow[2] == pytest.approx(3.6, abs=1e-5)   # L2 receives 4.0 * 0.9 = 3.6 from N1
    assert netflow[0] == pytest.approx(4.0, abs=1e-5)   # L0 sends 4.0
    assert imp[0] == pytest.approx(-8.0, abs=1e-5)
    assert imp[1] == pytest.approx(0.0, abs=1e-5)       # transit node N1 nets to 0
    assert imp[2] == pytest.approx(6.04, abs=1e-5)


def test_interconnection_parallel_lines_between_same_nodes(make_solution):
    """
    Verifies that when two parallel lines connect the same node pair (e.g. AC line with eff=0.90
    and DC line with eff=0.80), Dijkstra saturates the higher-efficiency line first and routes
    overflow onto the second parallel line.
    """
    sol = make_solution(
        intervals=1,
        nodes=2,
        lines=[
            (0, 1, 0.80, 5.0),  # L0: lower efficiency parallel line
            (0, 1, 0.90, 3.0),  # L1: higher efficiency parallel line
        ],
    )

    # Node 1 needs 4.3 GW: L1 sends full 3.0 GW (delivers 2.7 GW), L0 sends 2.0 GW (delivers 1.6 GW)
    fill = np.array([0.0, 4.3], dtype=npfloat)
    surplus = np.array([10.0, 0.0], dtype=npfloat)
    netflow = sol.operations.P_netflow[0]
    imp = sol.operations.P_import[0]

    Interconnection(sol, fill, surplus, netflow, imp)

    assert fill[1] == pytest.approx(0.0, abs=1e-5)
    assert surplus[0] == pytest.approx(5.0, abs=1e-5)
    assert netflow[1] == pytest.approx(3.0, abs=1e-5)
    assert netflow[0] == pytest.approx(2.0, abs=1e-5)
    assert imp[0] == pytest.approx(-5.0, abs=1e-5)
    assert imp[1] == pytest.approx(4.3, abs=1e-5)


def test_interconnection_counterflow_loss_recovery_and_overshoot(make_solution):
    """
    Tests counter-flow cancellation both up to the zero-flow point and overshooting past zero into co-flow:
    Line 0 (0 -> 1, eff = 0.8, cap = 10.0) initially has netflow = -5.0 (Node 1 exported 5.0, Node 0 imported 4.0).
    Now Node 0 has 9.0 surplus and Node 1 has 9.0 fill demand:
    1. First 4.0 sent from Node 0 cancels the -5.0 counter-flow at effective eff = 1 / 0.8 = 1.25 -> delivers 5.0 to Node 1 (netflow = 0.0).
    2. Remaining 5.0 sent from Node 0 flows forward at eff = 0.8 -> delivers 4.0 to Node 1 (netflow = +5.0).
    Total delivered to Node 1 = 5.0 + 4.0 = 9.0; net result is identical to a single forward flow of +5.0.
    """
    sol = make_solution(intervals=1, nodes=2, lines=[(0, 1, 0.8, 10.0)])

    netflow = sol.operations.P_netflow[0]
    imp = sol.operations.P_import[0]
    netflow[0] = -5.0
    imp[0] = 4.0
    imp[1] = -5.0

    fill = np.array([0.0, 9.0], dtype=npfloat)
    surplus = np.array([9.0, 0.0], dtype=npfloat)

    Interconnection(sol, fill, surplus, netflow, imp)

    assert surplus[0] == pytest.approx(0.0, abs=1e-5)
    assert fill[1] == pytest.approx(0.0, abs=1e-5)
    assert netflow[0] == pytest.approx(5.0, abs=1e-5)
    assert imp[0] == pytest.approx(-5.0, abs=1e-5)
    assert imp[1] == pytest.approx(4.0, abs=1e-5)


def test_interconnection_largest_deficit_first_priority(make_solution):
    """Verifies that the node with the largest fill requirement is served first."""
    sol = make_solution(
        intervals=1,
        nodes=3,
        lines=[
            (0, 1, 0.9, 10.0),
            (0, 2, 0.9, 10.0),
        ],
    )

    # Node 2 has larger deficit (8.0) than Node 1 (3.0); Node 0 only has 5.0 surplus
    fill = np.array([0.0, 3.0, 8.0], dtype=npfloat)
    surplus = np.array([5.0, 0.0, 0.0], dtype=npfloat)
    netflow = sol.operations.P_netflow[0]
    imp = sol.operations.P_import[0]

    Interconnection(sol, fill, surplus, netflow, imp)

    # All 5.0 surplus from Node 0 should go to Node 2 (delivering 4.5), leaving Node 1 untouched
    assert surplus[0] == pytest.approx(0.0, abs=1e-5)
    assert fill[2] == pytest.approx(3.5, abs=1e-5)
    assert fill[1] == pytest.approx(3.0, abs=1e-5)


def test_interconnection_disconnected_component_does_not_abort_reachable_deficits(make_solution):
    """
    If the node with the largest deficit (Node 2, fill = 10.0) is in a disconnected component
    (or separated by a 0-capacity line) and cannot reach any surplus, Interconnection must
    preserve Fillt[2] = 10.0 and still route surplus from Node 0 to reachable Node 1 (fill = 3.6).
    """
    sol = make_solution(
        intervals=1,
        nodes=3,
        lines=[
            (0, 1, 0.9, 10.0),
            (1, 2, 0.9, 0.0),  # 0 capacity -> Node 2 is isolated
        ],
    )

    fill = np.array([0.0, 3.6, 10.0], dtype=npfloat)
    surplus = np.array([5.0, 0.0, 0.0], dtype=npfloat)
    netflow = sol.operations.P_netflow[0]
    imp = sol.operations.P_import[0]

    Interconnection(sol, fill, surplus, netflow, imp)

    # Node 2 remains at 10.0 unmet fill, while Node 1's 3.6 fill is completely satisfied by 4.0 sent from Node 0
    assert fill[2] == pytest.approx(10.0, abs=1e-5)
    assert fill[1] == pytest.approx(0.0, abs=1e-5)
    assert surplus[0] == pytest.approx(1.0, abs=1e-5)
    assert netflow[0] == pytest.approx(4.0, abs=1e-5)


def test_interconnection_meshed_network_power_balance_conservation(make_solution):
    """
    Verifies exact physical conservation laws across a 4-node meshed network with multiple sources and sinks:
    1. Every node's import change equals (fill_satisfied - surplus_exported).
    2. System-wide net imports equal negative sum of line losses: sum(Importt) == -sum(|f_l| * (1 - eff_l)).
    3. Every line's netflow magnitude respects |f_l| <= C_lines[l].
    """
    lines = [
        (0, 1, 0.92, 3.0),
        (1, 2, 0.95, 4.0),
        (0, 2, 0.85, 5.0),
        (2, 3, 0.90, 6.0),
        (1, 3, 0.88, 2.5),
    ]
    sol = make_solution(intervals=1, nodes=4, lines=lines)

    fill_orig = np.array([0.0, 0.0, 3.5, 5.0], dtype=npfloat)
    surplus_orig = np.array([6.0, 4.0, 0.0, 0.0], dtype=npfloat)
    fill = fill_orig.copy()
    surplus = surplus_orig.copy()
    netflow = sol.operations.P_netflow[0]
    imp = sol.operations.P_import[0]

    Interconnection(sol, fill, surplus, netflow, imp)

    # 1. Nodal conservation: Importt[n] == (fill_orig[n] - fill[n]) - (surplus_orig[n] - surplus[n])
    expected_imp = (fill_orig - fill) - (surplus_orig - surplus)
    np.testing.assert_allclose(imp, expected_imp, atol=1e-5)

    # 2. Global loss conservation: sum(Importt) == -sum(|netflow[l]| * (1 - eff[l]))
    total_line_losses = sum(abs(netflow[i]) * (1.0 - lines[i][2]) for i in range(len(lines)))
    assert imp.sum() == pytest.approx(-total_line_losses, abs=1e-5)

    # 3. Line capacity bounds
    for i in range(len(lines)):
        assert abs(netflow[i]) <= lines[i][3] + 1e-6


def test_interconnection_multi_source_tree_continuation_and_1hop_shortcut(make_solution):
    """
    Verifies that when a target node (Node 3) drains multiple multi-hop surplus sources (Node 0 and Node 1)
    through an unsaturated trunk corridor (Node 2 -> Node 3), paused-Dijkstra tree continuation drains
    them in strict descending cumulative-efficiency order and produces exact flows.
    """
    # Tree topology: N0 -> N2 (eff=0.95, cap=10), N1 -> N2 (eff=0.90, cap=10), N2 -> N3 (eff=0.90, cap=10)
    # Cumulative efficiencies to N3: from N0 = 0.855, from N1 = 0.810
    sol = make_solution(
        intervals=1,
        nodes=4,
        lines=[
            (0, 2, 0.95, 10.0),  # L0
            (1, 2, 0.90, 10.0),  # L1
            (2, 3, 0.90, 10.0),  # L2
        ],
    )

    # N0 has 2.0 surplus (delivers 2.0 * 0.855 = 1.71 to N3 without saturating L0 or L2)
    # N1 has 3.0 surplus (N3 needs remaining 1.62 -> N1 sends 1.62 / 0.81 = 2.0)
    fill = np.array([0.0, 0.0, 0.0, 3.33], dtype=npfloat)
    surplus = np.array([2.0, 3.0, 0.0, 0.0], dtype=npfloat)
    netflow = sol.operations.P_netflow[0]
    imp = sol.operations.P_import[0]

    Interconnection(sol, fill, surplus, netflow, imp)

    assert fill[3] == pytest.approx(0.0, abs=1e-5)
    assert surplus[0] == pytest.approx(0.0, abs=1e-5)
    assert surplus[1] == pytest.approx(1.0, abs=1e-5)
    assert netflow[0] == pytest.approx(2.0, abs=1e-5)
    assert netflow[1] == pytest.approx(2.0, abs=1e-5)
    assert netflow[2] == pytest.approx(2.0 * 0.95 + 2.0 * 0.90, abs=1e-5)  # 3.70 GW on trunk L2
    assert imp[3] == pytest.approx(3.33, abs=1e-5)
