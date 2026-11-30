from firm_ce.common.constants import FASTMATH, BOUNDSCHECK, TOLERANCE
from firm_ce.common.jit_overload import njit


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def _update_line_dir_state(line, netflow_l, line_eff, line_cap, cap_fwd, cap_rev, eff_fwd, eff_rev):
    """
    Updates directional available capacities and effective marginal efficiencies for `line`.
    Opposing an existing flow cancels counter-flow with effective efficiency (1 / line_eff)
    up to the zero-flow point; co-directional flow uses remaining capacity at `line_eff`.
    """
    if netflow_l < -TOLERANCE:
        cap_fwd[line] = -netflow_l * line_eff
        eff_fwd[line] = 1.0 / line_eff
    else:
        cap_fwd[line] = line_cap - netflow_l
        eff_fwd[line] = line_eff

    if netflow_l > TOLERANCE:
        cap_rev[line] = netflow_l * line_eff
        eff_rev[line] = 1.0 / line_eff
    else:
        cap_rev[line] = line_cap + netflow_l
        eff_rev[line] = line_eff


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK, inline="always")
def _restore_unmet_fills(Fillt, nodes):
    for i in range(nodes):
        if Fillt[i] < 0.0:
            Fillt[i] = -Fillt[i]


@njit(fastmath=FASTMATH, boundscheck=BOUNDSCHECK)
def Interconnection(
    solution,
    Fillt,
    Surplust,
    netflowt,
    Importt,
) -> None:  # noqa: C901
    nodes = solution.static.N_nodes
    nhvi = solution.static.N_hvi

    # 1. Early exit if either total supply (Surplust) or total demand (Fillt) is zero
    total_surplus = 0.0
    has_fill = False
    for i in range(nodes):
        total_surplus += Surplust[i]
        if Fillt[i] > TOLERANCE:
            has_fill = True

    if total_surplus <= TOLERANCE or not has_fill:
        return

    cap_fwd = solution.operations.W_cap_fwd
    cap_rev = solution.operations.W_cap_rev
    eff_fwd = solution.operations.W_eff_fwd
    eff_rev = solution.operations.W_eff_rev
    eff = solution.operations.W_eff
    visited = solution.operations.W_visited
    parent_node = solution.operations.W_parent_node
    parent_line = solution.operations.W_parent_line
    path_nodes = solution.operations.W_path_nodes
    path_lines = solution.operations.W_path_lines

    # 2. Initialise directional capacities and marginal efficiencies for each line
    for line in range(nhvi):
        _update_line_dir_state(
            line,
            netflowt[line],
            solution.static.Eff_lines[line],
            solution.assets.C_lines[line],
            cap_fwd,
            cap_rev,
            eff_fwd,
            eff_rev,
        )

    has_unreachable = False

    # 3. Outer loop: greedily select the reachable target node n with the largest remaining Fillt[n]
    for _ in range(nodes):
        best_n = -1
        best_v = TOLERANCE
        for n in range(nodes):
            if Fillt[n] > best_v:
                best_v = Fillt[n]
                best_n = n
        if best_n == -1:
            break
        n = best_n
        tree_valid = False

        while Fillt[n] > TOLERANCE and total_surplus > TOLERANCE:
            # 4. Initialise backward Dijkstra tree rooted at target node n (unless resuming a valid tree)
            if not tree_valid:
                eff.fill(0.0)
                eff[n] = 1.0
                visited.fill(False)
                tree_valid = True

            # 5. Backward Dijkstra search from target n to highest-efficiency reachable surplus node
            best_surplus_node = -1
            for _ in range(nodes):
                curr = -1
                max_e = 0.0
                for i in range(nodes):
                    if not visited[i] and eff[i] > max_e:
                        max_e = eff[i]
                        curr = i

                if curr == -1:
                    break

                if Surplust[curr] > TOLERANCE:
                    best_surplus_node = curr
                    break

                visited[curr] = True

                start = solution.static.neigh_offsets[curr]
                end = solution.static.neigh_offsets[curr + 1]

                for idx in range(start, end):
                    nxt = solution.static.neigh_neighbors[idx]
                    if visited[nxt]:
                        continue

                    line = solution.static.neigh_lines[idx]
                    is_fwd = nxt == solution.static.network[line, 0]
                    avail_cap = cap_fwd[line] if is_fwd else cap_rev[line]
                    if avail_cap < TOLERANCE:
                        continue

                    edge_e = eff_fwd[line] if is_fwd else eff_rev[line]
                    new_e = max_e * edge_e
                    if new_e > eff[nxt]:
                        eff[nxt] = new_e
                        parent_node[nxt] = curr
                        parent_line[nxt] = line

            if best_surplus_node == -1:
                # Transitive unreachability pruning: every node visited during this failed backward search
                # had an available path into n and therefore cannot reach any surplus node either.
                has_other_fill = False
                for i in range(nodes):
                    if visited[i]:
                        if Fillt[i] > TOLERANCE:
                            Fillt[i] = -Fillt[i]
                            has_unreachable = True
                    elif Fillt[i] > TOLERANCE:
                        has_other_fill = True
                if not has_other_fill:
                    if has_unreachable:
                        _restore_unmet_fills(Fillt, nodes)
                    return
                break

            # 6. Single-pass path reconstruction and bottleneck evaluation from sender to target n
            curr = best_surplus_node
            path_len = 0
            max_initial_send = Surplust[best_surplus_node]
            cum_eff = 1.0

            while curr != n:
                path_nodes[path_len] = curr
                line = parent_line[curr]
                path_lines[path_len] = line
                path_len += 1

                is_fwd = curr == solution.static.network[line, 0]
                avail_cap = cap_fwd[line] if is_fwd else cap_rev[line]
                edge_e = eff_fwd[line] if is_fwd else eff_rev[line]

                bottleneck_send = avail_cap / cum_eff
                if bottleneck_send < max_initial_send:
                    max_initial_send = bottleneck_send
                cum_eff *= edge_e
                curr = parent_node[curr]

            received = max_initial_send * cum_eff
            if received > Fillt[n]:
                received = Fillt[n]
                max_initial_send = received / cum_eff

            current_flow = max_initial_send
            Surplust[best_surplus_node] -= current_flow
            total_surplus -= current_flow

            # 7. Push bottleneck flow along path and check whether the Dijkstra tree remains valid
            for i in range(path_len):
                sender = path_nodes[i]
                line = path_lines[i]
                receiver = parent_node[sender]

                is_fwd = sender == solution.static.network[line, 0]
                edge_e = eff_fwd[line] if is_fwd else eff_rev[line]

                Importt[sender] -= current_flow
                Importt[receiver] += current_flow * edge_e

                if is_fwd:
                    netflowt[line] += current_flow * edge_e if netflowt[line] < -TOLERANCE else current_flow
                else:
                    netflowt[line] -= current_flow * edge_e if netflowt[line] > TOLERANCE else current_flow

                _update_line_dir_state(
                    line,
                    netflowt[line],
                    solution.static.Eff_lines[line],
                    solution.assets.C_lines[line],
                    cap_fwd,
                    cap_rev,
                    eff_fwd,
                    eff_rev,
                )

                new_cap = cap_fwd[line] if is_fwd else cap_rev[line]
                new_eff = eff_fwd[line] if is_fwd else eff_rev[line]
                if new_cap < TOLERANCE or new_eff != edge_e:
                    tree_valid = False

                current_flow *= edge_e

            Fillt[n] -= received

    if has_unreachable:
        _restore_unmet_fills(Fillt, nodes)
