from numba import njit

from firm_ce.common.constants import FASTMATH, BOUNDSCHECK, TOLERANCE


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
def _apply_line_flow_step(
    line,
    sender,
    receiver,
    is_fwd,
    current_flow,
    edge_e,
    line_eff,
    line_cap,
    netflowt,
    Importt,
    cap_fwd,
    cap_rev,
    eff_fwd,
    eff_rev,
):
    """Commits `current_flow` across `line` from `sender` to `receiver` and updates line state."""
    Importt[sender] -= current_flow
    Importt[receiver] += current_flow * edge_e

    if is_fwd:
        netflowt[line] += current_flow * edge_e if netflowt[line] < -TOLERANCE else current_flow
    else:
        netflowt[line] -= current_flow * edge_e if netflowt[line] > TOLERANCE else current_flow

    _update_line_dir_state(line, netflowt[line], line_eff, line_cap, cap_fwd, cap_rev, eff_fwd, eff_rev)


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
    nodes = solution.static.nodes
    nhvi = solution.static.nhvi

    # 1. Early exit if either total supply (Surplust) or total demand (Fillt) is zero
    total_surplus = 0.0
    has_fill = False
    for i in range(nodes):
        total_surplus += Surplust[i]
        if Fillt[i] > TOLERANCE:
            has_fill = True

    if total_surplus <= TOLERANCE or not has_fill:
        return

    cap_fwd = solution.operations.cap_fwd
    cap_rev = solution.operations.cap_rev
    eff_fwd = solution.operations.eff_fwd
    eff_rev = solution.operations.eff_rev
    eff = solution.operations.eff
    visited = solution.operations.visited
    parent_node = solution.operations.parent_node
    parent_line = solution.operations.parent_line
    path_nodes = solution.operations.path_nodes
    path_lines = solution.operations.path_lines

    # 2. Initialise directional capacities, marginal efficiencies, and global max edge efficiency bound
    max_edge_eff = 0.0
    for line in range(nhvi):
        _update_line_dir_state(
            line,
            netflowt[line],
            solution.static.line_efficiencies[line],
            solution.assets.Clines[line],
            cap_fwd,
            cap_rev,
            eff_fwd,
            eff_rev,
        )
        if cap_fwd[line] >= TOLERANCE and eff_fwd[line] > max_edge_eff:
            max_edge_eff = eff_fwd[line]
        if cap_rev[line] >= TOLERANCE and eff_rev[line] > max_edge_eff:
            max_edge_eff = eff_rev[line]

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
        n_start = solution.static.neigh_offsets[n]
        n_end = solution.static.neigh_offsets[n + 1]
        tree_valid = False

        while Fillt[n] > TOLERANCE and total_surplus > TOLERANCE:
            # 4a. Exact 1-hop fast path: scan direct neighbours of n before running Dijkstra.
            #     If n has no available incoming line capacity at all, n is isolated.
            #     If a direct neighbour has surplus and its efficiency >= max_inc_eff * max_edge_eff,
            #     as a heuristic, we assume no 2+ hop path can beat it, so we transfer in O(deg(n))
            #     without running Dijkstra.
            if not tree_valid:
                max_inc_eff = 0.0
                best_1hop_node = -1
                best_1hop_line = -1
                best_1hop_eff = 0.0
                best_1hop_cap = 0.0
                best_1hop_is_fwd = False

                for idx in range(n_start, n_end):
                    nxt = solution.static.neigh_neighbors[idx]
                    line = solution.static.neigh_lines[idx]
                    is_fwd = nxt == solution.static.network[line, 0]
                    avail_cap = cap_fwd[line] if is_fwd else cap_rev[line]
                    if avail_cap < TOLERANCE:
                        continue

                    edge_e = eff_fwd[line] if is_fwd else eff_rev[line]
                    if edge_e > max_inc_eff:
                        max_inc_eff = edge_e

                    if Surplust[nxt] > TOLERANCE:
                        if edge_e > best_1hop_eff or (edge_e == best_1hop_eff and nxt < best_1hop_node):
                            best_1hop_eff = edge_e
                            best_1hop_node = nxt
                            best_1hop_line = line
                            best_1hop_cap = avail_cap
                            best_1hop_is_fwd = is_fwd

                if max_inc_eff == 0.0:
                    Fillt[n] = -Fillt[n]
                    has_unreachable = True
                    break

                if best_1hop_node != -1 and best_1hop_eff + 1e-12 >= max_inc_eff * max_edge_eff:
                    send = min(Surplust[best_1hop_node], best_1hop_cap)
                    received = send * best_1hop_eff
                    if received > Fillt[n]:
                        received = Fillt[n]
                        send = received / best_1hop_eff

                    Surplust[best_1hop_node] -= send
                    total_surplus -= send
                    Fillt[n] -= received

                    _apply_line_flow_step(
                        best_1hop_line,
                        best_1hop_node,
                        n,
                        best_1hop_is_fwd,
                        send,
                        best_1hop_eff,
                        solution.static.line_efficiencies[best_1hop_line],
                        solution.assets.Clines[best_1hop_line],
                        netflowt,
                        Importt,
                        cap_fwd,
                        cap_rev,
                        eff_fwd,
                        eff_rev,
                    )
                    if cap_fwd[best_1hop_line] >= TOLERANCE and eff_fwd[best_1hop_line] > max_edge_eff:
                        max_edge_eff = eff_fwd[best_1hop_line]
                    if cap_rev[best_1hop_line] >= TOLERANCE and eff_rev[best_1hop_line] > max_edge_eff:
                        max_edge_eff = eff_rev[best_1hop_line]
                    continue

                # 4b. Initialise backward Dijkstra tree rooted at target node n
                eff.fill(0.0)
                eff[n] = 1.0
                visited.fill(False)
                tree_valid = True

            # 5. Backward Dijkstra search (resumes existing tree if previous augmentation only exhausted source surplus)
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
                # Target node n cannot reach any remaining surplus; mark negative to skip in outer loop
                Fillt[n] = -Fillt[n]
                has_unreachable = True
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

                _apply_line_flow_step(
                    line,
                    sender,
                    receiver,
                    is_fwd,
                    current_flow,
                    edge_e,
                    solution.static.line_efficiencies[line],
                    solution.assets.Clines[line],
                    netflowt,
                    Importt,
                    cap_fwd,
                    cap_rev,
                    eff_fwd,
                    eff_rev,
                )

                new_cap = cap_fwd[line] if is_fwd else cap_rev[line]
                new_eff = eff_fwd[line] if is_fwd else eff_rev[line]
                if new_cap < TOLERANCE or new_eff != edge_e:
                    tree_valid = False

                if cap_fwd[line] >= TOLERANCE and eff_fwd[line] > max_edge_eff:
                    max_edge_eff = eff_fwd[line]
                if cap_rev[line] >= TOLERANCE and eff_rev[line] > max_edge_eff:
                    max_edge_eff = eff_rev[line]

                current_flow *= edge_e

            Fillt[n] -= received

    if has_unreachable:
        _restore_unmet_fills(Fillt, nodes)
