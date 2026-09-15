import json
from gurobipy import Model, GRB, quicksum
import numpy as np # Needed for the JSON encoder

# Main function to solve the model
def solve_model(data_file):
    # Load data from JSON file
    with open(data_file, 'r') as f:
        data = json.load(f)

    # Extract data
    num_m = data["num_m"]  # number of pickup locations
    num_d = data["num_d"]  # number of cross-dock centers
    num_n = data["num_n"]  # number of delivery locations
    num_v = data["num_v"]  # available vehicles for pickup and delivery
    num_w = data["num_w"]  # number of transfer vehicles
    num_nodes = num_d + num_m + num_n # Total number of nodes

    # Parameters
    q2 = data["q2"]  # capacity of transfer vehicles
    c2 = data["c2"]  # cost per unit distance for transfer vehicles
    c1_v = data["c1_v"]  # unit distance cost for pickup and delivery vehicles
    p_i = data["p_i"]  # supply capacity of suppliers (index maps to M nodes 0..num_m-1)
    w_i = data["w_i"]  # maximum capacity of cross-dock centers (index maps to D nodes 0..num_d-1)
    q1_v = data["q1_v"]  # maximum capacity of transport vehicles
    L = data["L"]  # large constant

    # Time-related parameters
    Tmax = data["Tmax"]  # maximum time horizon
    speed_v = data["speed_v"]  # speed of vehicles
    speed_w = data["speed_w"]  # speed of transfer vehicles
    # Ensure service_time has entries for all nodes D+M+N
    service_time = data["service_time"]
    if len(service_time) != num_nodes:
        raise ValueError(f"Length of service_time ({len(service_time)}) does not match total nodes ({num_nodes})")
    processing_time = data[
        "processing_time"]  # processing time at cross-dock centers (index maps to D nodes 0..num_d-1)

    # Demand matrix d_ij (num_n x num_m matrix)
    d_ij_matrix = data["d_ij"]
    if len(d_ij_matrix) != num_n or any(len(row) != num_m for row in d_ij_matrix):
        raise ValueError("d_ij matrix dimensions do not match num_n and num_m")

    # Distance matrix (Combined)
    e_ij = data["e_ij"]  # Combined distances for all nodes D+M+N
    if len(e_ij) != num_nodes or any(len(row) != num_nodes for row in e_ij):
        raise ValueError("e_ij matrix dimensions do not match total nodes")

    # 2D loading parameters
    l_a = data["l_a"]  # length of items
    w_a = data["w_a"]  # width of items
    l_v = data["l_v"]  # length of vehicles
    w_v = data["w_v"]  # width of vehicles
    l_w = data["l_w"]  # length of transfer vehicles
    w_w = data["w_w"]  # width of transfer vehicles
    I = data["I"]  # item assignments to nodes (keys are global node indices as strings)

    # Define sets (using global indices 0 to num_nodes-1)
    D = list(range(num_d))  # cross-dock centers [0, ..., num_d-1]
    M = list(range(num_d, num_d + num_m))  # pickup points [num_d, ..., num_d+num_m-1]
    N = list(range(num_d + num_m, num_nodes))  # delivery points [num_d+num_m, ..., num_nodes-1]
    V = list(range(num_v))  # vehicles
    W = list(range(num_w))  # transfer vehicles
    DM = D + M  # Indices for pickup phase nodes
    DN = D + N  # Indices for delivery phase nodes
    AllNodes = D + M + N  # All node indices

    # Map supplier index (0..num_m-1) to global node index
    supplier_node_map = {m_idx: m_idx + num_d for m_idx in range(num_m)}
    # Map customer index (0..num_n-1) to global node index
    customer_node_map = {n_idx: n_idx + num_d + num_m for n_idx in range(num_n)}

    # Extract demand using global indices from the matrix
    # demand[n_global_idx][m_global_idx] = quantity
    demand = {}
    for n_idx in range(num_n):
        n_global = customer_node_map[n_idx]
        demand[n_global] = {}
        for m_idx in range(num_m):
            m_global = supplier_node_map[m_idx]
            demand[n_global][m_global] = d_ij_matrix[n_idx][m_idx]

    # Ensure I uses string keys and contains lists for relevant nodes
    # Also, collect all unique item indices (A)
    I_processed = {}
    all_items = set()
    for node_idx_str, items_list in I.items():
        try:
            node_idx = int(node_idx_str)
            if node_idx in AllNodes:
                I_processed[node_idx] = items_list
                all_items.update(items_list)  # Add all items for this node to the set
            else:
                print(f"Warning: Node index {node_idx_str} in I is out of range.")
        except ValueError:
            print(f"Warning: Invalid node index key '{node_idx_str}' in I.")

    A = sorted(list(all_items))  # All unique item indices found in I
    num_a = len(A)  # Total number of unique items
    print(f"Found {num_a} unique items: {A}")
    # Check if l_a and w_a have entries for all items in A
    max_item_idx = max(A) if A else -1
    if len(l_a) <= max_item_idx or len(w_a) <= max_item_idx:
        raise ValueError(
            f"l_a (len {len(l_a)}) and w_a (len {len(w_a)}) must have entries for all item indices up to {max_item_idx} found in I.")

    # num_b might need redefinition depending on its purpose. Assuming it's half the items?
    num_b = num_a // 2
    B = A[:num_b]  # Example: first half of items for constraint 32-36? Revisit if B has specific meaning

    # Create the model
    md = Model("2LMVRPCD_with_time_constraints")

    # --- Define decision variables ---
    # Routing variables
    x1_ijv = md.addVars(DM, DM, V, vtype=GRB.BINARY)
    x2_ijv = md.addVars(DN, DN, V, vtype=GRB.BINARY)
    v2_ijw = md.addVars(D, D, W, vtype=GRB.BINARY, name="v2")  # Transfer vehicle w goes from dock i to dock j

    # Assignment variables
    z1_ij = md.addVars(D, M, vtype=GRB.BINARY, name="z1")  # Assign pickup node j to dock i
    z2_ij = md.addVars(D, N, vtype=GRB.BINARY, name="z2")  # Assign delivery node j to dock i

    # Quantity/Flow variables
    y_ijl = md.addVars(D, D, M, vtype=GRB.INTEGER,
                       name="y")  # Quantity of supply from M node l transferred from dock i to dock j
    for (i, j, l) in y_ijl.keys():
        supplier_idx = l - num_d  # Convert global M index 'l' to supplier index 0..num_m-1
        if 0 <= supplier_idx < num_m:
            y_ijl[i, j, l].UB = p_i[supplier_idx]
            y_ijl[i, j, l].lb = 0.0  # Ensure non-negative
        else:
            y_ijl[i, j, l].UB = 0  # Should not happen if loops are correct
            y_ijl[i, j, l].lb = 0.0

    v_ij = md.addVars(D, D, vtype=GRB.INTEGER, name="v")  # Number of transfer vehicles from dock i to dock j
    for (i, j) in v_ij.keys():
        v_ij[i, j].UB = num_w  # Max possible is total transfer vehicles
        v_ij[i, j].lb = 0  # Ensure non-negative

    # Linking variables
    x_ijlw = md.addVars(D, D, M, W, vtype=GRB.BINARY,
                        name="x_ijlw")  # Item from M node l transferred dock i->j by vehicle w

    # 2D Loading variables
    u_a = md.addVars(A, vtype=GRB.BINARY, name="u_a")  # Item a is rotated
    x_a = md.addVars(A, vtype=GRB.CONTINUOUS, name="x_a")  # x-coord of item a (non-negative)
    y_a = md.addVars(A, vtype=GRB.CONTINUOUS, name="y_a")  # y-coord of item a (non-negative)
    for a in A:
        x_a[a].lb = 0.0
        y_a[a].lb = 0.0

    # Subtour Elimination variables (MTZ)
    mi = md.addVars(AllNodes, lb=0.0, vtype=GRB.CONTINUOUS, name="mi")  # Use AllNodes for index consistency
    MTZ_M = float(len(AllNodes) + 1)  # Define M for MTZ constraints
    for i in AllNodes:
        mi[i].UB = MTZ_M  # Set a reasonable upper bound

        # Vehicle/Item usage variables
    omaga_v = md.addVars(V, vtype=GRB.BINARY, name="omaga_v")  # Vehicle v is used for pickup
    # sita_av = md.addVars(A, V, vtype=GRB.BINARY, name="sita_av") # Item a is on pickup/delivery vehicle v --- REMOVED
    sita1_av = md.addVars(A, V, vtype=GRB.BINARY, name="sita1_av")  # Item a is on PICKUP vehicle v
    sita2_av = md.addVars(A, V, vtype=GRB.BINARY, name="sita2_av")  # Item a is on DELIVERY vehicle v
    gama_a1a2 = md.addVars(A, A, vtype=GRB.BINARY, name="gama_a1a2")  # Relative position x (a1 left of a2)
    nita_a1a2 = md.addVars(A, A, vtype=GRB.BINARY, name="nita_a1a2")  # Relative position y (a1 below a2)
    sita_ijaw = md.addVars(D, D, A, W, vtype=GRB.BINARY, name="sita_ijaw")  # Item a transferred i->j on vehicle w

    # Time variables
    s1_iv = md.addVars(AllNodes, V, lb=0, ub=Tmax, name="s1")  # Start time at node i for pickup vehicle v
    s2_iv = md.addVars(AllNodes, V, lb=0, ub=Tmax, name="s2")  # Start time at node i for delivery vehicle v
    a_i = md.addVars(D, lb=0, ub=Tmax, name="a")  # Cross-dock processing completion time at dock i
    b_i = md.addVars(D, lb=0, ub=Tmax, name="b")  # Consolidation/arrival completion time at dock i

    # --- Set objective function ---
    # Use the combined distance matrix e_ij
    # Sum over relevant arcs for each vehicle type
    md.setObjective(
        quicksum(e_ij[i][j] * x1_ijv[i, j, v] * c1_v[v] for v in V for i in DM for j in DM if i != j) +
        quicksum(e_ij[i][j] * x2_ijv[i, j, v] * c1_v[v] for v in V for i in DN for j in DN if i != j) +
        quicksum(v_ij[i, j] * e_ij[i][j] * c2 for i in D for j in D if i != j),  # Transfer cost uses D-D distance
        GRB.MINIMIZE
    )

    # --- Pickup Constraints (using x1, z1) ---
    # (1) Each pickup location M is visited exactly once by some vehicle v
    for j in M:
        md.addConstr(quicksum(x1_ijv[i, j, v] for v in V for i in DM if i != j) == 1, name=f'c1_{j}')

    # (2) Vehicle capacity constraint for pickup (by weight/volume - using p_i as proxy for load)
    for v in V:
        # Sum p_i for nodes j in M visited by vehicle v
        md.addConstr(quicksum(p_i[j - num_d] * quicksum(x1_ijv[i, j, v] for i in DM if i != j) for j in M) <= q1_v[v], name=f'c2_{v}')

    # (5) Flow conservation for pickup process (vehicles v, nodes l in DM)
    for v in V:
        for l in DM:
            md.addConstr(quicksum(x1_ijv[i, l, v] for i in DM if i != l) == quicksum(x1_ijv[l, j, v] for j in DM if j != l), name=f'c5_{v}_{l}')

    # 修改：车辆可以从任意越库中心出发，返回任意越库中心（开环）
    for v in V:
        md.addConstr(quicksum(x1_ijv[i, j, v] for i in D for j in DM if i != j) <= 1, name=f'c_start_D_{v}')
        md.addConstr(quicksum(x1_ijv[i, j, v] for i in DM for j in D if i != j) <= 1, name=f'c_end_D_{v}')
        # 移除了闭环的约束: md.addConstr(quicksum(x1_ijv[i, j, v] for i in D for j in DM if i !=j) == quicksum(x1_ijv[i, j, v] for i in DM for j in D if i !=j), name=f'c_start_end_match_{v}')

    # (c50, c51 - link omaga_v to usage) - Determine if vehicle v serves any M node
    for v in V:
        # If any arc enters M for vehicle v, omaga_v must be 1
        md.addConstr(quicksum(x1_ijv[i, j, v] for i in DM for j in M if i != j) <= L * omaga_v[v],
                     name=f'c_omaga_def1_{v}')
        # If omaga_v is 1, vehicle v must have at least one arc starting from D
        md.addConstr(omaga_v[v] <= quicksum(x1_ijv[i, j, v] for i in D for j in DM if i != j),
                     name=f'c_omaga_def2_{v}')

    # (6) Cross-dock center capacity constraint (incoming load from M assigned to D)
    for i in D:
        # Sum p_i for M nodes j assigned to dock i
        md.addConstr(quicksum(p_i[j - num_d] * z1_ij[i, j] for j in M) <= w_i[i], name=f'c6_{i}')

    # (7) Link pickup route x1 with dock assignment z1
    # If M node j is visited by vehicle v (sum x1 > 0), and v uses dock i (sum x1 from/to i > 0), then z1_ij must be 1.
    for v in V:
        for j in M:
            for i in D:
                # vehicle_uses_j = quicksum(x1_ijv[k, j, v] + x1_ijv[j, k, v] for k in DM if k != j) # Whether v visits j
                # vehicle_uses_dock_i = quicksum(x1_ijv[i, k, v] + x1_ijv[k, i, v] for k in DM if k != i) # Whether v uses dock i
                # md.addConstr(z1_ij[i, j] >= vehicle_uses_j + vehicle_uses_dock_i - 1, name=f'c7_link_{v}_{j}_{i}') # Incorrect logic
                # Simplified: If vehicle v leaves dock i, and visits M node j eventually, z1[i,j]=1?
                # Or, if vehicle v visits M node j, and returns to dock i, z1[i,j]=1?
                # Let's enforce: If M node j is visited by vehicle v, it must be assigned (via z1) to the dock i that vehicle v starts from/ends at.
                md.addConstr(z1_ij[i, j] >= quicksum(x1_ijv[i, k, v] for k in DM if k != i) + quicksum(
                    x1_ijv[k, j, v] for k in DM if k != j) - 1,
                             name=f'c7_link_a_{v}_{i}_{j}')  # If v starts at i and v visits j
                md.addConstr(z1_ij[i, j] >= quicksum(x1_ijv[k, i, v] for k in DM if k != i) + quicksum(
                    x1_ijv[j, k, v] for k in DM if k != j) - 1,
                             name=f'c7_link_b_{v}_{i}_{j}')  # If v ends at i and v visits j

    # (9) Each pickup point j in M is assigned to exactly one cross-dock center i in D
    for j in M:
        md.addConstr(quicksum(z1_ij[i, j] for i in D) == 1,
                     name=f'c9_{j}')  # Constraint 1 ensures it's visited, so must be assigned

    # --- Delivery Constraints (using x2, z2) ---
    # (10) Each delivery point j in N is visited exactly once by some vehicle v
    for j in N:
        md.addConstr(quicksum(x2_ijv[i, j, v] for v in V for i in DN if i != j) == 1, name=f'c10_{j}')

    # (11) Vehicle capacity constraint for delivery (sum demand of visited N nodes)
    for v in V:
        md.addConstr(
            quicksum(
                sum(demand[j][k] for k in M) * quicksum(x2_ijv[i, j, v] for i in DN if i != j)
                for j in N
            ) <= q1_v[v],
            name=f'c11_{v}'
        )
    # (14) Flow conservation for delivery process (vehicles v, nodes l in DN)
    for v in V:
        for l in DN:
            md.addConstr(quicksum(x2_ijv[i, l, v] for i in DN if i != l) == quicksum(x2_ijv[l, j, v] for j in DN if j != l), name=f'c14_{v}_{l}')

    # 修改：车辆可以从任意越库中心出发，返回任意越库中心（开环）
    for v in V:
        md.addConstr(quicksum(x2_ijv[i, j, v] for i in D for j in DN if i != j) <= 1, name=f'c_del_start_D_{v}')
        md.addConstr(quicksum(x2_ijv[i, j, v] for i in DN for j in D if i != j) <= 1, name=f'c_del_end_D_{v}')
        # 移除了闭环的约束: md.addConstr(quicksum(x2_ijv[i, j, v] for i in D for j in DN if i !=j) == quicksum(x2_ijv[i, j, v] for i in DN for j in D if i !=j), name=f'c_del_start_end_match_{v}')

    # ... existing code ...

    # --- Link pickup route x1 with dock assignment z1 ---
    # 修改：因为开环模式下，车辆的起点和终点可能不同，需要修改z1和x1的关联约束
    for v in V:
        for j in M:
            for i in D:
                 # 如果车辆v从dock i出发并访问了节点j，那么节点j应该分配给dock i
                 md.addConstr(z1_ij[i, j] >= quicksum(x1_ijv[i, k, v] for k in DM if k!=i) + quicksum(x1_ijv[k, j, v] for k in DM if k!=j) - 1, name=f'c7_link_a_{v}_{i}_{j}')
                 # 如果车辆v访问了节点j并返回dock i，那么节点j应该分配给dock i
                 md.addConstr(z1_ij[i, j] >= quicksum(x1_ijv[k, i, v] for k in DM if k!=i) + quicksum(x1_ijv[j, k, v] for k in DM if k!=j) - 1, name=f'c7_link_b_{v}_{i}_{j}')

    # --- Link delivery route x2 with dock assignment z2 ---
    # 修改：因为开环模式下，车辆的起点和终点可能不同，需要修改z2和x2的关联约束
    for v in V:
        for j in N:
            for i in D:
                 md.addConstr(z2_ij[i, j] >= quicksum(x2_ijv[i, k, v] for k in DN if k!=i) + quicksum(x2_ijv[k, j, v] for k in DN if k!=j) - 1, name=f'c16_link_a_{v}_{i}_{j}')
                 md.addConstr(z2_ij[i, j] >= quicksum(x2_ijv[k, i, v] for k in DN if k!=i) + quicksum(x2_ijv[j, k, v] for k in DN if k!=j) - 1, name=f'c16_link_b_{v}_{i}_{j}')

        # (18) Each delivery point j in N is assigned to exactly one cross-dock center i in D
        for j in N:
            md.addConstr(quicksum(z2_ij[i, j] for i in D) == 1, name=f'c18_{j}')  # Constraint 10 ensures visit

        # (19, 22) Transfer vehicle capacity and assignment linking
        for i in D:
            for j in D:
                if i != j:
                    # (19) Total quantity transferred i->j <= total capacity of vehicles assigned i->j (v_ij * q2)
                    md.addConstr(quicksum(y_ijl[i, j, k] for k in M) <= v_ij[i, j] * q2, name=f'c19_{i}_{j}')
                    # (22) Link integer v_ij (number of vehicles) with binary v2_ijw (specific vehicle assignment)
                    md.addConstr(quicksum(v2_ijw[i, j, w] for w in W) == v_ij[i, j], name=f'c22_{i}_{j}')

                    # (22.3) Link x_ijlw (item from l on vehicle w, i->j) to v2_ijw (vehicle w assignment i->j)
                    for w in W:
                        # If *any* item from supplier l is on transfer vehicle w (i->j), then w must make that trip
                        md.addConstr(quicksum(x_ijlw[i, j, l, w] for l in M) >= v2_ijw[i, j, w],
                                     name=f'c223b_{i}_{j}_{w}')  # Simplified: if v2=1, x must be >=1
                        # An item from l can only be on vehicle w (i->j) if that vehicle actually makes the trip
                        for l in M:
                            md.addConstr(x_ijlw[i, j, l, w] <= v2_ijw[i, j, w], name=f'c223a_{i}_{j}_{l}_{w}')

                    # (22.4) Link transfer quantity y_ijl with specific item transfer flag x_ijlw
                    for l in M:
                        supplier_idx = l - num_d
                        # If total quantity y_ijl > 0, then at least one vehicle w must carry items from l (sum x_ijlw >= 1)
                        md.addConstr(y_ijl[i, j, l] <= p_i[supplier_idx] * quicksum(x_ijlw[i, j, l, w] for w in W),
                                     name=f'c224a_{i}_{j}_{l}')
                        # Forcing sum(x_ijlw) to be 1 if y > 0 can be done via Big M:
                        md.addConstr(quicksum(x_ijlw[i, j, l, w] for w in W) * L >= y_ijl[i, j, l],
                                     name=f'c224b_{i}_{j}_{l}')

        # # --- MTZ Subtour Elimination ---*(增加了时间约束条件这个不需要)
        # for i in D:
        #     md.addConstr(mi[i] == 0, name=f'mtz_dock_zero_{i}')
        # # (23) Pickup subtours (DM nodes)
        # for v in V:
        #     for i in DM:
        #         for j in M: # Enforce for arcs ending in M (standard MTZ)
        #             if i != j:
        #                 md.addConstr(mi[i] - mi[j] + MTZ_M * x1_ijv[i, j, v] <= MTZ_M - service_time[i], name=f'c23_{v}_{i}_{j}') # Incorporate service time? Or use 1? Standard uses 1. Let's use 1 for now.
        #                 md.addConstr(mi[i] - mi[j] + MTZ_M * x1_ijv[i, j, v] <= MTZ_M - 1, name=f'c23_{v}_{i}_{j}')
        #
        #
        # # (24) Delivery subtours (DN nodes)
        # for v in V:
        #     for i in DN:
        #         for j in N: # Enforce for arcs ending in N
        #              if i != j:
        #                 md.addConstr(mi[i] - mi[j] + MTZ_M * x2_ijv[i, j, v] <= MTZ_M - 1, name=f'c24_{v}_{i}_{j}')
        #
        # # MTZ Bounds (ensure dock is effectively node 0 in sequences)
        # # for i in D:
        # #      md.addConstr(mi[i] == 0, name=f'mtz_dock_zero_{i}') # Force dock MTZ var to 0 (or 1?)
        # # This might be too restrictive if routes don't start/end at the same dock.
        # # Standard MTZ usually requires mi >= 1 for non-depot nodes.
        # for i in M:
        #     md.addConstr(mi[i] >= 1, name=f'mtz_pickup_lb_{i}')
        # for i in N:
        #     md.addConstr(mi[i] >= 1, name=f'mtz_delivery_lb_{i}')

        # --- 2D Loading Constraints ---
        # A = list of unique item indices (0-based)
        # I_processed = dictionary mapping global node index (int) -> list of item indices (A)

        # Map item 'a' back to its primary supplier node 'l' (global M index)
        supplier_of_item = {}
        for l_node in M:
            items_at_l = I_processed.get(l_node, [])
            for item_idx in items_at_l:
                if item_idx not in supplier_of_item:  # Assign first supplier found
                    supplier_of_item[item_idx] = l_node

            # (25-1) Link item 'a' to pickup vehicle 'v' (sita1_av) if 'v' visits the M node where 'a' originates
        for a1 in A:
            if a1 in supplier_of_item:
                supplier_node_l = supplier_of_item[a1]  # Global M index
                for v in V:
                    # If vehicle v visits supplier_node_l (sum of incoming arcs = 1), then sita1_av[a1, v] = 1
                    md.addConstr(
                        quicksum(x1_ijv[k, supplier_node_l, v] for k in DM if k != supplier_node_l) == sita1_av[a1, v],
                        name=f'c251_{a1}_{v}')
                    # Ensure sita1 is 0 if vehicle doesn't visit supplier (Gurobi might infer this, but explicit is safer)
                    # md.addConstr(sita1_av[a1, v] <= quicksum(x1_ijv[k, supplier_node_l, v] for k in DM if k != supplier_node_l)) # This is implicitly handled by the equality

            # (25-2) Link item 'a' to delivery vehicle 'v' (sita2_av) if 'v' visits the N node where 'a' is delivered
            # Need mapping from item 'a' to its destination node 'n'
        delivery_node_of_item = {}
        for n_node in N:
            items_at_n = I_processed.get(n_node, [])
            for item_idx in items_at_n:
                # Assuming an item goes to only one destination listed in I
                if item_idx not in delivery_node_of_item:
                    delivery_node_of_item[item_idx] = n_node

        for a1 in A:
            if a1 in delivery_node_of_item:
                delivery_node_n = delivery_node_of_item[a1]  # Global N index
                for v in V:
                    # If vehicle v visits delivery_node_n, then sita2_av[a1, v] = 1
                    md.addConstr(
                        quicksum(x2_ijv[k, delivery_node_n, v] for k in DN if k != delivery_node_n) == sita2_av[a1, v],
                        name=f'c252_{a1}_{v}')
            # else: # Item might only exist at supplier or only at customer? Ensure sita1/sita2 are 0 if not handled?
            #     for v in V:
            # md.addConstr(sita1_av[a1, v] == 0, name=f'c25_unused_pickup_{a1}_{v}') # Only if a1 not in supplier_of_item
            # md.addConstr(sita2_av[a1, v] == 0, name=f'c25_unused_delivery_{a1}_{v}') # Only if a1 not in delivery_node_of_item
            # These are likely not needed if the main constraints work correctly.

        # (26) Item x-coordinate <= Vehicle length (Pickup/Delivery Vehicle v) - Now applied using sita1_av (Pickup Leg)
        Packing_M_PD = max(max(l_v), max(w_v)) * 2  # Big M for disabling constraint
        for v in V:
            for a1 in A:
                md.addConstr(
                    x_a[a1] + l_a[a1] * (1 - u_a[a1]) + w_a[a1] * u_a[a1] <= l_v[v] + Packing_M_PD * (
                                1 - sita1_av[a1, v]),
                    # Use sita1_av
                    name=f'c26_{v}_{a1}'
                )

        # (27) Item y-coordinate <= Vehicle width (Pickup/Delivery Vehicle v) - Now applied using sita1_av (Pickup Leg)
        for v in V:
            for a1 in A:
                md.addConstr(
                    y_a[a1] + w_a[a1] * (1 - u_a[a1]) + l_a[a1] * u_a[a1] <= w_v[v] + Packing_M_PD * (
                                1 - sita1_av[a1, v]),
                    # Use sita1_av
                    name=f'c27_{v}_{a1}'
                )

        # (28-29-30) Item non-overlapping constraints (Pickup/Delivery Vehicle v) - Now applied using sita1_av (Pickup Leg)
        for v in V:
            for a1 in A:
                for a2 in A:
                    if a1 < a2:  # Avoid duplicate constraints a1/a2 vs a2/a1 and self-comparison
                        # These constraints are only active if BOTH a1 and a2 are on pickup vehicle v (sita1_av[a1,v]=1 and sita1_av[a2,v]=1)

                        # (28) Item a1 is left of a2 OR Item a2 is left of a1
                        md.addConstr(
                            x_a[a1] + l_a[a1] * (1 - u_a[a1]) + w_a[a1] * u_a[a1] <= x_a[a2] + Packing_M_PD * gama_a1a2[
                                a1, a2] + Packing_M_PD * (2 - sita1_av[a1, v] - sita1_av[a2, v]),
                            name=f'c28x1_{a1}_{a2}_{v}')  # Use sita1_av
                        md.addConstr(x_a[a2] + l_a[a2] * (1 - u_a[a2]) + w_a[a2] * u_a[a2] <= x_a[a1] + Packing_M_PD * (
                                1 - gama_a1a2[a1, a2]) + Packing_M_PD * (2 - sita1_av[a1, v] - sita1_av[a2, v]),
                                     name=f'c28x2_{a1}_{a2}_{v}')  # Use sita1_av

                        # (29) Item a1 is below a2 OR Item a2 is below a1
                        md.addConstr(
                            y_a[a1] + w_a[a1] * (1 - u_a[a1]) + l_a[a1] * u_a[a1] <= y_a[a2] + Packing_M_PD * nita_a1a2[
                                a1, a2] + Packing_M_PD * (2 - sita1_av[a1, v] - sita1_av[a2, v]),
                            name=f'c29y1_{a1}_{a2}_{v}')  # Use sita1_av
                        md.addConstr(y_a[a2] + w_a[a2] * (1 - u_a[a2]) + l_a[a2] * u_a[a2] <= y_a[a1] + Packing_M_PD * (
                                1 - nita_a1a2[a1, a2]) + Packing_M_PD * (2 - sita1_av[a1, v] - sita1_av[a2, v]),
                                     name=f'c29y2_{a1}_{a2}_{v}')  # Use sita1_av

                        # (30) Non-overlap choice
                        md.addConstr(gama_a1a2[a1, a2] + gama_a1a2[a2, a1] + nita_a1a2[a1, a2] + nita_a1a2[
                            a2, a1] >= 1 - Packing_M_PD * (2 - sita1_av[a1, v] - sita1_av[a2, v]),
                                     name=f'c30_NonOverlapChoice_{a1}_{a2}_{v}')  # Use sita1_av
        # --- Transfer Vehicle 2D Packing (using sita_ijaw) ---
        # (31) Link item 'a' to transfer vehicle 'w' (sita_ijaw) if 'a' originates from 'l' and 'l' uses transfer 'w' (x_ijlw)
        for i in D:
            for j in D:
                if i == j: continue
                for w in W:
                    for a1 in A:
                        if a1 in supplier_of_item:
                            supplier_l = supplier_of_item[a1]  # Global index of supplier M node
                            # If item a1 is on transfer w (i->j), then x_ijlw for its supplier l must be 1.
                            md.addConstr(sita_ijaw[i, j, a1, w] <= x_ijlw[i, j, supplier_l, w],
                                         name=f'c31a_{i}_{j}_{a1}_{w}')
                            # Also link sita_ijaw to the overall transfer decision y_ijl > 0?
                            # If sita_ijaw=1, then y_ijl for its supplier must be > 0 (using Big M).
                            md.addConstr(sita_ijaw[i, j, a1, w] * 0.001 <= y_ijl[i, j, supplier_l],
                                         name=f'c31b_{i}_{j}_{a1}_{w}')

        # (32-33) Item coordinate constraints for transfer vehicles (w)
        Transfer_Packing_M = max(max(l_w), max(w_w)) * 2  # Big M for transfer vehicles
        for w in W:
            for i in D:  # Origin dock
                for j in D:  # Destination dock
                    if i == j: continue
                    for a1 in A:
                        # Active only if sita_ijaw[i, j, a1, w] == 1
                        md.addConstr(
                            x_a[a1] + l_a[a1] * (1 - u_a[a1]) + w_a[a1] * u_a[a1] <= l_w[w] + Transfer_Packing_M * (
                                        1 - sita_ijaw[i, j, a1, w]), name=f'c32_{w}_{i}_{j}_{a1}')
                        md.addConstr(
                            y_a[a1] + w_a[a1] * (1 - u_a[a1]) + l_a[a1] * u_a[a1] <= w_w[w] + Transfer_Packing_M * (
                                        1 - sita_ijaw[i, j, a1, w]), name=f'c33_{w}_{i}_{j}_{a1}')

        # (34-35-36) Item non-overlapping constraints for transfer vehicles (w)
        for w in W:
            for i in D:
                for j in D:
                    if i == j: continue
                    for a1 in A:
                        for a2 in A:
                            if a1 < a2:
                                # Active if BOTH a1, a2 on transfer w (i->j)
                                # (34) X-overlap
                                md.addConstr(x_a[a1] + l_a[a1] * (1 - u_a[a1]) + w_a[a1] * u_a[a1] <= x_a[
                                    a2] + Transfer_Packing_M * gama_a1a2[a1, a2] + Transfer_Packing_M * (
                                                         2 - sita_ijaw[i, j, a1, w] - sita_ijaw[i, j, a2, w]),
                                             name=f'c34x1_{w}_{i}_{j}_{a1}_{a2}')
                                md.addConstr(x_a[a2] + l_a[a2] * (1 - u_a[a2]) + w_a[a2] * u_a[a2] <= x_a[
                                    a1] + Transfer_Packing_M * (1 - gama_a1a2[a1, a2]) + Transfer_Packing_M * (
                                                         2 - sita_ijaw[i, j, a1, w] - sita_ijaw[i, j, a2, w]),
                                             name=f'c34x2_{w}_{i}_{j}_{a1}_{a2}')
                                # (35) Y-overlap
                                md.addConstr(y_a[a1] + w_a[a1] * (1 - u_a[a1]) + l_a[a1] * u_a[a1] <= y_a[
                                    a2] + Transfer_Packing_M * nita_a1a2[a1, a2] + Transfer_Packing_M * (
                                                         2 - sita_ijaw[i, j, a1, w] - sita_ijaw[i, j, a2, w]),
                                             name=f'c35y1_{w}_{i}_{j}_{a1}_{a2}')
                                md.addConstr(y_a[a2] + w_a[a2] * (1 - u_a[a2]) + l_a[a2] * u_a[a2] <= y_a[
                                    a1] + Transfer_Packing_M * (1 - nita_a1a2[a1, a2]) + Transfer_Packing_M * (
                                                         2 - sita_ijaw[i, j, a1, w] - sita_ijaw[i, j, a2, w]),
                                             name=f'c35y2_{w}_{i}_{j}_{a1}_{a2}')
                                # (36) Relative position choice
                                md.addConstr(gama_a1a2[a1, a2] + (1 - gama_a1a2[a1, a2]) + nita_a1a2[a1, a2] + (
                                            1 - nita_a1a2[a1, a2]) >= 1 - Transfer_Packing_M * (
                                                         2 - sita_ijaw[i, j, a1, w] - sita_ijaw[i, j, a2, w]),
                                             name=f'c36_NonOverlapChoice_{w}_{i}_{j}_{a1}_{a2}')

        # --- Time Constraints ---
        # Use combined e_ij matrix and correct node service times/processing times

        for v in V:
            for i in M:
                for j in M:
                    if i != j:
                        travel_time = (e_ij[i][j] / speed_v[v]) * 60 if speed_v[v] > 0 else Tmax * 10
                        st_i = service_time[i]
                        md.addConstr(
                            s1_iv[i, v] + st_i + travel_time <= s1_iv[j, v] + L * (1 - x1_ijv[i, j, v]),
                            name=f'time_pickup_{v}_{i}_{j}'
                        )
        #
        #     # 修改delivery阶段的时间约束
        for v in V:
            for i in N:
                for j in N:
                    if i != j:
                        travel_time = (e_ij[i][j] / speed_v[v]) * 60 if speed_v[v] > 0 else Tmax * 10
                        st_i = service_time[i]
                        md.addConstr(
                            s2_iv[i, v] + st_i + travel_time <= s2_iv[j, v] + Tmax * (1 - x2_ijv[i, j, v]),
                            name=f'time_delivery_{v}_{i}_{j}'
                        )

        # Cross-dock processing time constraints
        for i in D:  # For each dock i
            # b_i[i] = time last pickup vehicle serving dock i arrives back at dock i.
            # a_i[i] = time processing finishes at dock i.
            # s2_iv[i,v] = time delivery vehicle v departs from dock i.

            # Link pickup arrival time s1 back at dock i to consolidation time b_i
            for v in V:
                # For every arc (l, i) where l is in M used by vehicle v, s1[l] + service[l] + travel[l,i] <= b[i]
                for l in M:  # Last M stop before returning to dock i
                    travel_time_li = e_ij[l][i] / speed_v[v] * 60 if speed_v[v] > 0 else Tmax * 10
                    st_l = service_time[l]
                    md.addConstr(s1_iv[l, v] + st_l + travel_time_li <= b_i[i] + L * (1 - x1_ijv[l, i, v]),
                                 name=f'b_time_{i}_{v}_{l}')
                # What if the route is just D -> D? b_i should be 0 or start time? Assume routes must visit M/N if active.
                # If v starts and ends at i without visiting M (x1_ijv[i,i,v]=1?), b_i should be linked to s1_iv[i,v]?
                # The formulation assumes active vehicles visit M or N.

            # Cross-dock processing time starts after last arrival (b_i)
            # processing_time[i] is for dock 0, 1, 2..
            md.addConstr(b_i[i] + processing_time[i] <= a_i[i], name=f'cross_dock_processing_{i}')

        # Transfer time constraints between cross-docks
        for i in D:
            for j in D:
                if i != j:
                    for w in W:
                        travel_time_ij = e_ij[i][j] / speed_w[w] * 60 if speed_w[w] > 0 else Tmax * 10
                        # Transfer leaves origin i *after* processing finishes (a_i)
                        # Arrives at destination j at a_i + travel_time
                        # Must arrive at j *before* consolidation/delivery prep starts (b_j) ?
                        # Or maybe arrival links to delivery start time s2? Check logic.
                        # Let's assume transfer must arrive before deliveries can be prepared (b_j).
                        md.addConstr(
                            a_i[i] + travel_time_ij <= b_i[j] + L * (1 - v2_ijw[i, j, w]),
                            name=f'transfer_time_{i}_{j}_{w}'
                        )

        # Delivery vehicle start time constraints
        for i in D:
            for v in V:
                # s2_iv[i,v] = start time of service for delivery vehicle v at dock i (i.e., departure time)
                # Vehicle v can only depart from dock i *after* processing is complete (a_i)
                # Constraint only active if vehicle v actually departs from dock i (sum x2_ijv from i > 0)
                md.addConstr(
                    a_i[i] <= s2_iv[i, v] + L * (1 - quicksum(x2_ijv[i, j, v] for j in N)),
                    # Active only if v departs from i to N
                    name=f'delivery_start_{i}_{v}'
                )

        # Final time horizon constraints (redundant given variable bounds, but good practice)
        # Already defined as variable bounds ub=Tmax

        # --- Solve ---
        # Set solver parameters (optional)
        md.Params.TimeLimit = 7200  # Limit solve time to 30 minutes
        # md.Params.Method = 2 # Barrier method, might be faster for large LPs
        # md.Params.Presolve = 1
        md.Params.MIPGap = 0.001  # Set acceptable MIP gap to 0.1%

        # Solve the model
        md.optimize()

        # --- Process results ---
        solution = {
            "objective_value": None,
            "runtime": md.Runtime,
            "gap": None,
            "status_code": md.status,
            "status_message": "",
            "pickup_routes": [],
            "delivery_routes": [],
            "transfers": [],
            "cross_dock_assignments": {"pickup": {}, "delivery": {}},
            "item_loading": [],
            "times": {
                "pickup_start_times": {},
                "delivery_start_times": {},
                "cross_dock_times": {}
            },
            "costs": {}
        }

        # Map Gurobi status codes to messages
        status_map = {
            GRB.Status.LOADED: "Loaded",
            GRB.Status.OPTIMAL: "Optimal",
            GRB.Status.INFEASIBLE: "Infeasible",
            GRB.Status.INF_OR_UNBD: "Infeasible or Unbounded",
            GRB.Status.UNBOUNDED: "Unbounded",
            GRB.Status.CUTOFF: "Cutoff",
            GRB.Status.ITERATION_LIMIT: "Iteration Limit",
            GRB.Status.NODE_LIMIT: "Node Limit",
            GRB.Status.TIME_LIMIT: "Time Limit",
            GRB.Status.SOLUTION_LIMIT: "Solution Limit",
            GRB.Status.INTERRUPTED: "Interrupted",
            GRB.Status.NUMERIC: "Numeric",
            GRB.Status.SUBOPTIMAL: "Suboptimal",
            GRB.Status.USER_OBJ_LIMIT: "User Objective Limit",
        }
        solution["status_message"] = status_map.get(md.status, f"Unknown Status ({md.status})")

        if md.status == GRB.Status.INFEASIBLE:
            print('Model is infeasible. Computing IIS...')
            try:
                md.computeIIS()
                md.write("model_iis.ilp")
                print("IIS written to model_iis.ilp")
                infeasible_constraints = []
                for c in md.getConstrs():
                    if c.IISConstr:
                        infeasible_constraints.append(c.constrName)
                for v_gurobi in md.getVars():  # Use v_gurobi to avoid clash
                    if v_gurobi.IISLB > 0 or v_gurobi.IISUB > 0:
                        infeasible_constraints.append(f"Var {v_gurobi.VarName} bounds")
                solution["infeasible_constraints"] = infeasible_constraints
            except Exception as e:
                print(f"Error computing IIS: {e}")
                solution["infeasible_constraints"] = f"Error computing IIS: {e}"
            return solution


        elif md.status in [GRB.OPTIMAL, GRB.TIME_LIMIT, GRB.INTERRUPTED, GRB.SUBOPTIMAL, GRB.SOLUTION_LIMIT]:
            print(f"Solver finished: {solution['status_message']}")

            if md.SolCount > 0:  # Check if a solution exists
                solution["objective_value"] = md.objVal
                try:
                    solution["gap"] = md.MIPGap
                except AttributeError:
                    solution["gap"] = "N/A (LP?)"  # MIPGap might not exist for pure LP or other cases

                # Extract pickup routes (x1)
                for v_idx in V:
                    route = []
                    start_node = -1
                    # Find start from D
                    for i in D:
                        for j in DM:
                            if i != j and x1_ijv[i, j, v_idx].X > 0.5:
                                start_node = i
                                route.append((i, j))
                                break
                        if start_node != -1: break

                    # Follow path
                    if start_node != -1:
                        curr = route[0][1]
                        visited_in_route = {start_node, curr}
                        while len(route) < num_nodes:  # Continue until we've tracked the full route
                            found_next = False
                            for next_node in DM:
                                if curr != next_node and x1_ijv[curr, next_node, v_idx].X > 0.5:
                                    if next_node in visited_in_route and next_node != start_node: continue  # Allow return to start
                                    route.append((curr, next_node))
                                    visited_in_route.add(next_node)
                                    curr = next_node
                                    found_next = True
                                    break
                            if not found_next or curr in D: break  # Stop if no next node or back at a dock
                    if route:
                        solution["pickup_routes"].append({"vehicle": v_idx, "route": route})

                # Extract delivery routes (x2)
                for v_idx in V:
                    route = []
                    start_node = -1
                    # Find start from D
                    for i in D:
                        for j in DN:
                            if i != j and x2_ijv[i, j, v_idx].X > 0.5:
                                start_node = i
                                route.append((i, j))
                                break
                        if start_node != -1: break

                    # Follow path
                    if start_node != -1:
                        curr = route[0][1]
                        visited_in_route = {start_node, curr}
                        while len(route) < num_nodes:  # Continue until we've tracked the full route
                            found_next = False
                            for next_node in DN:
                                if curr != next_node and x2_ijv[curr, next_node, v_idx].X > 0.5:
                                    if next_node in visited_in_route and next_node != start_node: continue  # Allow return to start
                                    route.append((curr, next_node))
                                    visited_in_route.add(next_node)
                                    curr = next_node
                                    found_next = True
                                    break
                            if not found_next or curr in D: break  # Stop if no next node or back at a dock
                    if route:
                        solution["delivery_routes"].append({"vehicle": v_idx, "route": route})

                # Extract cross-dock assignments
                for i in D:
                    assigned_pickup = []
                    assigned_delivery = []
                    for j in M:
                        if z1_ij[i, j].X > 0.5:
                            assigned_pickup.append(j)
                    for j in N:
                        if z2_ij[i, j].X > 0.5:
                            assigned_delivery.append(j)
                    solution["cross_dock_assignments"]["pickup"][f"dock_{i}"] = assigned_pickup
                    solution["cross_dock_assignments"]["delivery"][f"dock_{i}"] = assigned_delivery

                # Extract transfers
                for i in D:
                    for j in D:
                        if i != j and v_ij[i, j].X > 0.5:  # Check if any transfer vehicles used i->j
                            items_transferred = []
                            assigned_vehicles = []
                            total_quantity = 0
                            for l in M:
                                if y_ijl[i, j, l].X > 1e-6:  # Check for transferred quantity
                                    items_transferred.append(
                                        {"from_supplier_node": l, "quantity": round(y_ijl[i, j, l].X, 4)})
                                    total_quantity += y_ijl[i, j, l].X
                            for w in W:
                                if v2_ijw[i, j, w].X > 0.5:
                                    assigned_vehicles.append(w)

                            if total_quantity > 1e-6:  # Only add if quantity > 0
                                solution["transfers"].append({
                                    "from_dock": i,
                                    "to_dock": j,
                                    "num_vehicles": int(round(v_ij[i, j].X)),
                                    "vehicle_ids": assigned_vehicles,
                                    "total_quantity": round(total_quantity, 4),
                                    "items_by_supplier": items_transferred
                                })

                # Extract item loading (Coordinates and vehicle assignments)
                for a1 in A:
                    # assigned_pd_vehicles = [v for v in V if sita_av[a1, v].X > 0.5] # Old logic
                    assigned_pickup_vehicles = [v for v in V if sita1_av[a1, v].X > 0.5]
                    assigned_delivery_vehicles = [v for v in V if sita2_av[a1, v].X > 0.5]
                    assigned_tr_info = []
                    for w in W:
                        for i in D:
                            for j in D:
                                if i != j and sita_ijaw[i, j, a1, w].X > 0.5:
                                    assigned_tr_info.append({"vehicle": w, "from_dock": i, "to_dock": j})

                    # Only record if assigned to at least one vehicle phase
                    if assigned_pickup_vehicles or assigned_delivery_vehicles or assigned_tr_info:
                        solution["item_loading"].append({
                            "item": a1,
                            "x": round(x_a[a1].X, 4),  # Note: These coords are based on pickup constraints C26/27 now
                            "y": round(y_a[a1].X, 4),  # Note: These coords are based on pickup constraints C26/27 now
                            "rotated": u_a[a1].X > 0.5,
                            # "pickup_delivery_vehicles": assigned_pd_vehicles, # Old key
                            "pickup_vehicles": assigned_pickup_vehicles,  # New key
                            "delivery_vehicles": assigned_delivery_vehicles,  # New key
                            "transfer_assignments": assigned_tr_info
                        })

                # Extract time information
                for i in AllNodes:
                    node_times_s1 = {}
                    node_times_s2 = {}
                    for v_idx in V:
                        if s1_iv[i, v_idx].X > 1e-6:  # Use small tolerance
                            node_times_s1[f"v{v_idx}"] = round(s1_iv[i, v_idx].X, 4)
                        if s2_iv[i, v_idx].X > 1e-6:
                            node_times_s2[f"v{v_idx}"] = round(s2_iv[i, v_idx].X, 4)
                    if node_times_s1:
                        solution["times"]["pickup_start_times"][f"node{i}"] = node_times_s1
                    if node_times_s2:
                        solution["times"]["delivery_start_times"][f"node{i}"] = node_times_s2

                for i in D:
                    solution["times"]["cross_dock_times"][f"dock{i}"] = {
                        "consolidation_complete_b": round(b_i[i].X, 4),
                        "processing_complete_a": round(a_i[i].X, 4)
                    }

                # Calculate costs from objective components (more reliable than recalculating)
                cost1 = sum(
                    e_ij[i][j] * x1_ijv[i, j, v_idx].X * c1_v[v_idx] for v_idx in V for i in DM for j in DM if i != j)
                cost2 = sum(
                    e_ij[i][j] * x2_ijv[i, j, v_idx].X * c1_v[v_idx] for v_idx in V for i in DN for j in DN if i != j)
                cost3 = sum(v_ij[i, j].X * e_ij[i][j] * c2 for i in D for j in D if i != j)  # Use v_ij result

                solution["costs"] = {
                    "pickup_cost": round(cost1, 4),
                    "delivery_cost": round(cost2, 4),
                    "transfer_cost": round(cost3, 4),
                    "total_cost": round(solution["objective_value"], 4)  # Use reported objective value
                }

                return solution

            else:  # No solution found even if status wasn't infeasible
                print("Model solved but no feasible solution found/available.")
                return solution


        else:  # Other statuses (e.g., unbounded, numeric error)
            print(f'Optimization finished with unhandled status: {solution["status_message"]}')
            return solution

# --- Main Execution ---
if __name__ == "__main__":
    import os
    import time
    import json
    import re

    # 算例目录和求解方案输出目录

    instances_dir = "D:/多越库论文代码/精确代码/instances"
    solutions_dir = "D:/多越库论文代码/精确代码/solutions_Open"
    # 确保方案输出目录存在
    os.makedirs(solutions_dir, exist_ok=True)

    # 获取所有json算例文件
    instance_files = [f for f in os.listdir(instances_dir) if f.endswith('.json')]

    # 定义排序函数，从小规模到大规模
    def instance_sort_key(filename):
        # 从文件名中提取节点数量信息
        match = re.search(r'2LMVRPCD_(\d+)_', filename)
        if match:
            return int(match.group(1))  # 返回节点数作为排序键
        # 对于老式命名（S/M/L），使用映射转换为数字
        elif "2LMVRPCD_S_" in filename:
            return 10  # S代表10节点
        elif "2LMVRPCD_M_" in filename:
            return 20  # M代表20节点
        elif "2LMVRPCD_L_" in filename:
            return 30  # L代表30节点
        else:
            return 999  # 其他情况放到最后处理

    # 按照规模从小到大排序实例文件
    instance_files.sort(key=instance_sort_key)

    # 打印排序后的处理顺序
    print("处理算例顺序:")
    for i, filename in enumerate(instance_files):
        print(f"{i + 1}. {filename}")

    # 处理结果统计
    results_summary = {
        "total_instances": len(instance_files),
        "solved": 0,
        "failed": 0,
        "skipped": 0,
        "instance_details": []
    }

    print(f"\n找到 {len(instance_files)} 个算例文件，将按照规模从小到大顺序处理")

    # 遍历处理每个算例
    for instance_file in instance_files:
        instance_name = os.path.splitext(instance_file)[0]
        solution_file = f"{instance_name}_solution.json"

        full_instance_path = os.path.join(instances_dir, instance_file)
        full_solution_path = os.path.join(solutions_dir, solution_file)

        # 检查是否已存在解决方案（可选，取消注释以跳过已处理的算例）
        if os.path.exists(full_solution_path):
            print(f"解决方案已存在：{instance_name}，跳过...")
            results_summary["skipped"] += 1
            results_summary["instance_details"].append({
                "instance": instance_name,
                "status": "skipped",
                "time": 0
            })
            continue

        print(f"\n{'=' * 80}")
        print(f"正在处理算例: {instance_name}")
        # 提取并打印当前算例的节点规模
        scale_match = re.search(r'2LMVRPCD_(\d+|[SML])_', instance_file)
        if scale_match:
            scale = scale_match.group(1)
            if scale == 'S':
                scale = "10节点"
            elif scale == 'M':
                scale = "20节点"
            elif scale == 'L':
                scale = "30节点"
            else:
                scale = f"{scale}节点"
            print(f"算例规模: {scale}")
        print(f"{'=' * 80}")

        try:
            # 记录求解开始时间
            start_time = time.time()

            # 求解模型
            solution = solve_model(full_instance_path)

            # 计算求解时间
            solve_time = time.time() - start_time

            # 保存求解方案
            with open(full_solution_path, 'w') as f:
                json.dump(solution, f, indent=2)

            print(f"解决方案已保存至: {full_solution_path}")
            print(f"求解用时: {solve_time:.2f} 秒")

            # 更新统计信息
            results_summary["solved"] += 1
            results_summary["instance_details"].append({
                "instance": instance_name,
                "status": "solved",
                "time": solve_time,
                "obj_value": solution.get("objective_value", "unknown"),
                "gap": solution.get("gap", "unknown")
            })

        except Exception as e:
            # 处理求解过程中的错误
            print(f"求解 {instance_name} 时出错: {str(e)}")
            results_summary["failed"] += 1
            results_summary["instance_details"].append({
                "instance": instance_name,
                "status": "failed",
                "error": str(e)
            })

    # 保存总体求解结果
    with open(os.path.join(solutions_dir, "results_summary.json"), 'w') as f:
        json.dump(results_summary, f, indent=2)

    # 打印求解完成统计
    print(f"\n{'=' * 80}")
    print(f"批处理完成!")
    print(f"总算例数: {results_summary['total_instances']}")
    print(f"成功求解: {results_summary['solved']}")
    print(f"求解失败: {results_summary['failed']}")
    print(f"已跳过: {results_summary['skipped']}")
    print(f"{'=' * 80}")

    # Use a custom encoder to handle potential numpy types if they creep in
    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                                np.int16, np.int32, np.int64, np.uint8,
                                np.uint16, np.uint32, np.uint64)):
                return int(obj)
            elif isinstance(obj, (np.float_, np.float16, np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.ndarray,)):
                return obj.tolist()
            # Add handling for Gurobi status if needed, though it's converted to int/str
            return json.JSONEncoder.default(self, obj)

    try:
        with open(solution_file, "w") as f:
            json.dump(solution, f, indent=2, cls=NpEncoder)
    except Exception as e:
        print(f"Error saving solution to JSON: {e}")
        # Fallback: Print to console if saving fails
        import pprint
        pprint.pprint(solution)

    # At the end after solving
    print("-" * 30)
    print(f"Status Code: {solution.get('status_code', 'N/A')}")
    print(f"Status Message: {solution.get('status_message', 'N/A')}")

    if solution.get('status_code') in [GRB.Status.OPTIMAL, GRB.Status.SUBOPTIMAL, GRB.Status.TIME_LIMIT,
                                       GRB.Status.SOLUTION_LIMIT]:
        print(f"Objective value: {solution.get('objective_value', 'N/A')}")
        print(f"Runtime: {solution.get('runtime', 'N/A'):.2f} seconds")
        print(f"MIP gap: {solution.get('gap', 'N/A')}")
        print(f"Costs: {solution.get('costs', {})}")

        # Add count information to better diagnose route issues
        print(f"\nPickup Routes: {len(solution.get('pickup_routes', []))}")
        for r in solution.get('pickup_routes', []):
            print(f"  Vehicle {r['vehicle']}: {r['route']}")
            # Check if route returns to a dock
            last_node = r['route'][-1][1] if r['route'] else None
            # if last_node not in D:
            #     print(f"    WARNING: Route doesn't return to a dock! Last node: {last_node}")

        print(f"\nDelivery Routes: {len(solution.get('delivery_routes', []))}")
        for r in solution.get('delivery_routes', []):
            print(f"  Vehicle {r['vehicle']}: {r['route']}")
            # Check if route returns to a dock
            last_node = r['route'][-1][1] if r['route'] else None
            # if last_node not in D:
            #     print(f"    WARNING: Route doesn't return to a dock! Last node: {last_node}")


