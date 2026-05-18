import copy
import math
import random

from simulator import Server, VM, PENALTY


def random_placement(
    servers: list[Server],
    vms: list[VM],
    seed: int | None = None,
) -> dict[int, int]:
    """Randomly assign each VM to any server that currently has enough capacity.
    VMs are processed in a random order. Falls back to the least-loaded server
    if no feasible slot exists (rare given the problem dimensions).
    """
    rng = random.Random(seed)
    placement: dict[int, int] = {}
    cpu_load = {s.server_id: 0.0 for s in servers}
    mem_load = {s.server_id: 0.0 for s in servers}

    shuffled = list(vms)
    rng.shuffle(shuffled)

    for vm in shuffled:
        feasible = [
            s for s in servers
            if cpu_load[s.server_id] + vm.cpu <= s.CPU_CAP
            and mem_load[s.server_id] + vm.memory <= s.MEM_CAP
        ]
        chosen = rng.choice(feasible) if feasible else max(
            servers, key=lambda s: s.CPU_CAP - cpu_load[s.server_id]
        )
        placement[vm.vm_id] = chosen.server_id
        cpu_load[chosen.server_id] += vm.cpu
        mem_load[chosen.server_id] += vm.memory

    return placement


def _server_cost(cpu_used: float, mem_used: float, server: Server) -> float:
    """Power + capacity violation penalty for a single server."""
    cost = 0.0
    if cpu_used > 0 or mem_used > 0:
        cost += server.power_at(cpu_used)
    cost += PENALTY * max(0.0, cpu_used - server.CPU_CAP)
    cost += PENALTY * max(0.0, mem_used - server.MEM_CAP)
    return cost


def simulated_annealing(
    servers: list[Server],
    vms: list[VM],
    initial_placement: dict[int, int],
    T_init: float = 500.0,
    T_min: float = 0.01,
    cooling: float = 0.999,
    max_iter: int = 10_000,
    seed: int | None = None,
) -> tuple[dict[int, int], list[float]]:
    rng = random.Random(seed)
    current = copy.copy(initial_placement)
    server_map = {s.server_id: s for s in servers}

    cpu_load = {s.server_id: 0.0 for s in servers}
    mem_load = {s.server_id: 0.0 for s in servers}
    for vm_id, srv_id in current.items():
        cpu_load[srv_id] += vms[vm_id].cpu
        mem_load[srv_id] += vms[vm_id].memory

    obj = sum(
        _server_cost(cpu_load[s.server_id], mem_load[s.server_id], s)
        for s in servers
    )

    best = copy.copy(current)
    best_obj = obj
    history: list[float] = [obj]

    vm_ids = [vm.vm_id for vm in vms]
    srv_ids = [s.server_id for s in servers]
    T = T_init

    for _ in range(max_iter):
        vm_id = rng.choice(vm_ids)
        old_srv_id = current[vm_id]
        vm = vms[vm_id]

        # Prefer feasible moves: pick from servers that can fit this VM.
        # Fall back to any server so SA can still escape local optima.
        feasible_targets = [
            sid for sid in srv_ids
            if sid != old_srv_id
            and cpu_load[sid] + vm.cpu <= server_map[sid].CPU_CAP
            and mem_load[sid] + vm.memory <= server_map[sid].MEM_CAP
        ]
        candidates = feasible_targets if feasible_targets else [
            sid for sid in srv_ids if sid != old_srv_id
        ]
        new_srv_id = rng.choice(candidates)

        if new_srv_id == old_srv_id:
            history.append(obj)
            T = max(T * cooling, T_min)
            continue

        old_s = server_map[old_srv_id]
        new_s = server_map[new_srv_id]

        old_contrib = (
            _server_cost(cpu_load[old_srv_id], mem_load[old_srv_id], old_s)
            + _server_cost(cpu_load[new_srv_id], mem_load[new_srv_id], new_s)
        )
        new_cpu_old = cpu_load[old_srv_id] - vm.cpu
        new_mem_old = mem_load[old_srv_id] - vm.memory
        new_cpu_new = cpu_load[new_srv_id] + vm.cpu
        new_mem_new = mem_load[new_srv_id] + vm.memory
        new_contrib = (
            _server_cost(new_cpu_old, new_mem_old, old_s)
            + _server_cost(new_cpu_new, new_mem_new, new_s)
        )
        delta = new_contrib - old_contrib

        if delta < 0 or rng.random() < math.exp(-delta / T):
            current[vm_id] = new_srv_id
            cpu_load[old_srv_id] = new_cpu_old
            mem_load[old_srv_id] = new_mem_old
            cpu_load[new_srv_id] = new_cpu_new
            mem_load[new_srv_id] = new_mem_new
            obj += delta
            if obj < best_obj:
                best = copy.copy(current)
                best_obj = obj

        history.append(obj)
        T = max(T * cooling, T_min)

    return best, history
