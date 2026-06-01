import copy
import math
import random

from simulator import Server, VM, PENALTY, compute_objective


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


def genetic_algorithm(
    servers: list[Server],
    vms: list[VM],
    population_size: int = 50,
    generations: int = 300,
    mutation_rate: float = 0.05,
    elite_size: int = 2,
    seed: int | None = None,
) -> tuple[dict[int, int], list[float]]:
    rng = random.Random(seed)
    srv_ids = [s.server_id for s in servers]
    server_map = {s.server_id: s for s in servers}
    n_vms = len(vms)

    def chrom_to_placement(chrom: list[int]) -> dict[int, int]:
        return {vms[i].vm_id: chrom[i] for i in range(n_vms)}

    def fitness(chrom: list[int]) -> float:
        return compute_objective(chrom_to_placement(chrom), servers, vms)

    def make_random_chrom() -> list[int]:
        p = random_placement(servers, vms, seed=rng.randint(0, 2**31))
        return [p[vm.vm_id] for vm in vms]

    def tournament_select(pop_fitnesses: list[float], k: int = 3) -> int:
        candidates = rng.sample(range(len(pop_fitnesses)), k)
        return min(candidates, key=lambda i: pop_fitnesses[i])

    def crossover(a: list[int], b: list[int]) -> list[int]:
        return [a[i] if rng.random() < 0.5 else b[i] for i in range(n_vms)]

    def mutate(chrom: list[int]) -> list[int]:
        # Build running loads so feasibility checks stay accurate as VMs are mutated.
        cpu_load = {s.server_id: 0.0 for s in servers}
        mem_load = {s.server_id: 0.0 for s in servers}
        for i, sid in enumerate(chrom):
            cpu_load[sid] += vms[i].cpu
            mem_load[sid] += vms[i].memory

        result = chrom[:]
        for i in range(n_vms):
            if rng.random() < mutation_rate:
                old_sid = result[i]
                vm = vms[i]
                cpu_load[old_sid] -= vm.cpu
                mem_load[old_sid] -= vm.memory
                feasible = [
                    sid for sid in srv_ids
                    if cpu_load[sid] + vm.cpu <= server_map[sid].CPU_CAP
                    and mem_load[sid] + vm.memory <= server_map[sid].MEM_CAP
                ]
                new_sid = rng.choice(feasible) if feasible else rng.choice(srv_ids)
                result[i] = new_sid
                cpu_load[new_sid] += vm.cpu
                mem_load[new_sid] += vm.memory
        return result

    population = [make_random_chrom() for _ in range(population_size)]
    pop_fitnesses = [fitness(c) for c in population]

    best_idx = pop_fitnesses.index(min(pop_fitnesses))
    best_chrom = population[best_idx][:]
    best_obj = pop_fitnesses[best_idx]
    history: list[float] = [best_obj]

    for _ in range(generations):
        sorted_idx = sorted(range(population_size), key=lambda i: pop_fitnesses[i])
        next_pop = [population[i][:] for i in sorted_idx[:elite_size]]

        while len(next_pop) < population_size:
            child = crossover(
                population[tournament_select(pop_fitnesses)],
                population[tournament_select(pop_fitnesses)],
            )
            next_pop.append(mutate(child))

        population = next_pop
        pop_fitnesses = [fitness(c) for c in population]

        gen_best = min(range(population_size), key=lambda i: pop_fitnesses[i])
        if pop_fitnesses[gen_best] < best_obj:
            best_obj = pop_fitnesses[gen_best]
            best_chrom = population[gen_best][:]
        history.append(best_obj)

    return chrom_to_placement(best_chrom), history


def particle_swarm_optimization(
    servers: list[Server],
    vms: list[VM],
    swarm_size: int = 80,
    iterations: int = 1000,
    inertia: float = 0.3,
    cognitive: float = 0.35,
    social: float = 0.35,
    mutation_rate: float = 0.10,
    seed: int | None = None,
) -> tuple[dict[int, int], list[float]]:
    rng = random.Random(seed)
    srv_ids = [s.server_id for s in servers]
    server_map = {s.server_id: s for s in servers}
    n_vms = len(vms)

    def pos_to_placement(pos: list[int]) -> dict[int, int]:
        return {vms[i].vm_id: pos[i] for i in range(n_vms)}

    def fitness(pos: list[int]) -> float:
        return compute_objective(pos_to_placement(pos), servers, vms)

    def make_particle() -> list[int]:
        p = random_placement(servers, vms, seed=rng.randint(0, 2**31))
        return [p[vm.vm_id] for vm in vms]

    def update_particle(pos: list[int], pb: list[int], gb: list[int]) -> list[int]:
        # Build running loads so the mutation branch can check feasibility accurately.
        cpu_load = {s.server_id: 0.0 for s in servers}
        mem_load = {s.server_id: 0.0 for s in servers}
        for i, sid in enumerate(pos):
            cpu_load[sid] += vms[i].cpu
            mem_load[sid] += vms[i].memory

        # Normalize cognitive/social/mutation so they always sum to 1 when active.
        total = cognitive + social + mutation_rate
        c_thresh = cognitive / total
        cs_thresh = (cognitive + social) / total

        new_pos = pos[:]
        for i in range(n_vms):
            if rng.random() < inertia:
                continue  # keep current assignment

            old_sid = new_pos[i]
            vm = vms[i]
            r = rng.random()

            if r < c_thresh:
                new_sid = pb[i]
            elif r < cs_thresh:
                new_sid = gb[i]
            else:
                # Temporarily remove this VM to get accurate remaining capacity.
                cpu_load[old_sid] -= vm.cpu
                mem_load[old_sid] -= vm.memory
                feasible = [
                    sid for sid in srv_ids
                    if cpu_load[sid] + vm.cpu <= server_map[sid].CPU_CAP
                    and mem_load[sid] + vm.memory <= server_map[sid].MEM_CAP
                ]
                new_sid = rng.choice(feasible) if feasible else rng.choice(srv_ids)
                cpu_load[old_sid] += vm.cpu
                mem_load[old_sid] += vm.memory

            if new_sid != old_sid:
                cpu_load[old_sid] -= vm.cpu
                mem_load[old_sid] -= vm.memory
                cpu_load[new_sid] += vm.cpu
                mem_load[new_sid] += vm.memory
                new_pos[i] = new_sid

        return new_pos

    # Initialize swarm
    positions = [make_particle() for _ in range(swarm_size)]
    pbest = [p[:] for p in positions]
    pbest_fit = [fitness(p) for p in pbest]

    gbest_idx = pbest_fit.index(min(pbest_fit))
    gbest = pbest[gbest_idx][:]
    gbest_fit = pbest_fit[gbest_idx]
    history: list[float] = [gbest_fit]

    for _ in range(iterations):
        for p_idx in range(swarm_size):
            new_pos = update_particle(positions[p_idx], pbest[p_idx], gbest)
            positions[p_idx] = new_pos
            fit = fitness(new_pos)
            if fit < pbest_fit[p_idx]:
                pbest[p_idx] = new_pos[:]
                pbest_fit[p_idx] = fit
                if fit < gbest_fit:
                    gbest = new_pos[:]
                    gbest_fit = fit

        history.append(gbest_fit)

    return pos_to_placement(gbest), history
