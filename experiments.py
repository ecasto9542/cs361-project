import csv
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulator import generate_problem, compute_stats, compute_objective
from placement import (
    random_placement,
    simulated_annealing,
    genetic_algorithm,
    particle_swarm_optimization,
)

PROBLEM_SIZES = [(10, 20), (20, 40), (30, 60)]
SEEDS = list(range(1, 6))

SA_KWARGS = dict(T_init=500.0, cooling=0.999, max_iter=50_000)

METHODS = [
    "Random Assignment",
    "Simulated Annealing",
    "Genetic Algorithm",
    "Particle Swarm Optim.",
]
METHOD_COLORS = {
    "Random Assignment":     "gray",
    "Simulated Annealing":   "steelblue",
    "Genetic Algorithm":     "darkorange",
    "Particle Swarm Optim.": "seagreen",
}
METHOD_LINESTYLES = {
    "Random Assignment":     "-",
    "Simulated Annealing":   "--",
    "Genetic Algorithm":     "-.",
    "Particle Swarm Optim.": ":",
}
OPTIMIZERS = ["Simulated Annealing", "Genetic Algorithm", "Particle Swarm Optim."]

RAW_FIELDS = [
    "n_servers", "n_vms", "seed", "method",
    "active_servers", "total_power", "avg_cpu_util",
    "feasible", "runtime_seconds", "final_objective",
]
SUMMARY_FIELDS = [
    "n_vms", "method",
    "mean_total_power", "mean_active_servers", "mean_avg_cpu_util",
    "feasible_count", "mean_runtime_seconds",
]


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiments() -> list[dict]:
    rows = []
    total = len(PROBLEM_SIZES) * len(SEEDS)
    done = 0

    for n_servers, n_vms in PROBLEM_SIZES:
        for seed in SEEDS:
            done += 1
            print(f"[{done}/{total}] {n_servers} servers, {n_vms} VMs, seed={seed}")
            servers, vms = generate_problem(n_servers, n_vms, seed=seed, workload_type="mixed")

            t0 = time.perf_counter()
            rand_p = random_placement(servers, vms, seed=seed)
            rows.append(_record(n_servers, n_vms, seed, "Random Assignment",
                                rand_p, servers, vms, time.perf_counter() - t0))

            t0 = time.perf_counter()
            sa_p, _ = simulated_annealing(servers, vms, rand_p, seed=seed, **SA_KWARGS)
            rows.append(_record(n_servers, n_vms, seed, "Simulated Annealing",
                                sa_p, servers, vms, time.perf_counter() - t0))

            t0 = time.perf_counter()
            ga_p, _ = genetic_algorithm(servers, vms, seed=seed)
            rows.append(_record(n_servers, n_vms, seed, "Genetic Algorithm",
                                ga_p, servers, vms, time.perf_counter() - t0))

            t0 = time.perf_counter()
            pso_p, _ = particle_swarm_optimization(servers, vms, seed=seed)
            rows.append(_record(n_servers, n_vms, seed, "Particle Swarm Optim.",
                                pso_p, servers, vms, time.perf_counter() - t0))

    return rows


def _record(n_servers, n_vms, seed, method, placement, servers, vms, runtime) -> dict:
    stats = compute_stats(placement, servers, vms)
    return {
        "n_servers":       n_servers,
        "n_vms":           n_vms,
        "seed":            seed,
        "method":          method,
        "active_servers":  stats["active_servers"],
        "total_power":     stats["total_power"],
        "avg_cpu_util":    stats["avg_cpu_util"],
        "feasible":        stats["feasible"],
        "runtime_seconds": runtime,
        "final_objective": compute_objective(placement, servers, vms),
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def compute_summary(rows: list[dict]) -> list[dict]:
    groups: dict = defaultdict(list)
    for row in rows:
        groups[(row["n_vms"], row["method"])].append(row)

    summary = []
    for n_vms, method in sorted(groups):
        g = groups[(n_vms, method)]
        n = len(g)
        summary.append({
            "n_vms":                n_vms,
            "method":               method,
            "mean_total_power":     sum(r["total_power"] for r in g) / n,
            "mean_active_servers":  sum(r["active_servers"] for r in g) / n,
            "mean_avg_cpu_util":    sum(r["avg_cpu_util"] for r in g) / n,
            "feasible_count":       sum(1 for r in g if r["feasible"]),
            "mean_runtime_seconds": sum(r["runtime_seconds"] for r in g) / n,
        })
    return summary


# ---------------------------------------------------------------------------
# CSV output
# ---------------------------------------------------------------------------

def save_results_csv(rows: list[dict], path: str = "results.csv") -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Raw results saved to {path}")


def save_summary_csv(summary: list[dict], path: str = "summary.csv") -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    print(f"Summary saved to {path}")


# ---------------------------------------------------------------------------
# Console table
# ---------------------------------------------------------------------------

def print_summary_table(summary: list[dict]) -> None:
    header = (
        f"{'n_vms':>6}  {'Method':<24} "
        f"{'Mean Power(W)':>13} {'Mean Active':>12} "
        f"{'Mean CPU Util':>13} {'Feasible':>9} {'Mean Runtime(s)':>16}"
    )
    print()
    print(header)
    print("-" * len(header))
    prev_nvms = None
    for row in summary:
        if prev_nvms is not None and row["n_vms"] != prev_nvms:
            print()
        prev_nvms = row["n_vms"]
        print(
            f"{row['n_vms']:>6}  {row['method']:<24} "
            f"{row['mean_total_power']:>13.1f} "
            f"{row['mean_active_servers']:>12.1f} "
            f"{row['mean_avg_cpu_util']:>13.2%} "
            f"{row['feasible_count']:>9} "
            f"{row['mean_runtime_seconds']:>16.3f}"
        )
    print()


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def _series_by_method(summary: list[dict], key: str) -> tuple[list[int], dict]:
    """Return sorted n_vms values and a {method: [values]} dict."""
    n_vms_vals = sorted({r["n_vms"] for r in summary})
    by_method: dict[str, list] = {}
    for method in METHODS:
        by_method[method] = [
            next(r[key] for r in summary if r["n_vms"] == nv and r["method"] == method)
            for nv in n_vms_vals
        ]
    return n_vms_vals, by_method


def _lookup(summary: list[dict], n_vms: int, method: str, key: str) -> float:
    return next(r[key] for r in summary if r["n_vms"] == n_vms and r["method"] == method)


def save_power_reduction_plot(summary: list[dict], path: str = "power_reduction_vs_vms.png") -> None:
    n_vms_vals = sorted({r["n_vms"] for r in summary})
    fig, ax = plt.subplots(figsize=(8, 4))
    for method in OPTIMIZERS:
        reductions = [
            (_lookup(summary, nv, "Random Assignment", "mean_total_power")
             - _lookup(summary, nv, method, "mean_total_power"))
            / _lookup(summary, nv, "Random Assignment", "mean_total_power") * 100
            for nv in n_vms_vals
        ]
        ax.plot(n_vms_vals, reductions, marker="o",
                label=method, color=METHOD_COLORS[method], linestyle=METHOD_LINESTYLES[method])
    ax.set_xlabel("Number of VMs")
    ax.set_ylabel("Power Reduction vs. Random (%)")
    ax.set_xticks(n_vms_vals)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Power reduction plot saved to {path}")


def save_active_server_savings_plot(summary: list[dict], path: str = "active_server_savings_vs_vms.png") -> None:
    n_vms_vals = sorted({r["n_vms"] for r in summary})
    fig, ax = plt.subplots(figsize=(8, 4))
    for method in OPTIMIZERS:
        savings = [
            _lookup(summary, nv, "Random Assignment", "mean_active_servers")
            - _lookup(summary, nv, method, "mean_active_servers")
            for nv in n_vms_vals
        ]
        ax.plot(n_vms_vals, savings, marker="o",
                label=method, color=METHOD_COLORS[method], linestyle=METHOD_LINESTYLES[method])
    ax.set_xlabel("Number of VMs")
    ax.set_ylabel("Active Servers Saved vs. Random")
    ax.set_xticks(n_vms_vals)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Active server savings plot saved to {path}")



def save_utilization_heatmap(path: str = "utilization_heatmap.png") -> None:
    """Heatmap of per-server CPU utilization for each method on one instance."""
    servers, vms = generate_problem(20, 40, seed=1, workload_type="mixed")
    rand_p = random_placement(servers, vms, seed=1)
    sa_p,  _ = simulated_annealing(servers, vms, rand_p, seed=1, **SA_KWARGS)
    ga_p,  _ = genetic_algorithm(servers, vms, seed=1)
    pso_p, _ = particle_swarm_optimization(servers, vms, seed=1)

    runs = [
        ("Random Assignment",     rand_p),
        ("Simulated Annealing",   sa_p),
        ("Genetic Algorithm",     ga_p),
        ("Particle Swarm Optim.", pso_p),
    ]

    # Build utilization matrix: rows = methods, columns = servers
    matrix = []
    for _, placement in runs:
        cpu_load = {s.server_id: 0.0 for s in servers}
        for vm_id, srv_id in placement.items():
            cpu_load[srv_id] += vms[vm_id].cpu
        matrix.append([cpu_load[s.server_id] / s.CPU_CAP for s in servers])

    cmap = plt.cm.YlOrRd.copy()
    cmap.set_under("lightgray")  # inactive servers (0%) shown as gray

    fig, ax = plt.subplots(figsize=(13, 2.8))
    im = ax.imshow(matrix, cmap=cmap, vmin=0.001, vmax=1.0, aspect="auto")

    cbar = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.02)
    cbar.set_label("CPU Utilization")
    cbar.set_ticks([0.25, 0.5, 0.75, 1.0])
    cbar.set_ticklabels(["25%", "50%", "75%", "100%"])

    ax.set_xticks(range(len(servers)))
    ax.set_xticklabels(range(len(servers)), fontsize=8)
    ax.set_yticks(range(len(runs)))
    ax.set_yticklabels([name for name, _ in runs])
    ax.set_xlabel("Server ID")
    ax.set_title(
        "Server CPU Utilization by Method  (20 servers, 40 VMs, seed=1)"
        "  —  gray = inactive"
    )

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Utilization heatmap saved to {path}")


def save_convergence_plot(path: str = "convergence.png") -> None:
    """Run the representative instance (30 servers, 60 VMs, seed=1) and plot histories."""
    print("Running convergence instance (30 servers, 60 VMs, seed=1)...")
    servers, vms = generate_problem(30, 60, seed=1, workload_type="mixed")
    rand_p = random_placement(servers, vms, seed=1)

    _, sa_history  = simulated_annealing(servers, vms, rand_p, seed=1, **SA_KWARGS)
    _, ga_history  = genetic_algorithm(servers, vms, seed=1)
    _, pso_history = particle_swarm_optimization(servers, vms, seed=1)

    def norm_x(history: list[float]) -> list[float]:
        n = len(history) - 1
        return [i / n for i in range(len(history))]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(norm_x(sa_history),  sa_history,  label="Simulated Annealing",     color="steelblue",  linewidth=1.0, linestyle="--")
    ax.plot(norm_x(ga_history),  ga_history,  label="Genetic Algorithm",        color="darkorange", linewidth=1.0, linestyle="-.")
    ax.plot(norm_x(pso_history), pso_history, label="Particle Swarm Optim.",    color="seagreen",   linewidth=1.0, linestyle=":")
    ax.set_xlabel("Fraction of Optimization Budget")
    ax.set_ylabel("Best Objective Value (W)")
    ax.set_title("Convergence: SA vs GA vs PSO  (30 servers, 60 VMs, seed=1)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Convergence plot saved to {path}")


# ---------------------------------------------------------------------------
# Workload sensitivity experiment
# ---------------------------------------------------------------------------

WORKLOAD_TYPES = ["mixed", "balanced", "cpu_heavy", "memory_heavy"]
WORKLOAD_N_SERVERS = 20
WORKLOAD_N_VMS = 40

WORKLOAD_RAW_FIELDS = [
    "workload_type", "seed", "method",
    "active_servers", "total_power", "avg_cpu_util",
    "feasible", "runtime_seconds", "final_objective",
]
WORKLOAD_SUMMARY_FIELDS = [
    "workload_type", "method",
    "mean_total_power", "mean_active_servers", "mean_avg_cpu_util",
    "feasible_count", "mean_runtime_seconds",
]


def run_workload_sensitivity() -> list[dict]:
    rows = []
    total = len(WORKLOAD_TYPES) * len(SEEDS)
    done = 0

    for workload_type in WORKLOAD_TYPES:
        for seed in SEEDS:
            done += 1
            print(f"[{done}/{total}] workload={workload_type}, seed={seed}")
            servers, vms = generate_problem(
                WORKLOAD_N_SERVERS, WORKLOAD_N_VMS,
                seed=seed, workload_type=workload_type,
            )

            t0 = time.perf_counter()
            rand_p = random_placement(servers, vms, seed=seed)
            rows.append(_workload_record(workload_type, seed, "Random Assignment",
                                         rand_p, servers, vms, time.perf_counter() - t0))

            t0 = time.perf_counter()
            sa_p, _ = simulated_annealing(servers, vms, rand_p, seed=seed, **SA_KWARGS)
            rows.append(_workload_record(workload_type, seed, "Simulated Annealing",
                                         sa_p, servers, vms, time.perf_counter() - t0))

            t0 = time.perf_counter()
            ga_p, _ = genetic_algorithm(servers, vms, seed=seed)
            rows.append(_workload_record(workload_type, seed, "Genetic Algorithm",
                                         ga_p, servers, vms, time.perf_counter() - t0))

            t0 = time.perf_counter()
            pso_p, _ = particle_swarm_optimization(servers, vms, seed=seed)
            rows.append(_workload_record(workload_type, seed, "Particle Swarm Optim.",
                                         pso_p, servers, vms, time.perf_counter() - t0))

    return rows


def _workload_record(workload_type, seed, method, placement, servers, vms, runtime) -> dict:
    stats = compute_stats(placement, servers, vms)
    return {
        "workload_type":   workload_type,
        "seed":            seed,
        "method":          method,
        "active_servers":  stats["active_servers"],
        "total_power":     stats["total_power"],
        "avg_cpu_util":    stats["avg_cpu_util"],
        "feasible":        stats["feasible"],
        "runtime_seconds": runtime,
        "final_objective": compute_objective(placement, servers, vms),
    }


def compute_workload_summary(rows: list[dict]) -> list[dict]:
    groups: dict = defaultdict(list)
    for row in rows:
        groups[(row["workload_type"], row["method"])].append(row)

    summary = []
    for workload_type in WORKLOAD_TYPES:
        for method in METHODS:
            g = groups[(workload_type, method)]
            n = len(g)
            summary.append({
                "workload_type":        workload_type,
                "method":               method,
                "mean_total_power":     sum(r["total_power"] for r in g) / n,
                "mean_active_servers":  sum(r["active_servers"] for r in g) / n,
                "mean_avg_cpu_util":    sum(r["avg_cpu_util"] for r in g) / n,
                "feasible_count":       sum(1 for r in g if r["feasible"]),
                "mean_runtime_seconds": sum(r["runtime_seconds"] for r in g) / n,
            })
    return summary


def save_workload_results_csv(rows: list[dict], path: str = "workload_results.csv") -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=WORKLOAD_RAW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Workload raw results saved to {path}")


def save_workload_summary_csv(summary: list[dict], path: str = "workload_summary.csv") -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=WORKLOAD_SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerows(summary)
    print(f"Workload summary saved to {path}")


def print_workload_summary_table(summary: list[dict]) -> None:
    header = (
        f"{'Workload':<14} {'Method':<24} "
        f"{'Mean Power(W)':>13} {'Mean Active':>12} "
        f"{'Mean CPU Util':>13} {'Feasible':>9} {'Mean Runtime(s)':>16}"
    )
    print()
    print(header)
    print("-" * len(header))
    prev_wl = None
    for row in summary:
        if prev_wl is not None and row["workload_type"] != prev_wl:
            print()
        prev_wl = row["workload_type"]
        print(
            f"{row['workload_type']:<14} {row['method']:<24} "
            f"{row['mean_total_power']:>13.1f} "
            f"{row['mean_active_servers']:>12.1f} "
            f"{row['mean_avg_cpu_util']:>13.2%} "
            f"{row['feasible_count']:>9} "
            f"{row['mean_runtime_seconds']:>16.3f}"
        )
    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    rows = run_experiments()
    summary = compute_summary(rows)

    save_results_csv(rows)
    save_summary_csv(summary)
    print_summary_table(summary)
    save_power_reduction_plot(summary)
    save_active_server_savings_plot(summary)
    save_utilization_heatmap()
    save_convergence_plot()

    print("\n--- Workload Sensitivity Experiment ---")
    wl_rows = run_workload_sensitivity()
    wl_summary = compute_workload_summary(wl_rows)

    save_workload_results_csv(wl_rows)
    save_workload_summary_csv(wl_summary)
    print_workload_summary_table(wl_summary)


if __name__ == "__main__":
    main()
