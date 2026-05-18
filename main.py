import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulator import generate_problem, compute_stats
from placement import random_placement, simulated_annealing

SEED = 1
N_SERVERS = 10
N_VMS = 20


def print_table(results: dict) -> None:
    header = (
        f"{'Method':<22} {'Active Servers':>14} "
        f"{'Total Power (W)':>16} {'Avg CPU Util':>13} {'Feasible':>9}"
    )
    print(header)
    print("-" * len(header))
    for name, stats in results.items():
        print(
            f"{name:<22} {stats['active_servers']:>14} "
            f"{stats['total_power']:>16.1f} "
            f"{stats['avg_cpu_util']:>13.2%} "
            f"{'Yes' if stats['feasible'] else 'No':>9}"
        )


def save_plot(history: list[float], path: str = "convergence.png") -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history, linewidth=0.8, color="steelblue")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Objective Value (W)")
    ax.set_title("Simulated Annealing Convergence")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"Convergence plot saved to {path}")


def main():
    servers, vms = generate_problem(N_SERVERS, N_VMS, seed=SEED)

    rand_placement = random_placement(servers, vms, seed=SEED)
    rand_stats = compute_stats(rand_placement, servers, vms)

    sa_placement, sa_history = simulated_annealing(
        servers, vms,
        initial_placement=rand_placement,
        T_init=500.0,
        cooling=0.999,
        max_iter=50_000,
        seed=SEED,
    )
    sa_stats = compute_stats(sa_placement, servers, vms)

    results = {
        "Random Assignment": rand_stats,
        "Simulated Annealing": sa_stats,
    }
    print_table(results)
    save_plot(sa_history)


if __name__ == "__main__":
    main()
