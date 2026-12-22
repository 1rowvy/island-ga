from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path("results")
PLOTS = Path("plots")

PLOTS.mkdir(exist_ok=True)

df = pd.read_csv(RESULTS / "experiments.csv")

plt.rcParams.update({
    "figure.figsize": (12, 6.75),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 17,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "axes.grid": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "legend.frameon": False,
    "lines.linewidth": 2,
})

COLORS = [
    "#2563EB",
    "#DC2626",
    "#059669",
    "#9333EA",
    "#EA580C",
    "#0891B2",
]


def load_statistics(row):
    filename = (
        f"pop{int(row.population_size)}"
        f"_gen{int(row.gen_size)}"
        f"_dt{int(row.dt)}"
        f"_frac{int(row.fraction)}"
        f"_seed{int(row.seed)}.csv"
    )

    return pd.read_csv(RESULTS / filename)


def save_plot(fig, filename):
    fig.tight_layout()
    fig.savefig(PLOTS / filename, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {filename}")


def plot_convergence(data, parameter, label, title,
                     metric, filename, normalize=False):
    fig, ax = plt.subplots()

    data = data.sort_values(parameter)

    for i, row in enumerate(data.itertuples()):
        stats = load_statistics(row)

        values = stats[metric]

        if normalize:
            values = values / row.gen_size

        value = int(getattr(row, parameter))

        ax.plot(
            stats["generation"],
            values,
            color=COLORS[i % len(COLORS)],
            label=f"{label} = {value}"
        )

    ax.set_yscale("log")
    ax.set_xlabel("Номер поколения")

    if normalize:
        ax.set_ylabel("Нормализованное значение функции f(x)/n")
    else:
        ax.set_ylabel("Значение целевой функции")

    ax.set_title(title, pad=18)
    ax.legend()

    save_plot(fig, filename)


def plot_time(data, parameter, xlabel, title, filename):
    fig, ax = plt.subplots()

    data = data.sort_values(parameter)

    x = data[parameter].astype(int).astype(str)
    y = data["time"]

    bars = ax.bar(
        x,
        y,
        color="#2563EB",
        width=0.6
    )

    ax.bar_label(
        bars,
        fmt="%.2f",
        padding=5,
        fontsize=11
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Время выполнения, с")
    ax.set_title(title, pad=18)

    ax.set_ylim(0, y.max() * 1.15)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)

    save_plot(fig, filename)

population = df[
    (df.gen_size == 1000)
    & (df.dt == 100)
    & (df.fraction == 4)
]

genome = df[
    (df.population_size == 4096)
    & (df.dt == 100)
    & (df.fraction == 4)
]

migration_dt = df[
    (df.population_size == 4096)
    & (df.gen_size == 1000)
    & (df.fraction == 4)
]

migration_fraction = df[
    (df.population_size == 4096)
    & (df.gen_size == 1000)
    & (df.dt == 100)
]

experiments = [
    (
        population,
        "population_size",
        "Size",
        "Размер популяции",
        "размера популяции",
        "population",
        False
    ),
    (
        genome,
        "gen_size",
        "n",
        "Длина генома",
        "длины генома",
        "genome",
        True
    ),
    (
        migration_dt,
        "dt",
        "DT",
        "Интервал миграции, поколений",
        "интервала миграции",
        "dt",
        False
    ),
    (
        migration_fraction,
        "fraction",
        "Fraction",
        "Параметр FRACTION",
        "параметра FRACTION",
        "fraction",
        False
    ),
]

for data, param, label, xlabel, description, name, norm in experiments:
    plot_convergence(
        data,
        param,
        label,
        f"Лучшее значение функции в зависимости от {description}",
        "best",
        f"{name}_best.png",
        normalize=norm
    )

    plot_convergence(
        data,
        param,
        label,
        f"Среднее значение функции в зависимости от {description}",
        "average",
        f"{name}_average.png",
        normalize=norm
    )

    plot_time(
        data,
        param,
        xlabel,
        f"Зависимость времени выполнения от {description}",
        f"{name}_time.png"
    )