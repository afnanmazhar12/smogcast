"""SmogCast A1.3 serial baseline: load data, run 48 hours, write results.
Usage:  python smogcast.py S       one run of tier S (or M)
        python smogcast.py S 5     five runs, prints the fastest"""
import math
import platform
import os
import sys
import time
import numpy as np

HOURS = 48
DATA = 64                          # the dataset is 64 x 64
GRID = {"S": 120, "M": 480}        # cells per side

# Team assumptions: replace when the instructor gives official values.
K = 50.0                           # diffusion, m2/s (from the brief)
DECAY = 1e-5                       # per second, ASSUMED
INFLOW = 150.0                     # ug/m3 at the east edge, ASSUMED


def steps_per_hour(dx, umax=3.0, vmax=3.0):
    """How many time steps fit in one hour without becoming unstable."""
    limit = 0.9 / ((umax + vmax) / dx + 4 * K / dx**2)
    return math.ceil(3600 / limit - 1e-9)      # 1e-9 guards against rounding


def step(cur, u, v, S, dx, dt, decay=DECAY, inflow=INFLOW):
    """One time step: read only cur, return a new array."""
    # Four neighbours. Each starts as a copy, so the edge keeps its own value.
    north = cur.copy()
    south = cur.copy()
    west = cur.copy()
    east = cur.copy()
    north[1:, :] = cur[:-1, :]
    south[:-1, :] = cur[1:, :]
    west[:, 1:] = cur[:, :-1]
    east[:, :-1] = cur[:, 1:]
    east[:, -1] = inflow                       # smoke enters from the east

    diffusion = K * (north + south + west + east - 4 * cur) / dx**2

    # Upwind: use the side the wind comes from.
    adv_x = np.where(u >= 0, u * (cur - west), u * (east - cur)) / dx
    adv_y = np.where(v >= 0, v * (cur - north), v * (south - cur)) / dx

    return cur + dt * (diffusion - adv_x - adv_y - decay * cur + S)


def weighted_exposure(C, pop):
    """Average concentration, counting crowded cells more."""
    return (C * pop).sum() / pop.sum()


def count_above(C, threshold):
    """Number of cells strictly above the threshold."""
    return int((C > threshold).sum())


def top_cells(C, how_many=20):
    """Positions of the largest cells, largest first."""
    return np.argsort(-C.ravel(), kind="stable")[:how_many]


def run(tier):
    t0 = time.perf_counter()

    # 1. Settings
    n = GRID[tier]
    dx = 120000 / n                            # the region is 120 km wide
    steps = steps_per_hour(dx)
    dt = 3600 / steps

    # 2. Input. Copy the nearest data cell into each grid cell.
    start = np.loadtxt("SmogCast_Dataset/initial_conditions.csv", delimiter=",", skiprows=1)
    start = start[:, 2].reshape(DATA, DATA)
    forcing = np.loadtxt("SmogCast_Dataset/hourly_forcing.csv", delimiter=",", skiprows=1)
    forcing = forcing.reshape(HOURS, DATA, DATA, 8)

    nearest = np.arange(n) * DATA // n
    pick = np.ix_(nearest, nearest)
    cur = start[pick]

    third = np.arange(n) * 3 // n              # 0, 1 or 2
    district = third[:, None] * 3 + third      # 3 x 3 blocks, numbered 0 to 8
    pop = np.ones((n, n))                      # uniform population

    out = f"results/{tier}"
    os.makedirs(out, exist_ok=True)
    districts = open(f"{out}/districts.csv", "w")
    summary = open(f"{out}/summary.csv", "w")
    hotspots = open(f"{out}/hotspots.csv", "w")
    districts.write("hour,district,mean,max\n")
    summary.write("hour,exposure,above150,above250\n")
    hotspots.write("hour,rank,row,col,pm25\n")

    # 3. Simulate 48 hours
    step_time = 0
    for h in range(HOURS):
        S = forcing[h, :, :, 3][pick] / 3600   # per hour -> per second
        u = forcing[h, :, :, 4][pick]
        v = forcing[h, :, :, 5][pick]

        t1 = time.perf_counter()
        for _ in range(steps):
            cur = step(cur, u, v, S, dx, dt)
        step_time += time.perf_counter() - t1

        # Hourly results
        for d in range(9):
            cells = cur[district == d]
            districts.write(f"{h+1},{d+1},{cells.mean():.6f},{cells.max():.6f}\n")
        summary.write(f"{h+1},{weighted_exposure(cur, pop):.6f},"
                      f"{count_above(cur, 150)},{count_above(cur, 250)}\n")
        for rank, k in enumerate(top_cells(cur), start=1):
            hotspots.write(f"{h+1},{rank},{k // n},{k % n},{cur.flat[k]:.6f}\n")

    # 4. Final grid, used later to compare the parallel versions
    np.savetxt(f"{out}/final.csv", cur, delimiter=",", fmt="%.9f")
    districts.close()
    summary.close()
    hotspots.close()

    return steps, dt, step_time, time.perf_counter() - t0


def main():
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in GRID:
        sys.exit("usage: python smogcast.py S [runs]   (tier S or M)")
    tier = sys.argv[1]
    runs = int(sys.argv[2]) if len(sys.argv) == 3 else 1

    print(f"Python {platform.python_version()}, NumPy {np.__version__}, "
          f"{os.cpu_count()} cores, {platform.platform()}")
    print(f"timer resolution: {time.get_clock_info('perf_counter').resolution} s")

    times = []
    for r in range(1, runs + 1):
        steps, dt, step_time, total = run(tier)
        times.append(total)
        print(f"run {r}: total {total:.3f} s, time steps only {step_time:.3f} s")

    print(f"tier {tier}: {steps} steps/hour, dt = {dt:.4f} s")
    print(f"fastest of {runs}: {min(times):.3f} s")
    print(f"results saved in results/{tier}/")


if __name__ == "__main__":
    main()
