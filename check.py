"""Checks smogcast.py against answers worked out by hand.
Usage:  python check.py"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import smogcast as sc

failed = 0


def check(name, passed):
    global failed
    print("PASS" if passed else "FAIL", name)
    if not passed:
        failed += 1


def near(a, b):
    return abs(a - b) < 1e-9


grid = np.array([[100.0, 100, 100], [90, 100, 110], [100, 120, 100]])


def one(u, v, inflow=100):
    """One step on the 3x3 grid, dx=1000, dt=144, S=0.001."""
    full = np.ones((3, 3))
    return sc.step(grid, u * full, v * full, 0.001 * full, 1000, 144, 1e-5, inflow)


check("steps per hour S=25, M=109", sc.steps_per_hour(1000) == 25 and sc.steps_per_hour(250) == 109)
check("steps per hour L=320, XL=800", sc.steps_per_hour(100) == 320 and sc.steps_per_hour(50) == 800)
check("centre cell, positive wind = 97.264", near(one(2, 1)[1, 1], 97.264))
check("centre cell, negative wind = 105.904", near(one(-2, -1)[1, 1], 105.904))
check("east edge uses inflow = 165.8576", near(one(-2, 0, 300)[1, 2], 165.8576))
check("west edge = 90.2304", near(one(2, 0)[1, 0], 90.2304))
check("south edge = 119.5392", near(one(0, -1)[2, 1], 119.5392))
check("north edge = 100", near(one(0, 1)[0, 1], 100))

before = grid.copy()
one(2, 1)
check("step does not change its input", np.array_equal(before, grid))

same = np.full((12, 12), 80.0)
wind = np.where(np.arange(144).reshape(12, 12) % 2 == 0, 2.0, -2.0)
new = sc.step(same, wind, wind, 0 * same, 1000, 144, 0, 80)
check("uniform field stays uniform", np.allclose(new, 80, atol=1e-9, rtol=0))

C = np.where(np.arange(144).reshape(12, 12) % 11 == 0, 500.0, 0.0)
for _ in range(50):
    C = sc.step(C, 1.5 * wind, 1.5 * wind, 0 * C, 1000, 144, 1e-5, 0)
check("50 steps stay between 0 and 500, no NaN", bool(((C >= 0) & (C <= 500)).all()))

C = np.array([[10.0, 20, 30], [160, 150, 160], [5, 0, 3]])
pop = np.array([[1.0, 1, 0], [2, 0, 0], [0, 0, 0]])
check("weighted exposure = 87.5", near(sc.weighted_exposure(C, pop), 87.5))
check("cells above 150 = 2 (150 itself is not counted)", sc.count_above(C, 150) == 2)
check("top 4 cells = 3, 5, 4, 2", list(sc.top_cells(C, 4)) == [3, 5, 4, 2])

print("\nALL PASSED" if failed == 0 else f"\n{failed} FAILED")
sys.exit(failed != 0)
