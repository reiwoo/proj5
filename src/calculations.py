import numpy as np
import math
import time

def get_variant(number):
    if number == 4:
        formula = "exp(-((x-1)^2 + 2(y+0.5)^2)) + 0.4*exp(-2((x+1.2)^2 + (y-1)^2))"
        bounds = (-3.0, 3.0, -3.0, 3.0)
        threshold = 0.3
    return formula, bounds, threshold

def make_coordinates(bounds, nx, ny):
    xmin, xmax, ymin, ymax = bounds
    dx = (xmax - xmin) / nx
    dy = (ymax - ymin) / ny
    x = np.linspace(xmin + dx / 2, xmax - dx / 2, nx)
    y = np.linspace(ymin + dy / 2, ymax - dy / 2, ny)
    return x, y, dx, dy

def compute_loop(x, y):
    U = np.zeros((len(y), len(x)))
    for i in range(len(y)):
        for j in range(len(x)):
            a = (x[j] - 1) ** 2 + 2 * (y[i] + 0.5) ** 2
            b = (x[j] + 1.2) ** 2 + (y[i] - 1) ** 2
            U[i, j] = math.exp(-a) + 0.4 * math.exp(-2 * b)
    return U

def compute_numpy(x, y):
    X = x[None, :]
    Y = y[:, None]
    a = (X - 1) ** 2 + 2 * (Y + 0.5) ** 2
    b = (X + 1.2) ** 2 + (Y - 1) ** 2
    return np.exp(-a) + 0.4 * np.exp(-2 * b)

def analyze_field(U, mask, x, y, dx, dy):
    i_min, j_min = np.unravel_index(U.argmin(), U.shape)
    i_max, j_max = np.unravel_index(U.argmax(), U.shape)
    return {
        "min": float(U.min()),
        "max": float(U.max()),
        "mean": float(U.mean()),
        "std": float(U.std()),
        "x_min": float(x[j_min]),
        "y_min": float(y[i_min]),
        "x_max": float(x[j_max]),
        "y_max": float(y[i_max]),
        "mask_fraction": float(mask.mean()),
        "mask_area": float(mask.sum() * dx * dy),
    }

def benchmark(bounds, sizes, repeats=3):
    rows = []
    for nx, ny in sizes:
        x, y = make_coordinates(bounds, nx, ny)[:2]
        times_loop = []
        times_numpy = []
        for repeat in range(repeats):
            start = time.perf_counter()
            U_loop = compute_loop(x, y)
            times_loop.append(time.perf_counter() - start)
            start = time.perf_counter()
            U_numpy = compute_numpy(x, y)
            times_numpy.append(time.perf_counter() - start)
            if not np.allclose(U_loop, U_numpy, rtol=1e-10, atol=1e-12):
                raise ValueError(f"results differ for {nx}x{ny}")
        t_loop = float(np.median(times_loop))
        t_numpy = float(np.median(times_numpy))
        rows.append((nx, ny, t_loop, t_numpy, t_loop / t_numpy))
    return rows