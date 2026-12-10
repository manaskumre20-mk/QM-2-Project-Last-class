# Atlas · CVRP Decision-Support System

An interactive Capacitated Vehicle Routing Problem (CVRP) decision-support application built with **Python**, **Numba**, **Plotly**, and **Streamlit**.

## Features
- **From-Scratch CVRP Solver (`solver.py`)**:
  - Standard TSPLIB/CVRPLIB `.vrp` parser (`EUC_2D`, arbitrary node IDs, single depot).
  - Exact `EUC_2D` integer edge distances: `floor(sqrt((x_i - x_j)^2 + (y_i - y_j)^2) + 0.5)`.
  - Independent route validator checking customer coverage, node IDs, depot start/end, route loads, and edge-by-edge recomputed distance.
  - Construction heuristics: Clarke-Wright Savings (default), Polar Sweep, and Nearest Neighbour.
  - Delta-evaluated local search with K-nearest-neighbour candidate lists (`K=35`): intra-route 2-opt, Or-opt (1, 2, 3), inter-route relocate, swap, 2-opt\*, and (2,1)/(2,2) segment exchanges.
  - Numba-accelerated Ruin-and-Recreate metaheuristic (adjacent string removals + randomized blink greedy insertion) with simulated annealing cooling, route-dissolution kicks, and stagnation restarts under a strict 30.0s `time.monotonic()` deadline.
- **Atlas Cartographic Streamlit App (`app.py`)**:
  - Session-isolated, in-memory `.vrp` upload (no disk writes, no local instance dependencies).
  - **Default Benchmark Mode**: 30s limit, seed 42, original capacity, free homogeneous fleet, interactive Plotly map, route drawer, convergence trace, vehicle utilization table, validation audit, and CSV/JSON exports.
  - **Operational Scenario Sandbox** (isolated): capacity override, demand surge multiplier, time limit (1–30s), seed, max fleet size, fixed vehicle cost, distance unit cost, demand/capacity sensitivity sweeps, and side-by-side plan maps.

## Local Setup & Run

Tested on **Python 3.13**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

## CLI Usage

```powershell
python solver.py path/to/instance.vrp --time-limit 30 --seed 42 --json
```

## Deploying to Streamlit Community Cloud

1. Push `app.py`, `solver.py`, `requirements.txt`, `README.md`, and `.streamlit/config.toml` to a public GitHub repository (keep `.vrp` files, `NOTE.md`, `.venv/`, and secrets out of Git).
2. In Streamlit Community Cloud, select the repository, branch `main`, and main file `app.py`.
3. The deployed app works entirely from user-uploaded `.vrp` files in session memory.
