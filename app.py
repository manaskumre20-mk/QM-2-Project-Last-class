"""
Atlas CVRP Decision-Support System (Streamlit Application)
==========================================================
Interactive Capacitated Vehicle Routing Problem decision-support application
featuring an original "Atlas" cartographic design, Default Benchmark Mode,
and an isolated Operational Scenario Sandbox.
"""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from solver import (
    VRPInstance,
    VRPParseError,
    effective_demands,
    parse_vrp_text,
    solve_vrp,
)

# ---------------------------------------------------------------------------
# Page Config & Atlas Cartographic Theme (single CSS block)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Atlas · CVRP Decision-Support System",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)

ATLAS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,600;9..144,700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg-parchment: #F6F1E7;
  --bg-card: #FFFDF8;
  --border-sand: #E3D9C6;
  --ink-navy: #14213D;
  --accent-vermilion: #E4572E;
  --accent-teal: #1B7F79;
  --accent-amber: #F2A541;
  --status-green: #2E7D4F;
  --status-red: #B3261E;
}

html, body, [class*="css"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  color: var(--ink-navy);
}

.stApp {
  background-color: var(--bg-parchment);
}

h1, h2, h3, .atlas-heading {
  font-family: 'Fraunces', Georgia, serif !important;
  color: var(--ink-navy);
  letter-spacing: -0.01em;
}

code, pre, .mono {
  font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace !important;
}

/* Navy Sidebar */
section[data-testid="stSidebar"] {
  background-color: #14213D !important;
  color: #F6F1E7 !important;
  border-right: 1px solid #0F1A30;
}
section[data-testid="stSidebar"] * {
  color: #F6F1E7;
}
section[data-testid="stSidebar"] .stFileUploader section {
  background-color: #1D2D4E !important;
  border: 1px dashed #6B7FA3 !important;
  border-radius: 10px;
}
section[data-testid="stSidebar"] .stFileUploader button {
  background-color: #E4572E !important;
  color: #FFFFFF !important;
  border: none !important;
}

/* Primary Buttons */
.stButton > button[kind="primary"],
div[data-testid="stFormSubmitButton"] > button {
  background-color: #E4572E !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 8px !important;
  font-weight: 600 !important;
  box-shadow: 0 2px 6px rgba(228, 87, 46, 0.25);
}
.stButton > button[kind="primary"]:hover {
  background-color: #CC4720 !important;
}

/* Hero Header */
.atlas-hero {
  background: linear-gradient(135deg, #FFFDF8 0%, #FBF6EC 100%);
  border: 1px solid var(--border-sand);
  border-radius: 14px;
  padding: 18px 24px;
  margin-bottom: 16px;
  box-shadow: 0 4px 14px rgba(20, 33, 61, 0.05);
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
}
.atlas-hero-left {
  display: flex;
  align-items: center;
  gap: 16px;
}
.atlas-hero-title {
  font-family: 'Fraunces', Georgia, serif;
  font-size: 1.75rem;
  font-weight: 700;
  color: var(--ink-navy);
  margin: 0;
  line-height: 1.15;
}
.atlas-hero-sub {
  font-size: 0.9rem;
  color: #4A5568;
  margin: 4px 0 0 0;
}

/* Status Pills */
.pill {
  display: inline-block;
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  margin-right: 6px;
}
.pill-benchmark { background: #E6F2F1; color: #1B7F79; border: 1px solid #B5DCD9; }
.pill-feasible { background: #E7F4EC; color: #2E7D4F; border: 1px solid #B3DFC4; }
.pill-infeasible { background: #FBEAE8; color: #B3261E; border: 1px solid #EAB5B1; }
.pill-scenario { background: #FEF3DF; color: #A66509; border: 1px solid #F6D59B; }

/* KPI Cards */
.kpi-card {
  background-color: var(--bg-card);
  border: 1px solid var(--border-sand);
  border-radius: 12px;
  padding: 14px 16px;
  box-shadow: 0 2px 8px rgba(20, 33, 61, 0.04);
  height: 100%;
}
.kpi-label {
  font-size: 0.75rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: #5C677D;
  margin-bottom: 4px;
}
.kpi-value {
  font-family: 'Fraunces', Georgia, serif;
  font-size: 1.55rem;
  font-weight: 700;
  color: var(--ink-navy);
  line-height: 1.15;
}
.kpi-sub {
  font-size: 0.78rem;
  color: #5C677D;
  margin-top: 4px;
}

/* Sidebar Summary Card */
.sidebar-card {
  background-color: #1D2D4E;
  border: 1px solid #2F446E;
  border-radius: 10px;
  padding: 12px 14px;
  margin-top: 10px;
  font-size: 0.85rem;
}
.sidebar-card .mono {
  color: #F2A541 !important;
}

/* Footer */
.atlas-footer {
  margin-top: 28px;
  padding: 12px 18px;
  background: var(--bg-card);
  border: 1px solid var(--border-sand);
  border-radius: 10px;
  font-size: 0.8rem;
  color: #5C677D;
  display: flex;
  justify-content: space-between;
  flex-wrap: wrap;
  gap: 8px;
}
</style>
"""
st.markdown(ATLAS_CSS, unsafe_allow_html=True)

PALETTE_ROUTES = [
    "#1B7F79", "#E4572E", "#2E7D4F", "#3A5A9B", "#D97706",
    "#7C3AED", "#0F766E", "#BE123C", "#4338CA", "#B45309",
    "#0369A1", "#15803D", "#9333EA", "#C2410C", "#1D4ED8",
    "#047857", "#A21CAF", "#B91C1C", "#0284C7", "#4D7C0F",
]


# ---------------------------------------------------------------------------
# Helpers: Session State & Visualizations
# ---------------------------------------------------------------------------

@st.cache_resource
def _warmup_numba_once() -> bool:
    """Compile Numba kernels once per server process on a tiny 3-node synthetic graph."""
    tiny = parse_vrp_text(
        "NAME : Warmup\nTYPE : CVRP\nDIMENSION : 3\nEDGE_WEIGHT_TYPE : EUC_2D\n"
        "CAPACITY : 10\nNODE_COORD_SECTION\n1 0 0\n2 1 1\n3 2 2\n"
        "DEMAND_SECTION\n1 0\n2 2\n3 2\nDEPOT_SECTION\n1\n-1\nEOF\n"
    )
    solve_vrp(tiny, time_limit=0.05, seed=42)
    return True


def _init_session_state() -> None:
    defaults = {
        "file_sig": None,
        "instance": None,
        "parse_error": None,
        "benchmark_result": None,
        "scenario_plans": {},  # name -> result dict
        "surge_sweep_df": None,
        "capacity_sweep_df": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _clear_instance_state() -> None:
    st.session_state["file_sig"] = None
    st.session_state["instance"] = None
    st.session_state["parse_error"] = None
    st.session_state["benchmark_result"] = None
    st.session_state["scenario_plans"] = {}
    st.session_state["surge_sweep_df"] = None
    st.session_state["capacity_sweep_df"] = None


def _render_kpi(label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'{sub_html}'
        f'</div>'
    )


def _build_route_map(
    inst: VRPInstance,
    result: dict[str, Any],
    selected_vehicle: int | None = None,
    title: str = "Route Network Map",
    height: int = 540,
) -> go.Figure:
    """Interactive Plotly map with depot diamond, demand-sized nodes, and route drawer."""
    fig = go.Figure()
    routes = result.get("routes", [])
    demand_mult = float(result.get("settings", {}).get("demand_multiplier", 1.0))
    eff_dem = effective_demands(inst.demands, demand_mult)

    max_dem = max(1, int(np.max(eff_dem[1:]))) if inst.dimension > 1 else 1

    # Draw routes
    for r_idx, route in enumerate(routes, start=1):
        color = PALETTE_ROUTES[(r_idx - 1) % len(PALETTE_ROUTES)]
        is_selected = selected_vehicle is None or selected_vehicle == r_idx
        opacity = 0.88 if is_selected else 0.12
        width = 2.6 if (selected_vehicle == r_idx) else (1.7 if selected_vehicle is None else 1.0)

        xs = [float(inst.coords[inst.id_to_idx[nid], 0]) for nid in route]
        ys = [float(inst.coords[inst.id_to_idx[nid], 1]) for nid in route]

        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line=dict(color=color, width=width),
                opacity=opacity,
                name=f"Vehicle {r_idx}",
                hoverinfo="skip",
                showlegend=is_selected,
            )
        )

        # Customer markers for this route
        cust_x, cust_y, cust_size, cust_hover, cust_text = [], [], [], [], []
        cum_load = 0
        for stop_no, nid in enumerate(route[1:-1], start=1):
            idx = inst.id_to_idx[nid]
            d = int(eff_dem[idx])
            cum_load += d
            cust_x.append(float(inst.coords[idx, 0]))
            cust_y.append(float(inst.coords[idx, 1]))
            cust_size.append(6.5 + 11.0 * (d / max_dem))
            cust_text.append(str(stop_no) if selected_vehicle == r_idx else "")
            cust_hover.append(
                f"<b>Node ID:</b> {nid}<br>"
                f"<b>Vehicle:</b> {r_idx} (Stop #{stop_no})<br>"
                f"<b>Demand:</b> {d}<br>"
                f"<b>Cumulative Load:</b> {cum_load}"
            )

        mode_pts = "markers+text" if selected_vehicle == r_idx else "markers"
        fig.add_trace(
            go.Scatter(
                x=cust_x,
                y=cust_y,
                mode=mode_pts,
                text=cust_text,
                textposition="top center",
                textfont=dict(size=10, color="#14213D", family="JetBrains Mono, monospace"),
                marker=dict(
                    size=cust_size,
                    color=color,
                    opacity=0.92 if is_selected else 0.15,
                    line=dict(width=1, color="#FFFDF8"),
                ),
                hovertemplate="%{customdata}<extra></extra>",
                customdata=cust_hover,
                showlegend=False,
            )
        )

    # Depot marker (diamond)
    dep_x, dep_y = float(inst.coords[0, 0]), float(inst.coords[0, 1])
    fig.add_trace(
        go.Scatter(
            x=[dep_x],
            y=[dep_y],
            mode="markers",
            marker=dict(
                symbol="diamond",
                size=16,
                color="#E4572E",
                line=dict(width=2, color="#14213D"),
            ),
            name=f"Depot (ID {inst.depot_id})",
            hovertemplate=f"<b>Depot ID:</b> {inst.depot_id}<br><b>Coords:</b> ({dep_x:.1f}, {dep_y:.1f})<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(family="Fraunces, Georgia, serif", size=17, color="#14213D")),
        plot_bgcolor="#FFFDF8",
        paper_bgcolor="#FFFDF8",
        height=height,
        margin=dict(l=20, r=20, t=48, b=20),
        xaxis=dict(title="X Coordinate", gridcolor="#EDE5D6", zeroline=False),
        yaxis=dict(title="Y Coordinate", gridcolor="#EDE5D6", zeroline=False, scaleanchor="x", scaleratio=1),
        legend=dict(orientation="v", bgcolor="rgba(255,253,248,0.85)", bordercolor="#E3D9C6", borderwidth=1),
        hovermode="closest",
    )
    return fig


def _build_convergence_chart(trace: list[dict[str, Any]]) -> go.Figure:
    fig = go.Figure()
    if not trace:
        return fig
    df = pd.DataFrame(trace)
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["distance"],
            mode="lines+markers",
            line=dict(color="#1B7F79", width=2.4, shape="hv"),
            marker=dict(size=7, color="#E4572E"),
            text=df["stage"],
            hovertemplate="<b>Time:</b> %{x:.2f}s<br><b>Best Distance:</b> %{y:,}<br><b>Stage:</b> %{text}<extra></extra>",
            name="Best Distance",
        )
    )
    fig.update_layout(
        title=dict(text="Optimization Convergence Trace", font=dict(family="Fraunces, Georgia, serif", size=16, color="#14213D")),
        plot_bgcolor="#FFFDF8",
        paper_bgcolor="#FFFDF8",
        height=340,
        margin=dict(l=20, r=20, t=44, b=36),
        xaxis=dict(title="Elapsed Time (s)", gridcolor="#EDE5D6"),
        yaxis=dict(title="Total Integer Distance", gridcolor="#EDE5D6"),
    )
    return fig


def _build_utilization_chart(route_details: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(route_details)
    fig = go.Figure()
    if df.empty:
        return fig
    fig.add_trace(
        go.Bar(
            x=[f"V{v}" for v in df["vehicle"]],
            y=df["utilization_pct"],
            marker_color=["#2E7D4F" if u >= 80 else ("#F2A541" if u >= 50 else "#E4572E") for u in df["utilization_pct"]],
            hovertemplate="<b>Vehicle %{x}</b><br>Utilization: %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Vehicle Capacity Utilization (%)", font=dict(family="Fraunces, Georgia, serif", size=15, color="#14213D")),
        plot_bgcolor="#FFFDF8",
        paper_bgcolor="#FFFDF8",
        height=300,
        margin=dict(l=20, r=20, t=40, b=30),
        yaxis=dict(range=[0, 105], title="Utilization %", gridcolor="#EDE5D6"),
        xaxis=dict(title="Vehicle"),
    )
    return fig


def _build_route_length_chart(route_details: list[dict[str, Any]]) -> go.Figure:
    df = pd.DataFrame(route_details)
    fig = go.Figure()
    if df.empty:
        return fig
    fig.add_trace(
        go.Bar(
            x=[f"V{v}" for v in df["vehicle"]],
            y=df["distance"],
            marker_color="#14213D",
            hovertemplate="<b>Vehicle %{x}</b><br>Distance: %{y:,}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text="Route Distance Distribution", font=dict(family="Fraunces, Georgia, serif", size=15, color="#14213D")),
        plot_bgcolor="#FFFDF8",
        paper_bgcolor="#FFFDF8",
        height=300,
        margin=dict(l=20, r=20, t=40, b=30),
        yaxis=dict(title="Distance", gridcolor="#EDE5D6"),
        xaxis=dict(title="Vehicle"),
    )
    return fig


def _routes_to_csv(result: dict[str, Any]) -> str:
    rows = []
    for rd in result.get("route_details", []):
        rows.append(
            {
                "vehicle": rd["vehicle"],
                "stops": rd["stops"],
                "distance": rd["distance"],
                "load": rd["load"],
                "capacity": rd["capacity"],
                "utilization_pct": round(rd["utilization_pct"], 2),
                "sequence": " -> ".join(str(x) for x in rd["sequence"]),
            }
        )
    return pd.DataFrame(rows).to_csv(index=False)


# ---------------------------------------------------------------------------
# App Initialization & Sidebar
# ---------------------------------------------------------------------------

_warmup_numba_once()
_init_session_state()

with st.sidebar:
    st.markdown("## 🧭 Atlas Input")
    st.caption("Upload a standard single-depot `EUC_2D` CVRP `.vrp` file. Processed in server memory only; no disk writes.")
    st.warning("Do not upload confidential or proprietary customer data.", icon="⚠️")

    uploaded = st.file_uploader(
        "Upload `.vrp` file",
        type=["vrp", "txt"],
        accept_multiple_files=False,
        help="Session-isolated in-memory upload. Clearing or replacing resets results.",
    )

    if uploaded is None:
        if st.session_state["file_sig"] is not None:
            _clear_instance_state()
    else:
        raw_bytes = uploaded.getvalue()
        sig = (uploaded.name, len(raw_bytes), hash(raw_bytes))
        if st.session_state["file_sig"] != sig:
            _clear_instance_state()
            st.session_state["file_sig"] = sig
            try:
                text = raw_bytes.decode("utf-8", errors="replace")
                inst = parse_vrp_text(text, name_fallback=uploaded.name)
                st.session_state["instance"] = inst
            except VRPParseError as exc:
                st.session_state["parse_error"] = str(exc)
            except Exception as exc:
                st.session_state["parse_error"] = f"Unexpected parse error: {exc}"

    inst: VRPInstance | None = st.session_state["instance"]
    if inst is not None:
        total_dem = int(np.sum(inst.demands[1:]))
        min_veh = math.ceil(total_dem / inst.capacity) if inst.capacity > 0 else 0
        st.markdown(
            f"""
            <div class="sidebar-card">
              <div><b>Instance:</b> <span class="mono">{inst.name}</span></div>
              <div><b>Customers:</b> <span class="mono">{inst.dimension - 1}</span></div>
              <div><b>Depot ID:</b> <span class="mono">{inst.depot_id}</span></div>
              <div><b>Capacity:</b> <span class="mono">{inst.capacity:,}</span></div>
              <div><b>Total Demand:</b> <span class="mono">{total_dem:,}</span></div>
              <div><b>Theoretical Min Vehicles:</b> <span class="mono">{min_veh}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------

HERO_SVG = """
<svg width="48" height="48" viewBox="0 0 48 48" fill="none" xmlns="http://www.w3.org/2000/svg">
  <rect width="48" height="48" rx="12" fill="#14213D"/>
  <path d="M12 34C14 22 22 26 24 16C26 10 34 12 36 18C38 25 30 33 24 34" stroke="#F2A541" stroke-width="2.5" stroke-linecap="round" stroke-dasharray="4 3"/>
  <polygon points="24,10 29,15 24,20 19,15" fill="#E4572E" stroke="#FFFDF8" stroke-width="1.5"/>
  <circle cx="12" cy="34" r="3.5" fill="#1B7F79" stroke="#FFFDF8" stroke-width="1.5"/>
  <circle cx="36" cy="18" r="3.5" fill="#1B7F79" stroke="#FFFDF8" stroke-width="1.5"/>
  <circle cx="24" cy="34" r="3.5" fill="#1B7F79" stroke="#FFFDF8" stroke-width="1.5"/>
</svg>
"""

st.markdown(
    f"""
    <div class="atlas-hero">
      <div class="atlas-hero-left">
        {HERO_SVG}
        <div>
          <h1 class="atlas-hero-title">Atlas Routing Workbench</h1>
          <p class="atlas-hero-sub">Capacitated Vehicle Routing Decision-Support · Exact EUC_2D Integer Distance &amp; Independent Validation</p>
        </div>
      </div>
      <div>
        <span class="pill pill-benchmark">Default Benchmark Mode</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Empty / Error States
# ---------------------------------------------------------------------------

if st.session_state["parse_error"]:
    st.error(f"Could not parse uploaded `.vrp` file: {st.session_state['parse_error']}")
    st.stop()

if inst is None:
    st.info(
        "👈 **Upload a standard CVRP `.vrp` file in the sidebar** to inspect the network, "
        "run the 30-second Default Benchmark optimizer, or explore operational what-if scenarios."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Main Tabs: Benchmark vs Isolated Scenario Sandbox
# ---------------------------------------------------------------------------

tab_bench, tab_scen = st.tabs(["📍 Default Benchmark", "🔬 Operational Scenario Sandbox"])

active_mode_footer = "Default Benchmark Mode"
active_seed_footer = 42
active_limit_footer = 30.0

with tab_bench:
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 2])
    with col_ctrl1:
        run_bench = st.button("▶ Run Default Benchmark (30s, Seed 42)", type="primary", use_container_width=True)
    with col_ctrl2:
        ref_obj_input = st.number_input(
            "Optional Reference Objective (display-only % deviation)",
            min_value=0,
            value=0,
            step=100,
            help="Used strictly to display % gap after optimization; never passed to the solver.",
        )
    with col_ctrl3:
        st.caption(
            "Fixed defaults: Original capacity · Free homogeneous fleet · Total integer distance · "
            "Clarke-Wright construction + Numba Ruin-and-Recreate · Fresh run."
        )

    if run_bench:
        with st.spinner("Optimizing routes (up to 30.0s monotonic deadline)..."):
            res = solve_vrp(
                inst,
                time_limit=30.0,
                seed=42,
                construction="clarke_wright",
            )
            st.session_state["benchmark_result"] = res

    bres = st.session_state["benchmark_result"]
    if bres is None:
        st.info("Click **Run Default Benchmark (30s, Seed 42)** to generate and validate a routing plan.")
    else:
        pill_html = (
            '<span class="pill pill-feasible">VERIFIED FEASIBLE</span>'
            if bres["is_feasible"]
            else '<span class="pill pill-infeasible">INFEASIBLE</span>'
        )
        st.markdown(f"{pill_html} <span class='pill pill-benchmark'>DEFAULT BENCHMARK MODE</span>", unsafe_allow_html=True)
        st.write("")

        first_d = bres["first_feasible_distance"] or bres["total_distance"]
        saved_d = first_d - bres["total_distance"]
        saved_pct = (100.0 * saved_d / first_d) if first_d > 0 else 0.0

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(_render_kpi("Total Integer Distance", f"{bres['total_distance']:,}", f"First feasible: {first_d:,}"), unsafe_allow_html=True)
        k2.markdown(_render_kpi("Vehicles Used", f"{bres['num_vehicles']}", f"Min theoretical: {math.ceil(int(np.sum(inst.demands[1:])) / inst.capacity)}"), unsafe_allow_html=True)
        k3.markdown(_render_kpi("Elapsed / Best Found", f"{bres['elapsed_seconds']:.2f}s", f"Best at {bres['best_found_at']:.2f}s · {bres['iterations']:,} iters"), unsafe_allow_html=True)
        if ref_obj_input > 0:
            gap_pct = 100.0 * (bres["total_distance"] - ref_obj_input) / ref_obj_input
            k4.markdown(_render_kpi("Ref. Deviation (Display)", f"{gap_pct:+.2f}%", f"vs reference {ref_obj_input:,} · Baseline saved {saved_pct:.1f}%"), unsafe_allow_html=True)
        else:
            k4.markdown(_render_kpi("Baseline Improvement", f"-{saved_pct:.1f}%", f"Saved {saved_d:,} units vs CW"), unsafe_allow_html=True)

        st.write("")

        # Route Drawer + Interactive Map
        veh_options = ["All Vehicles"] + [f"Vehicle {rd['vehicle']} ({rd['stops']} stops · dist {rd['distance']:,})" for rd in bres["route_details"]]
        chosen_veh_label = st.selectbox("Route Drawer (highlight a single vehicle & number stops)", veh_options, index=0)
        sel_veh = None
        if chosen_veh_label != "All Vehicles":
            sel_veh = int(chosen_veh_label.split()[1])

        st.plotly_chart(_build_route_map(inst, bres, selected_vehicle=sel_veh, title=f"{inst.name} — Routing Plan"), use_container_width=True)

        # Convergence + Charts
        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(_build_convergence_chart(bres["convergence_trace"]), use_container_width=True)
        with c_right:
            st.plotly_chart(_build_utilization_chart(bres["route_details"]), use_container_width=True)

        st.plotly_chart(_build_route_length_chart(bres["route_details"]), use_container_width=True)

        # Vehicle Table
        st.subheader("Vehicle-Wise Dispatch Schedule")
        tbl_rows = []
        for rd in bres["route_details"]:
            tbl_rows.append(
                {
                    "Vehicle #": rd["vehicle"],
                    "Stops": rd["stops"],
                    "Distance": rd["distance"],
                    "Load": rd["load"],
                    "Capacity": rd["capacity"],
                    "Utilization %": round(rd["utilization_pct"], 1),
                    "Visit Sequence": " → ".join(str(x) for x in rd["sequence"]),
                }
            )
        st.dataframe(
            pd.DataFrame(tbl_rows),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Utilization %": st.column_config.ProgressColumn(
                    "Utilization %", min_value=0.0, max_value=100.0, format="%.1f%%"
                ),
            },
        )

        # Live Validation Panel
        with st.expander("Independent Validation Audit", expanded=True):
            val = bres["validation"]
            if val["is_feasible"]:
                st.success(
                    f"All checks passed against original input: {inst.dimension - 1} customers visited once, "
                    f"depot {inst.depot_id} at both ends, all route loads ≤ {inst.capacity}, "
                    f"and edge-by-edge recomputed integer distance = {val['total_distance']:,}."
                )
            else:
                st.error("Validation failed:\n- " + "\n- ".join(val["errors"]))

        # Exports
        exp1, exp2 = st.columns(2)
        with exp1:
            st.download_button(
                "⬇ Export Complete Routes (CSV)",
                data=_routes_to_csv(bres),
                file_name=f"{inst.name}_benchmark_routes.csv",
                mime="text/csv",
                use_container_width=True,
            )
        with exp2:
            st.download_button(
                "⬇ Export Full Result (JSON)",
                data=json.dumps(bres, indent=2),
                file_name=f"{inst.name}_benchmark_result.json",
                mime="application/json",
                use_container_width=True,
            )

# ---------------------------------------------------------------------------
# Isolated Operational Scenario Tab
# ---------------------------------------------------------------------------

with tab_scen:
    st.markdown(
        '<span class="pill pill-scenario">SCENARIO MODE · HYPOTHETICAL</span> '
        "Scenario runs are strictly isolated from Default Benchmark results.",
        unsafe_allow_html=True,
    )
    st.write("")

    with st.form("scenario_form"):
        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            scen_name = st.text_input("Plan Label", value="Scenario A")
            cap_override = st.number_input("Capacity Override", min_value=1, value=int(inst.capacity), step=10)
        with sc2:
            demand_mult = st.number_input("Demand Surge Multiplier", min_value=0.1, max_value=5.0, value=1.0, step=0.1)
            time_lim_scen = st.slider("Time Limit (s)", min_value=1, max_value=30, value=10)
        with sc3:
            seed_scen = st.number_input("Random Seed", min_value=0, max_value=999999, value=42, step=1)
            max_fleet = st.number_input("Max Fleet Size (0 = unrestricted)", min_value=0, value=0, step=1)
        with sc4:
            fixed_cost = st.number_input("Fixed Cost / Vehicle", min_value=0.0, value=0.0, step=50.0)
            cost_per_dist = st.number_input("Cost / Distance Unit", min_value=0.1, value=1.0, step=0.1)
            constr_method = st.selectbox("Construction Heuristic", ["clarke_wright", "sweep", "nearest_neighbour"])

        run_scen = st.form_submit_button("▶ Run Hypothetical Scenario", type="primary", use_container_width=True)

    if run_scen:
        active_mode_footer = f"Scenario Mode ({scen_name})"
        active_seed_footer = int(seed_scen)
        active_limit_footer = float(time_lim_scen)
        with st.spinner(f"Running hypothetical scenario '{scen_name}'..."):
            sres = solve_vrp(
                inst,
                time_limit=float(time_lim_scen),
                seed=int(seed_scen),
                construction=constr_method,
                capacity_override=int(cap_override),
                demand_multiplier=float(demand_mult),
                max_vehicles=int(max_fleet) if max_fleet > 0 else None,
                fixed_cost=float(fixed_cost),
                cost_per_dist=float(cost_per_dist),
            )
            st.session_state["scenario_plans"][scen_name] = sres

    plans = st.session_state["scenario_plans"]
    if plans:
        latest_name = list(plans.keys())[-1]
        sres = plans[latest_name]
        s_pill = (
            '<span class="pill pill-feasible">VERIFIED FEASIBLE</span>'
            if sres["is_feasible"]
            else '<span class="pill pill-infeasible">INFEASIBLE</span>'
        )
        st.markdown(f"### Latest Scenario: {latest_name} {s_pill} <span class='pill pill-scenario'>HYPOTHETICAL</span>", unsafe_allow_html=True)

        if not sres["is_feasible"]:
            st.error("Scenario infeasible: " + "; ".join(sres["validation"]["errors"]))
        else:
            sk1, sk2, sk3, sk4 = st.columns(4)
            sk1.markdown(_render_kpi("Scenario Distance", f"{sres['total_distance']:,}"), unsafe_allow_html=True)
            sk2.markdown(_render_kpi("Vehicles Used", f"{sres['num_vehicles']}"), unsafe_allow_html=True)
            sk3.markdown(_render_kpi("Total Cost", f"{sres['total_cost']:,.2f}", f"Fixed {fixed_cost}/veh + {cost_per_dist}/dist"), unsafe_allow_html=True)
            sk4.markdown(_render_kpi("Elapsed Time", f"{sres['elapsed_seconds']:.2f}s", f"Best at {sres['best_found_at']:.2f}s"), unsafe_allow_html=True)

            # Baseline vs Scenario Deltas
            if st.session_state["benchmark_result"] is not None:
                bres = st.session_state["benchmark_result"]
                d_dist = sres["total_distance"] - bres["total_distance"]
                d_veh = sres["num_vehicles"] - bres["num_vehicles"]
                st.info(
                    f"**Baseline vs {latest_name}:** Distance delta `{d_dist:+,}` · "
                    f"Vehicles delta `{d_veh:+d}` · Scenario Total Cost `{sres['total_cost']:,.2f}`"
                )

        # Side-by-side plan comparison
        available_plans: dict[str, dict[str, Any]] = {}
        if st.session_state["benchmark_result"] is not None:
            available_plans["Default Benchmark"] = st.session_state["benchmark_result"]
        for k, v in plans.items():
            if v["is_feasible"]:
                available_plans[f"Scenario: {k}"] = v

        if len(available_plans) >= 2:
            st.subheader("Side-by-Side Plan Comparison")
            p_names = list(available_plans.keys())
            c_sel1, c_sel2 = st.columns(2)
            with c_sel1:
                left_p = st.selectbox("Left Map Plan", p_names, index=0)
            with c_sel2:
                right_p = st.selectbox("Right Map Plan", p_names, index=min(1, len(p_names) - 1))

            m_left, m_right = st.columns(2)
            with m_left:
                st.plotly_chart(_build_route_map(inst, available_plans[left_p], title=left_p, height=440), use_container_width=True)
            with m_right:
                st.plotly_chart(_build_route_map(inst, available_plans[right_p], title=right_p, height=440), use_container_width=True)

    # Demand-Surge Sweep & Capacity Sweep
    st.divider()
    st.subheader("Sensitivity Sweeps (Hypothetical)")
    sw1, sw2 = st.columns(2)

    with sw1:
        if st.button("Run Demand-Surge Sweep (0.8x to 1.3x, 2s/pt)", use_container_width=True):
            rows = []
            with st.spinner("Running demand-surge sweep..."):
                for mult in [0.8, 0.9, 1.0, 1.15, 1.3]:
                    r = solve_vrp(inst, time_limit=2.0, seed=42, demand_multiplier=mult)
                    rows.append(
                        {
                            "Demand Multiplier": mult,
                            "Feasible": r["is_feasible"],
                            "Distance": r["total_distance"] if r["is_feasible"] else None,
                            "Vehicles": r["num_vehicles"] if r["is_feasible"] else None,
                        }
                    )
            st.session_state["surge_sweep_df"] = pd.DataFrame(rows)

        if st.session_state["surge_sweep_df"] is not None:
            sdf = st.session_state["surge_sweep_df"]
            st.dataframe(sdf, use_container_width=True, hide_index=True)
            fig_s = go.Figure()
            valid_s = sdf.dropna(subset=["Distance"])
            fig_s.add_trace(go.Scatter(x=valid_s["Demand Multiplier"], y=valid_s["Distance"], mode="lines+markers", name="Distance", line=dict(color="#E4572E")))
            fig_s.update_layout(title="Demand Surge vs Total Distance", plot_bgcolor="#FFFDF8", paper_bgcolor="#FFFDF8", height=280, margin=dict(l=20, r=20, t=38, b=24))
            st.plotly_chart(fig_s, use_container_width=True)

    with sw2:
        if st.button("Run Capacity Sweep (0.8x to 1.3x, 2s/pt)", use_container_width=True):
            rows = []
            with st.spinner("Running capacity sweep..."):
                for factor in [0.8, 0.9, 1.0, 1.15, 1.3]:
                    c_val = max(1, int(round(inst.capacity * factor)))
                    r = solve_vrp(inst, time_limit=2.0, seed=42, capacity_override=c_val)
                    rows.append(
                        {
                            "Capacity": c_val,
                            "Feasible": r["is_feasible"],
                            "Distance": r["total_distance"] if r["is_feasible"] else None,
                            "Vehicles": r["num_vehicles"] if r["is_feasible"] else None,
                        }
                    )
            st.session_state["capacity_sweep_df"] = pd.DataFrame(rows)

        if st.session_state["capacity_sweep_df"] is not None:
            cdf = st.session_state["capacity_sweep_df"]
            st.dataframe(cdf, use_container_width=True, hide_index=True)
            fig_c = go.Figure()
            valid_c = cdf.dropna(subset=["Distance"])
            fig_c.add_trace(go.Scatter(x=valid_c["Capacity"], y=valid_c["Distance"], mode="lines+markers", name="Distance", line=dict(color="#1B7F79")))
            fig_c.update_layout(title="Vehicle Capacity vs Total Distance", plot_bgcolor="#FFFDF8", paper_bgcolor="#FFFDF8", height=280, margin=dict(l=20, r=20, t=38, b=24))
            st.plotly_chart(fig_c, use_container_width=True)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

st.markdown(
    f"""
    <div class="atlas-footer">
      <div><b>Mode:</b> {active_mode_footer}</div>
      <div><b>Seed:</b> <span class="mono">{active_seed_footer}</span> · <b>Time Limit:</b> <span class="mono">{active_limit_footer:.1f}s</span></div>
      <div>Atlas CVRP Decision-Support · In-memory session isolation</div>
    </div>
    """,
    unsafe_allow_html=True,
)
