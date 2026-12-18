#!/usr/bin/env python3
"""Publication figures for the frozen RAPID models. Plotly only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from biotite.structure.io.pdb import PDBFile
from plotly.subplots import make_subplots
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "paper" / "figures"
DATA = ROOT / "paper" / "figure_data"
PDB = ROOT / "benchmarks" / "mdm2_p53" / "1YCR_Repair.pdb"

PALETTE = ["#BC3C29", "#0072B5", "#E18727", "#20854E", "#7876B1", "#6F99AD", "#FFDC91", "#EE4C97"]
COLOR = {
    "RAPID": "#BC3C29",
    "RAPID-Lite": "#0072B5",
    "RAPID-ET": "#20854E",
    "PBEE": "#6F99AD",
    "PRODIGY": "#7876B1",
    "other": "#E18727",
    "Rosetta": "#FFDC91",
    "MDM2": "#BC3C29",
    "p53": "#0072B5",
    "contact": "#7876B1",
}
FONT = dict(family="Arial, Helvetica, sans-serif", size=15, color="#1a1a1a")
AXIS = dict(showline=True, linewidth=1, linecolor="#222", mirror=True, gridcolor="#e6e6e6", zeroline=False, ticks="outside")


def base_layout(fig, width, height):
    fig.update_layout(
        width=width,
        height=height,
        font=FONT,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=80, r=30, t=70, b=60),
        legend=dict(bgcolor="rgba(255,255,255,0.9)", borderwidth=0, font=dict(size=13)),
    )
    fig.update_xaxes(**AXIS)
    fig.update_yaxes(**AXIS)
    return fig


def panel_letter(fig, xref, yref, letter):
    fig.add_annotation(
        text=f"<b>{letter}</b>",
        xref=xref, yref=yref, x=0, y=1.12,
        xanchor="left", yanchor="bottom", showarrow=False,
        font=dict(family="Arial, Helvetica, sans-serif", size=18, color="#111"),
    )


def save(fig, stem):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.write_html(FIG / f"{stem}.html", include_plotlyjs=True, full_html=True)
    fig.write_image(FIG / f"{stem}.svg")
    fig.write_image(FIG / f"{stem}.pdf")
    fig.write_image(FIG / f"{stem}.png", scale=2)
    print("Wrote", stem, flush=True)


def ablation_frame() -> pd.DataFrame:
    baseline = 0.5289879350654917
    rows = [
        ("Distance bins", 0.568713795800274),
        ("Smooth weights", 0.5629255218672061),
        ("Steric overlap", 0.5236468488544873),
        ("Hydrogen-bond geometry", 0.5340695517304844),
        ("Aromatic geometry", 0.5768642328253824),
        ("Polar contact", 0.5428399491984204),
        ("Gap geometry", 0.539862648785473),
    ]
    frame = pd.DataFrame(rows, columns=["group", "s1_pearson"])
    frame["baseline_pearson"] = baseline
    frame["delta_pearson"] = frame.s1_pearson - baseline
    frame["retained"] = frame.delta_pearson >= 0.01
    frame["model"] = "Extra trees"
    frame["baseline"] = "F9"
    frame["source"] = "Stage 7 feature_group_ablation.csv, pooled S1"
    return frame


def figure1(graph: pd.DataFrame, edges: pd.DataFrame):
    fig = make_subplots(
        rows=1, cols=3,
        column_widths=[0.34, 0.33, 0.33],
        subplot_titles=("Workflow", "1YCR interface contacts", "S1 feature-group change"),
        horizontal_spacing=0.08,
    )
    # Panel A is drawn with layout shapes after the axes exist.
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="markers", marker=dict(opacity=0), hoverinfo="skip", showlegend=False), row=1, col=1)
    fig.update_xaxes(range=[-0.2, 6.4], visible=False, row=1, col=1)
    fig.update_yaxes(range=[0.2, 3.8], visible=False, row=1, col=1)

    for _, node in graph.iterrows():
        fig.add_trace(go.Scatter(
            x=[node.x], y=[node.y], mode="markers+text",
            text=[node.label], textposition="top center", textfont=dict(size=11),
            marker=dict(size=9, color=COLOR[node.partner], line=dict(width=0.4, color="#333")),
            name=node.partner, legendgroup=node.partner, showlegend=bool(node.show_legend),
            hovertext=node.hover, hoverinfo="text",
        ), row=1, col=2)
    if len(edges):
        x, y = [], []
        for edge in edges.itertuples(index=False):
            x.extend([edge.x1, edge.x2, None])
            y.extend([edge.y1, edge.y2, None])
        fig.add_trace(go.Scatter(
            x=x, y=y, mode="lines", line=dict(color=COLOR["contact"], width=1.2),
            name="5.5 Å contact", hoverinfo="skip",
        ), row=1, col=2)
    fig.update_xaxes(title_text="Interface axis 1 (Å)", row=1, col=2)
    fig.update_yaxes(title_text="Interface axis 2 (Å)", scaleanchor="x2", scaleratio=1, row=1, col=2)

    abl = ablation_frame()
    colors = [COLOR["RAPID"] if flag else "#6F99AD" for flag in abl.retained]
    fig.add_trace(go.Bar(
        x=abl.group, y=abl.delta_pearson, marker_color=colors,
        name="Δ Pearson", showlegend=False,
        hovertemplate="%{x}<br>Δr = %{y:.3f}<extra></extra>",
    ), row=1, col=3)
    fig.add_hline(y=0.01, line_dash="dash", line_color="#333", row=1, col=3)
    fig.update_xaxes(title_text="Added group. Red: retained (Δr ≥ 0.01)", tickangle=-35, row=1, col=3)
    fig.update_yaxes(title_text="Change in S1 Pearson r", row=1, col=3)
    base_layout(fig, 1500, 620)
    fig.update_layout(margin=dict(l=70, r=20, t=70, b=90), legend=dict(x=0.40, y=0.98, xanchor="left", yanchor="top", bgcolor="rgba(255,255,255,0.9)"))
    boxes = [
        (0.05, 1.55, 1.15, 2.85, "#F7F7F7"),
        (1.45, 1.55, 2.55, 2.85, "#F7F7F7"),
        (2.85, 1.55, 4.05, 2.85, "#F7F7F7"),
        (4.55, 2.95, 6.25, 3.7, COLOR["RAPID"]),
        (4.55, 1.7, 6.25, 2.45, COLOR["RAPID-Lite"]),
        (4.55, 0.45, 6.25, 1.2, COLOR["RAPID-ET"]),
    ]
    for x0, y0, x1, y1, color in boxes:
        fig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, line=dict(color="#222", width=1), fillcolor=color, opacity=0.95, row=1, col=1)
    annotations = [
        (0.6, 2.2, "PDB", "#111"),
        (2.0, 2.2, "Heavy atoms<br>no relaxation", "#111"),
        (3.45, 2.2, "Contacts<br>and NIS", "#111"),
        (5.4, 3.32, "Voronoi<br>RAPID", "white"),
        (5.4, 2.07, "Graph<br>RAPID-Lite", "white"),
        (5.4, 0.82, "Distances<br>RAPID-ET", "white"),
    ]
    for x, y, text, color in annotations:
        fig.add_annotation(x=x, y=y, text=text, showarrow=False, font=dict(size=12, color=color), xref="x", yref="y")
    for x0, x1 in ((1.15, 1.45), (2.55, 2.85)):
        fig.add_annotation(x=x1, y=2.2, ax=x0, ay=2.2, xref="x", yref="y", axref="x", ayref="y", arrowhead=2, arrowwidth=1.4, arrowcolor="#222")
    fig.add_annotation(x=4.55, y=3.32, ax=4.05, ay=2.45, xref="x", yref="y", axref="x", ayref="y", arrowhead=2, arrowwidth=1.4, arrowcolor="#222")
    fig.add_annotation(x=4.55, y=2.07, ax=4.05, ay=2.2, xref="x", yref="y", axref="x", ayref="y", arrowhead=2, arrowwidth=1.4, arrowcolor="#222")
    fig.add_annotation(x=4.55, y=0.82, ax=4.05, ay=1.95, xref="x", yref="y", axref="x", ayref="y", arrowhead=2, arrowwidth=1.4, arrowcolor="#222")
    fig.add_annotation(x=0.05, y=3.55, text="Output: ΔG (kcal/mol)", showarrow=False, xref="x", yref="y", font=dict(size=12), xanchor="left")
    for col, letter in ((1, "A"), (2, "B"), (3, "C")):
        panel_letter(fig, f"x{col} domain" if col > 1 else "x domain", f"y{col} domain" if col > 1 else "y domain", letter)
    save(fig, "figure1_representation")
    abl.to_csv(DATA / "figure1c_ablation.csv", index=False)
    graph.to_csv(DATA / "figure1b_nodes.csv", index=False)
    edges.to_csv(DATA / "figure1b_edges.csv", index=False)


def interface_projection(pdb: Path):
    atoms = PDBFile.read(str(pdb)).get_structure(model=1)
    standard = {"ALA", "CYS", "ASP", "GLU", "PHE", "GLY", "HIS", "ILE", "LYS", "LEU", "MET", "ASN", "PRO", "GLN", "ARG", "SER", "THR", "VAL", "TRP", "TYR"}
    keep = np.isin(atoms.res_name, list(standard)) & (atoms.element != "H") & (~atoms.hetero)
    atoms = atoms[keep]
    chains = atoms.chain_id.astype(str)
    p1 = chains == "A"
    p2 = chains == "B"
    tree = cKDTree(atoms.coord[p2])
    pairs = tree.query_ball_point(atoms.coord[p1], r=5.5)
    idx1 = np.where(p1)[0]
    idx2 = np.where(p2)[0]
    contacts = set()
    for local, neigh in enumerate(pairs):
        if not neigh:
            continue
        i = idx1[local]
        key_i = (str(chains[i]), int(atoms.res_id[i]), str(atoms.res_name[i]))
        for j_local in neigh:
            j = idx2[j_local]
            key_j = (str(chains[j]), int(atoms.res_id[j]), str(atoms.res_name[j]))
            contacts.add((key_i, key_j))
    residues = {}
    for i, (ch, ri, rn, name) in enumerate(zip(chains, atoms.res_id, atoms.res_name, atoms.atom_name)):
        if str(ch) not in {"A", "B"}:
            continue
        key = (str(ch), int(ri), str(rn))
        residues.setdefault(key, {"atoms": [], "ca": None})
        residues[key]["atoms"].append(i)
        if str(name).strip() == "CA":
            residues[key]["ca"] = atoms.coord[i]
    iface_keys = {a for a, _ in contacts} | {b for _, b in contacts}
    nodes = []
    coords = []
    for key in iface_keys:
        ca = residues[key]["ca"]
        if ca is None:
            continue
        coords.append(ca)
        nodes.append(key)
    xyz = np.vstack(coords)
    center = xyz.mean(axis=0)
    _, _, vt = np.linalg.svd(xyz - center, full_matrices=False)
    projected = (xyz - center) @ vt[:2].T
    degree = {key: 0 for key in nodes}
    for a, b in contacts:
        if a in degree:
            degree[a] += 1
        if b in degree:
            degree[b] += 1
    rank = {key: n for n, key in enumerate(sorted(degree, key=degree.get, reverse=True))}
    seen = set()
    node_rows = []
    lookup = {}
    for key, xy in zip(nodes, projected):
        partner = "MDM2" if key[0] == "A" else "p53"
        label = f"{key[2][0]}{key[1]}" if rank[key] < 8 else ""
        show = partner not in seen
        seen.add(partner)
        lookup[key] = xy
        node_rows.append({
            "chain": key[0], "res_id": key[1], "res_name": key[2], "partner": partner,
            "x": float(xy[0]), "y": float(xy[1]), "degree": degree[key],
            "label": label, "show_legend": show,
            "hover": f"{key[2]} {key[0]}{key[1]}  degree {degree[key]}",
        })
    edge_rows = []
    for a, b in contacts:
        if a not in lookup or b not in lookup:
            continue
        edge_rows.append({"x1": float(lookup[a][0]), "y1": float(lookup[a][1]), "x2": float(lookup[b][0]), "y2": float(lookup[b][1])})
    return pd.DataFrame(node_rows), pd.DataFrame(edge_rows)


def scatter_panel(fig, frame, pred_col, name, row, col, letter_unused=None):
    y = frame.y_true.to_numpy(float)
    p = frame[pred_col].to_numpy(float)
    r = float(np.corrcoef(y, p)[0, 1])
    rmse = float(np.sqrt(np.mean((p - y) ** 2)))
    fig.add_trace(go.Scatter(
        x=y, y=p, mode="markers",
        marker=dict(size=10, color=COLOR[name], opacity=0.85, line=dict(width=0.4, color="#333")),
        name=name, showlegend=False,
        hovertemplate="exp %{x:.2f}<br>pred %{y:.2f}<extra></extra>",
    ), row=row, col=col)
    lo = float(min(y.min(), p.min()) - 1)
    hi = float(max(y.max(), p.max()) + 1)
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#888", dash="dash", width=1), showlegend=False, hoverinfo="skip"), row=row, col=col)
    fig.update_xaxes(title_text="Experimental ΔG (kcal/mol)", range=[lo, hi], row=row, col=col)
    fig.update_yaxes(title_text="Predicted ΔG (kcal/mol)", range=[lo, hi], row=row, col=col)
    fig.add_annotation(
        xref=f"x{col}" if col > 1 else "x", yref=f"y{col}" if col > 1 else "y",
        x=lo + 0.4, y=hi - 0.4, xanchor="left", yanchor="top", showarrow=False, align="left",
        text=f"n = {len(frame)}<br>r = {r:.3f}<br>RMSE = {rmse:.2f} kcal/mol",
        font=dict(size=17),
    )


def figure2(results: pd.DataFrame, comparison: pd.DataFrame):
    order = ["PBEE Super Learner", "RAPID", "RAPID-Lite", "RAPID-ET", "PRODIGY"]
    comparison = comparison.set_index("method").loc[order].reset_index()
    comparison["label"] = comparison.method.replace({"PBEE Super Learner": "PBEE-SL"})
    fig = make_subplots(rows=1, cols=3, column_widths=[0.31, 0.31, 0.38],
                        horizontal_spacing=0.11)
    scatter_panel(fig, results, "RAPID", "RAPID", 1, 1)
    scatter_panel(fig, results, "RAPID-Lite", "RAPID-Lite", 1, 2)
    colors = [COLOR["PBEE" if m == "PBEE Super Learner" else m] for m in comparison.method]
    fig.add_trace(go.Bar(
        y=comparison.label, x=comparison.pearson_r, orientation="h",
        marker_color=colors, showlegend=False, width=0.54,
        hovertemplate="%{y}<br>r = %{x:.3f}<extra></extra>",
    ), row=1, col=3)
    for rec in comparison.itertuples(index=False):
        digits = 2 if rec.origin == "published" else 3
        for x, text, anchor in [(rec.pearson_r+0.01, f"{rec.pearson_r:.{digits}f}", "left"),
                                 (0.945, f"<b>{rec.rmse:.2f}</b>", "center")]:
            fig.add_annotation(x=x, y=rec.label, text=text, showarrow=False,
                               xanchor=anchor, xref="x3", yref="y3", font=dict(size=19))
    base_layout(fig, 1500, 540)
    fig.update_layout(margin=dict(l=88, r=20, t=86, b=78), font=dict(size=18))
    fig.update_xaxes(title_font_size=19, tickfont_size=17)
    fig.update_yaxes(title_font_size=19, tickfont_size=17)
    fig.update_xaxes(title_text="Pearson r", range=[0, 1.07], tickvals=[0, 0.2, 0.4, 0.6, 0.8],
                     showgrid=False, showline=False, row=1, col=3)
    fig.update_yaxes(autorange="reversed", showgrid=False, showline=False, ticks="",
                     tickfont_size=19, row=1, col=3)
    fig.add_vline(x=0.83, line_color="#ccd6df", line_width=1, row=1, col=3)
    for col, title in enumerate(["A   RAPID", "B   RAPID-Lite", "C   S2 comparison"], 1):
        fig.add_annotation(x=0, y=1.105, xref=("x" if col == 1 else f"x{col}")+" domain",
                           yref="paper", text=f"<b>{title}</b>", showarrow=False,
                           xanchor="left", yanchor="middle", font=dict(size=23))
    fig.add_annotation(x=0.945, y=1.095, xref="x3", yref="paper",
                       text="<b>RMSE</b><br>kcal/mol", font=dict(size=17), yanchor="middle",
                       xanchor="center", showarrow=False)
    return fig, comparison


def runtime_comparison(runtime: pd.DataFrame):
    """Separate whole-process and warm timings from the same five complexes."""
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.13)
    for model, symbol in (("PBEE", "diamond"), ("RAPID", "circle"), ("RAPID-Lite", "square")):
        sub = runtime[runtime.model == ("RAPID" if model == "PBEE" else model)].sort_values("n_heavy_atoms")
        for col in ([1] if model == "PBEE" else [1, 2]):
            field = "pbee_wall_median_s" if model == "PBEE" else (
                "cold_start_seconds" if col == 1 else "total_seconds_median")
            fig.add_trace(go.Scatter(
                x=sub.n_heavy_atoms, y=sub[field], text=sub.pdb_id,
                mode="markers+lines", name=model, legendgroup=model, showlegend=col == 1,
                marker=dict(size=13, symbol=symbol, color=COLOR[model]),
                line=dict(color=COLOR[model], width=3),
                hovertemplate="%{text}<br>%{x} heavy atoms<br>%{y:.4g} s<extra></extra>",
            ), row=1, col=col)
    base_layout(fig, 1500, 510)
    fig.update_layout(margin=dict(l=95, r=42, t=103, b=82), font=dict(size=18),
                      legend=dict(orientation="h", x=0.5, y=1.31, xanchor="center",
                                  yanchor="middle", font=dict(size=20)))
    fig.update_xaxes(title_text="Heavy atoms", range=[380, 7000], tickvals=[752,1343,2295,3559,6605],
                     tickfont_size=17, title_font_size=20)
    for col, title, ticks, limits in [
        (1, "A   Fresh process", [1, 3, 10, 30, 100, 300], [0, 2.8]),
        (2, "B   Warm scoring", [0.03, 0.05, 0.1, 0.2, 0.4], [-1.62, -0.3]),
    ]:
        fig.update_yaxes(type="log", title_text="Wall time (s)", tickvals=ticks,
                         ticktext=[str(v) for v in ticks], range=limits,
                         tickfont_size=18, title_font_size=20, row=1, col=col)
        fig.add_annotation(x=0, y=1.095, xref="x domain" if col == 1 else "x2 domain",
                           yref="paper", text=f"<b>{title}</b>", showarrow=False,
                           xanchor="left", yanchor="middle", font=dict(size=23))
    return fig


def readme_figures():
    """Generate the two README images directly from the released CSVs."""
    bench = ROOT / "benchmarks"
    assets = ROOT / "assets"
    assets.mkdir(exist_ok=True)
    accuracy, _ = figure2(pd.read_csv(bench / "pbee/results.csv"),
                          pd.read_csv(bench / "pbee/published_comparison.csv"))
    timing = runtime_comparison(pd.read_csv(bench / "runtime/runtime_summary.csv"))
    for name, fig in [("accuracy", accuracy), ("runtime", timing)]:
        fig.write_image(assets / f"{name}.png", scale=2)


def figure3(runtime: pd.DataFrame):
    fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.08,
                        subplot_titles=("Processing time", "Speedup versus PBEE", "Time breakdown"))
    for model, symbol in (("PBEE", "diamond"), ("RAPID", "circle"), ("RAPID-Lite", "square")):
        sub = runtime[runtime.model == model]
        y = sub.pbee_wall_median_s if model == "PBEE" else sub.total_seconds_median
        err = sub.pbee_wall_std_s if model == "PBEE" else sub.total_seconds_std
        fig.add_trace(go.Scatter(
            x=sub.n_heavy_atoms, y=y, mode="markers+lines",
            name=model, legendgroup=model,
            marker=dict(size=11, symbol=symbol, color=COLOR[model], line=dict(width=0.4, color="#222")),
            line=dict(color=COLOR[model], width=1.5),
            error_y=dict(type="data", array=err, thickness=1, color=COLOR[model]),
            hovertemplate="%{text}<br>%{x} atoms<br>%{y:.3g} s<extra></extra>",
            text=sub.pdb_id,
        ), row=1, col=1)
    fig.update_yaxes(type="log", title_text="Wall time (s)", tickmode="array",
                     tickvals=[0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 400], row=1, col=1)
    fig.update_xaxes(title_text="Heavy atoms", row=1, col=1)
    for model in ("RAPID", "RAPID-Lite"):
        sub = runtime[runtime.model == model]
        fig.add_trace(go.Scatter(
            x=sub.n_heavy_atoms, y=sub.speedup_vs_pbee_median_wall, mode="markers+lines",
            name=model, legendgroup=model, showlegend=False,
            marker=dict(size=11, color=COLOR[model]), line=dict(color=COLOR[model], width=1.5),
            text=sub.pdb_id, hovertemplate="%{text}<br>%{y:.0f}×<extra></extra>",
        ), row=1, col=2)
    fig.update_xaxes(title_text="Heavy atoms", row=1, col=2)
    fig.update_yaxes(title_text="PBEE time / RAPID time", row=1, col=2)
    complexes = list(dict.fromkeys(runtime.pdb_id))
    feat, inf, labels, colors = [], [], [], []
    for pdb in complexes:
        for model in ("RAPID", "RAPID-Lite"):
            sub = runtime[(runtime.pdb_id == pdb) & (runtime.model == model)].iloc[0]
            short = "Lite" if model == "RAPID-Lite" else "RAPID"
            labels.append(f"{pdb} {short}")
            feat.append(sub.feature_seconds_median)
            inf.append(sub.inference_seconds_median)
            colors.append(COLOR[model])
    fig.add_trace(go.Bar(x=labels, y=feat, name="Features", marker_color="#0072B5", legendgroup="feat"), row=1, col=3)
    fig.add_trace(go.Bar(x=labels, y=inf, name="Inference", marker_color="#E18727", legendgroup="inf"), row=1, col=3)
    fig.update_layout(barmode="group")
    fig.update_yaxes(type="log", title_text="Median warm time (s)", tickmode="array",
                     tickvals=[0.0003, 0.001, 0.01, 0.1, 1],
                     ticktext=["0.0003", "0.001", "0.01", "0.1", "1"], row=1, col=3)
    fig.update_xaxes(title_text="Complex", tickangle=-40, row=1, col=3)
    base_layout(fig, 1500, 560)
    fig.update_layout(margin=dict(l=80, r=30, t=70, b=110))
    for col, letter in ((1, "A"), (2, "B"), (3, "C")):
        panel_letter(fig, f"x{col} domain" if col > 1 else "x domain", f"y{col} domain" if col > 1 else "y domain", letter)
    save(fig, "figure3_runtime")
    runtime.to_csv(DATA / "figure3_runtime.csv", index=False)


def figure4(pred: pd.DataFrame):
    """Correlation only. The models predict absolute ΔG, so ΔΔG agreement is not expected."""
    quant = pred[~pred.censored].copy()
    y = quant.experimental_ddG.to_numpy(float)
    lo = float(min(y.min(), quant.RAPID_ddG.min(), quant["RAPID-Lite_ddG"].min()) - 0.4)
    hi = float(max(y.max(), quant.RAPID_ddG.max(), quant["RAPID-Lite_ddG"].max()) + 0.5)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#888", dash="dash", width=1), showlegend=False, hoverinfo="skip"))
    for name, col, symbol in (("RAPID", "RAPID_ddG", "circle"), ("RAPID-Lite", "RAPID-Lite_ddG", "square")):
        p = quant[col].to_numpy(float)
        r = float(np.corrcoef(y, p)[0, 1])
        fig.add_trace(go.Scatter(
            x=y, y=p, mode="markers", name=f"{name}  r = {r:.3f}",
            marker=dict(size=10, color=COLOR[name], symbol=symbol, line=dict(width=0.4, color="#222")),
            text=quant.foldx_mutation, hovertemplate="%{text}<br>exp %{x:.2f}<br>pred %{y:.2f}<extra></extra>",
        ))
    fig.update_xaxes(title_text="Experimental ΔΔG (kcal/mol)", range=[lo, hi])
    fig.update_yaxes(title_text="Predicted ΔΔG (kcal/mol)", range=[lo, hi])
    fig.add_annotation(
        x=lo + 0.08, y=hi - 0.12, xanchor="left", yanchor="top", showarrow=False, align="left",
        text="n = 26 quantitative mutations<br>Models predict absolute ΔG, not ΔΔG",
        font=dict(size=14),
    )
    base_layout(fig, 720, 640)
    fig.update_layout(margin=dict(l=80, r=30, t=40, b=60), legend=dict(x=0.98, y=0.02, xanchor="right", yanchor="bottom"))
    save(fig, "figure4_mutations")
    quant.to_csv(DATA / "figure4_correlation.csv", index=False)


def technical_report():
    pages = []
    stems = ("figure1_representation", "figure2_accuracy", "figure3_runtime", "figure4_mutations")
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>RAPID figures</title>",
        "<style>body{background:#fff;margin:24px auto;max-width:1600px;font-family:Arial,Helvetica,sans-serif}",
        "h1{font-size:18px;font-weight:600;margin:28px 0 8px} iframe{width:100%;height:780px;border:0}</style></head><body>",
    ]
    for i, stem in enumerate(stems, start=1):
        parts.append(f"<h1>Figure {i}</h1>")
        parts.append(f"<iframe src='figures/{stem}.html'></iframe>")
        pages.append(FIG / f"{stem}.pdf")
    (ROOT / "paper" / "technical_report.html").write_text("\n".join(parts) + "</body></html>")
    from pypdf import PdfWriter

    writer = PdfWriter()
    for page in pages:
        writer.append(str(page))
    pdf_path = ROOT / "paper" / "technical_report.pdf"
    with pdf_path.open("wb") as handle:
        writer.write(handle)
    print("Wrote technical report", flush=True)


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    nodes, edges = interface_projection(PDB)
    figure1(nodes, edges)
    results = pd.read_csv(ROOT / "benchmarks" / "pbee" / "results.csv")
    comparison = pd.read_csv(ROOT / "paper" / "tables" / "pbee_s2_comparison.csv")
    accuracy, selected = figure2(results, comparison)
    save(accuracy, "figure2_accuracy")
    results.to_csv(DATA / "figure2_s2_predictions.csv", index=False)
    selected.to_csv(DATA / "figure2_comparison.csv", index=False)
    runtime = pd.read_csv(ROOT / "benchmarks" / "runtime" / "runtime_summary.csv")
    pbee_rows = []
    for pdb, sub in runtime.groupby("pdb_id"):
        one = sub.iloc[0]
        pbee_rows.append({
            "pdb_id": pdb,
            "model": "PBEE",
            "n_heavy_atoms": one.n_heavy_atoms,
            "n_residues": one.n_residues,
            "n_interface_residues": one.n_interface_residues,
            "total_seconds_median": one.pbee_wall_median_s,
            "total_seconds_std": one.pbee_wall_std_s,
            "pbee_wall_median_s": one.pbee_wall_median_s,
            "pbee_wall_std_s": one.pbee_wall_std_s,
            "feature_seconds_median": np.nan,
            "inference_seconds_median": np.nan,
            "speedup_vs_pbee_median_wall": 1.0,
        })
    plot_runtime = pd.concat([runtime, pd.DataFrame(pbee_rows)], ignore_index=True)
    figure3(plot_runtime)
    pred = pd.read_csv(ROOT / "benchmarks" / "mdm2_p53" / "predictions.csv")
    figure4(pred)
    technical_report()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", action="store_true", help="Render only the two README charts.")
    if parser.parse_args().readme:
        readme_figures()
    else:
        main()
