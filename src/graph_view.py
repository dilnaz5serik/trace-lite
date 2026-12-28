from __future__ import annotations

import math

import networkx as nx
import pandas as pd
import plotly.graph_objects as go


def build_graph(df: pd.DataFrame) -> nx.DiGraph:
    graph = nx.DiGraph()
    for rec in df.itertuples(index=False):
        if graph.has_edge(rec.sender_account, rec.receiver_account):
            graph[rec.sender_account][rec.receiver_account]["amount"] += float(rec.amount)
            graph[rec.sender_account][rec.receiver_account]["count"] += 1
            graph[rec.sender_account][rec.receiver_account]["tx_ids"].append(rec.transaction_id)
        else:
            graph.add_edge(
                rec.sender_account,
                rec.receiver_account,
                amount=float(rec.amount),
                count=1,
                tx_ids=[rec.transaction_id],
            )
    return graph


def find_mule_chains(
    df: pd.DataFrame,
    min_amount: float = 80_000,
    max_gap_hours: float = 3,
    min_ratio: float = 0.90,
    max_ratio: float = 0.995,
    min_hops: int = 3,
) -> list[dict]:
    hops = df[df["amount"] >= min_amount].sort_values("timestamp")
    rows = list(hops.itertuples(index=False))
    by_sender: dict[str, list] = {}
    for rec in rows:
        by_sender.setdefault(rec.sender_account, []).append(rec)

    chains: list[dict] = []
    used_starts: set[str] = set()

    for start in rows:
        if start.transaction_id in used_starts:
            continue
        path = [start]
        current = start
        seen_tx = {start.transaction_id}
        while True:
            candidates = []
            for nxt in by_sender.get(current.receiver_account, []):
                if nxt.transaction_id in seen_tx:
                    continue
                gap = (nxt.timestamp - current.timestamp).total_seconds() / 3600
                if gap <= 0 or gap > max_gap_hours:
                    continue
                ratio = nxt.amount / current.amount if current.amount else 0
                if min_ratio <= ratio <= max_ratio:
                    candidates.append(nxt)
            if not candidates:
                break
            nxt = min(candidates, key=lambda tx: tx.timestamp)
            path.append(nxt)
            seen_tx.add(nxt.transaction_id)
            current = nxt

        if len(path) >= min_hops:
            tx_ids = [tx.transaction_id for tx in path]
            used_starts.update(tx_ids)
            accounts = [path[0].sender_account] + [tx.receiver_account for tx in path]
            chains.append(
                {
                    "tx_ids": tx_ids,
                    "accounts": accounts,
                    "amounts": [float(tx.amount) for tx in path],
                    "start": path[0].timestamp,
                    "end": path[-1].timestamp,
                    "ends_at_atm": path[-1].channel == "atm",
                }
            )

    for loop in find_round_trips(df, min_amount=min_amount):
        loop_ids = set(loop["tx_ids"])
        overlapping = [c for c in chains if loop_ids & set(c["tx_ids"])]
        if any(set(c["tx_ids"]) > loop_ids for c in overlapping):
            continue
        chains = [c for c in chains if c not in overlapping]
        chains.append(loop)

    chains.sort(key=lambda c: (-len(c["tx_ids"]), -c["amounts"][0]))
    return chains


def find_round_trips(
    df: pd.DataFrame,
    min_amount: float = 80_000,
    max_gap_hours: float = 6,
    max_total_hours: float = 24,
    min_ratio: float = 0.85,
    max_ratio: float = 1.05,
    min_return: float = 0.8,
    min_hops: int = 3,
    max_hops: int = 6,
) -> list[dict]:
    """Closed loops of similar amounts. The closing hop itself is strong evidence,
    so the time and amount tolerances are wider than for open peel chains."""
    hops = df[df["amount"] >= min_amount].sort_values("timestamp")
    rows = list(hops.itertuples(index=False))
    by_sender: dict[str, list] = {}
    for rec in rows:
        by_sender.setdefault(rec.sender_account, []).append(rec)

    def next_hops(current, start):
        for nxt in by_sender.get(current.receiver_account, []):
            gap = (nxt.timestamp - current.timestamp).total_seconds() / 3600
            if gap <= 0:
                continue
            if gap > max_gap_hours:
                break
            if (nxt.timestamp - start.timestamp).total_seconds() / 3600 > max_total_hours:
                break
            ratio = nxt.amount / current.amount if current.amount else 0
            if min_ratio <= ratio <= max_ratio:
                yield nxt

    loops: list[dict] = []
    used: set[str] = set()
    for start in rows:
        if start.transaction_id in used:
            continue
        origin = start.sender_account
        found = None
        budget = [200]

        def walk(path, visited):
            nonlocal found
            if found is not None or budget[0] <= 0 or len(path) >= max_hops:
                return
            for nxt in next_hops(path[-1], start):
                if nxt.transaction_id in used:
                    continue
                budget[0] -= 1
                if nxt.receiver_account == origin:
                    if len(path) + 1 >= min_hops and nxt.amount >= min_return * start.amount:
                        found = [*path, nxt]
                        return
                    continue
                if nxt.receiver_account in visited:
                    continue
                walk([*path, nxt], visited | {nxt.receiver_account})
                if found is not None:
                    return

        walk([start], {origin, start.receiver_account})
        if found:
            tx_ids = [tx.transaction_id for tx in found]
            used.update(tx_ids)
            loops.append(
                {
                    "tx_ids": tx_ids,
                    "accounts": [origin] + [tx.receiver_account for tx in found],
                    "amounts": [float(tx.amount) for tx in found],
                    "start": found[0].timestamp,
                    "end": found[-1].timestamp,
                    "ends_at_atm": found[-1].channel == "atm",
                }
            )
    return loops


def ego_subgraph(
    graph: nx.DiGraph,
    account: str,
    hops: int = 1,
    include: set[str] | list[str] | None = None,
) -> nx.DiGraph:
    if account not in graph:
        raise KeyError(account)
    nodes = {account}
    frontier = {account}
    for _ in range(hops):
        nxt = set()
        for node in frontier:
            nxt.update(graph.predecessors(node))
            nxt.update(graph.successors(node))
        nxt -= nodes
        nodes.update(nxt)
        frontier = nxt
    if include:
        nodes.update(node for node in include if node in graph)
    return graph.subgraph(nodes).copy()


def chain_scheme(chain: dict) -> dict:
    path = chain["accounts"]
    edges = [(path[i], path[i + 1], chain["amounts"][i]) for i in range(len(path) - 1)]
    circular = path[0] == path[-1]
    return {"kind": "loop" if circular else "chain", "nodes": list(dict.fromkeys(path)), "edges": edges}


def split_scheme(event: dict) -> dict:
    edges = list(event.get("edges", []))
    nodes = list(dict.fromkeys([event["source"], event["hub"], *event.get("middles", []), event["collector"]]))
    return {
        "kind": "split",
        "nodes": nodes,
        "edges": edges,
        "columns": [[event["source"]], [event["hub"]], list(event.get("middles", [])), [event["collector"]]],
    }


def scheme_subgraph(
    graph: nx.DiGraph,
    account: str,
    scheme: dict,
    hops: int = 1,
    scores: dict[str, int] | None = None,
    limit: int = 6,
) -> tuple[nx.DiGraph, int]:
    """Keep the whole scheme and only the most relevant neighbours around it."""
    scores = scores or {}
    core = [n for n in scheme["nodes"] if n in graph]
    full = ego_subgraph(graph, account, hops=hops, include=core)
    candidates = [n for n in full.nodes if n not in core]

    def link_amount(node):
        total = 0.0
        for src, dst in ((account, node), (node, account)):
            if graph.has_edge(src, dst):
                total += graph[src][dst]["amount"]
        return total

    direct = set(graph.predecessors(account)) | set(graph.successors(account))
    candidates.sort(key=lambda n: (n not in direct, -int(scores.get(n, 0)), -link_amount(n), n))
    budget = limit if hops > 1 else max(4, limit // 2)
    kept = set(core) | {account}
    for node in candidates:
        if len(kept) - len(core) >= budget:
            break
        linked = set(graph.predecessors(node)) | set(graph.successors(node))
        if linked & kept:
            kept.add(node)
    sub = graph.subgraph(kept).copy()
    core_set = set(core)
    # Drop links between outside neighbours so the scheme stays readable.
    sub.remove_edges_from([(a, b) for a, b in sub.edges if a not in core_set and b not in core_set])
    hidden = full.number_of_nodes() - sub.number_of_nodes()
    return sub, max(hidden, 0)


def _scheme_layout(subgraph: nx.DiGraph, scheme: dict, focus: str) -> dict:
    pos: dict[str, tuple[float, float]] = {}
    nodes = [n for n in scheme["nodes"] if n in subgraph]
    kind = scheme["kind"]
    if kind == "loop":
        radius = 1.0 + 0.15 * len(nodes)
        for i, node in enumerate(nodes):
            angle = math.pi / 2 - 2 * math.pi * i / len(nodes)
            pos[node] = (radius * 1.35 * math.cos(angle), radius * math.sin(angle))
    elif kind == "split":
        for col, members in enumerate(scheme["columns"]):
            members = [m for m in members if m in subgraph and m not in pos]
            for row, node in enumerate(members):
                pos[node] = (col * 2.0, ((len(members) - 1) / 2 - row) * 1.3)
    else:
        for i, node in enumerate(nodes):
            pos[node] = (i * 1.5, 0.45 if i % 2 else -0.45)

    outside = [n for n in subgraph.nodes if n not in pos]
    if not outside:
        return pos
    xs = [p[0] for p in pos.values()]
    ys = [p[1] for p in pos.values()]
    left, right, bottom, top = min(xs), max(xs), min(ys), max(ys)

    def anchor(node):
        if subgraph.has_edge(node, focus) or subgraph.has_edge(focus, node):
            return focus
        for other in list(subgraph.predecessors(node)) + list(subgraph.successors(node)):
            if other in pos:
                return other
        return focus

    outside.sort(key=lambda n: (pos.get(anchor(n), (0, 0))[0], n))
    middle = (top + bottom) / 2
    rows: dict[bool, list[str]] = {True: [], False: []}
    for node in outside:
        ay = pos.get(anchor(node), (0, 0))[1]
        if kind == "chain" or abs(ay - middle) > 0.1:
            side = ay > middle
        else:
            side = len(rows[True]) <= len(rows[False])
        rows[side].append(node)
    gap = 1.1
    for side, row in rows.items():
        if not row:
            continue
        y = top + 1.15 if side else bottom - 1.15
        placed = []
        for node in row:
            x = pos.get(anchor(node), (0, 0))[0]
            if placed and x < placed[-1] + gap:
                x = placed[-1] + gap
            placed.append(x)
        target = sum(pos.get(anchor(n), (0, 0))[0] for n in row) / len(row)
        shift = target - sum(placed) / len(placed)
        for node, x in zip(row, placed):
            pos[node] = (x + shift, y)
    return pos


def _short_money(value: float) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f} млн".replace(".", ",")
    if value >= 1_000:
        return f"{value / 1_000:.0f} тыс."
    return f"{value:.0f}"


def plot_ego_graph(
    subgraph: nx.DiGraph,
    account_scores: pd.DataFrame,
    focus: str,
    chain_accounts: set[str] | None = None,
    chain_edges: set[tuple[str, str]] | None = None,
    roles: dict[str, str] | None = None,
    scheme: dict | None = None,
    split_edges: set[tuple[str, str]] | None = None,
) -> go.Figure:
    chain_accounts = chain_accounts or set()
    chain_edges = chain_edges or set()
    split_edges = split_edges or set()
    roles = roles or {}
    score_map = dict(zip(account_scores["account"], account_scores["risk_score"]))
    scheme_nodes = set(scheme["nodes"]) if scheme else set()
    scheme_amounts: dict[tuple[str, str], float] = {}
    if scheme:
        for src, dst, amount in scheme["edges"]:
            scheme_amounts[(src, dst)] = scheme_amounts.get((src, dst), 0.0) + amount
        pos = _scheme_layout(subgraph, scheme, focus)
    else:
        spread = 1.4 if subgraph.number_of_nodes() > 20 else 0.9
        pos = nx.spring_layout(subgraph, seed=7, k=spread)

    edge_x, edge_y = [], []
    annotations = []
    for src, dst, data in subgraph.edges(data=True):
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        on_scheme = (src, dst) in scheme_amounts
        on_chain = (src, dst) in chain_edges
        on_split = (src, dst) in split_edges
        if on_scheme:
            color = "#5fb3e8" if scheme["kind"] == "split" else "#f08a2a"
            width = 2.8
        elif on_split:
            color, width = "#5fb3e8", 2.0
        elif on_chain:
            color, width = "#f08a2a", 2.0
        else:
            color, width = "#4a4a4a", 1.0
            edge_x += [x0, x1, None]
            edge_y += [y0, y1, None]
        annotations.append(
            dict(
                x=x1, y=y1, ax=x0, ay=y0,
                xref="x", yref="y", axref="x", ayref="y",
                showarrow=True, arrowhead=3,
                arrowsize=1.3 if width > 1 else 1.0,
                arrowwidth=width, arrowcolor=color,
                standoff=14, startstandoff=14,
            )
        )
        if on_scheme:
            annotations.append(
                dict(
                    x=(x0 + x1) / 2, y=(y0 + y1) / 2,
                    text=_short_money(scheme_amounts[(src, dst)]),
                    showarrow=False,
                    font=dict(color="#f6f1ea", size=12),
                    bgcolor="#1c1613", bordercolor=color, borderwidth=1, borderpad=3,
                )
            )

    annotations.sort(key=lambda a: (not a["showarrow"], a.get("arrowwidth", 0)))

    node_x, node_y, colors, sizes, labels, hover, positions = [], [], [], [], [], [], []
    for node in subgraph.nodes:
        x, y = pos[node]
        score = int(score_map.get(node, 0))
        node_x.append(x)
        node_y.append(y)
        role = roles.get(node, "обычный счёт")
        place = "top center"
        if node in scheme_nodes:
            label = dict(
                x=x, y=y, showarrow=False, yshift=30,
                text=f"<b>{node}</b><br><span style='font-size:11px;color:#d9c3ad'>{role}</span>",
                font=dict(color="#f3f3f3", size=13), bgcolor="rgba(28,22,19,0.92)", borderpad=2,
            )
            if scheme["kind"] == "loop" and abs(y) < 0.5:
                label.update(yshift=0, xshift=20 if x > 0 else -20, xanchor="left" if x > 0 else "right")
            elif y < -0.01:
                label["yshift"] = -30
            annotations.append(label)
            labels.append("")
        elif node == focus or score >= 70 or (not scheme and node in chain_accounts):
            labels.append(node)
        else:
            labels.append("")
        positions.append(place)
        hover.append(f"{node}<br>роль: {role}<br>риск {score}")
        if node == focus:
            colors.append("#f08a2a")
            sizes.append(28)
        elif score >= 70:
            colors.append("#f07167")
            sizes.append(22 if not scheme or node in scheme_nodes else 14)
        elif score >= 40:
            colors.append("#f0b429")
            sizes.append(18 if not scheme or node in scheme_nodes else 12)
        else:
            colors.append("#5b6470")
            sizes.append(14 if not scheme else 11)
        if node in scheme_nodes and node != focus:
            sizes[-1] += 4

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1, color="#2c2c2c"),
                   hoverinfo="none", showlegend=False)
    )
    fig.add_trace(
        go.Scatter(
            x=node_x, y=node_y, mode="markers+text", text=labels, textposition=positions,
            textfont=dict(color="#f3f3f3", size=13, family="IBM Plex Sans, sans-serif"),
            marker=dict(size=sizes, color=colors, line=dict(width=1, color="#ececec")),
            hovertext=hover, hoverinfo="text", showlegend=False, cliponaxis=False,
        )
    )
    xaxis, yaxis = dict(visible=False), dict(visible=False)
    if scheme and node_x:
        xpad = max(0.8, 0.08 * (max(node_x) - min(node_x)))
        if scheme["kind"] == "loop":
            xpad = max(xpad, 1.6)
        xaxis["range"] = [min(node_x) - xpad, max(node_x) + xpad]
        yaxis["range"] = [min(node_y) - 0.6, max(node_y) + 0.6]
    fig.update_layout(
        annotations=annotations,
        margin=dict(l=10, r=10, t=30, b=20),
        xaxis=xaxis, yaxis=yaxis,
        plot_bgcolor="#1c1613", paper_bgcolor="#1c1613",
        font=dict(color="#f3f3f3", family="IBM Plex Sans, sans-serif"),
        height=620 if scheme else (640 if subgraph.number_of_nodes() > 20 else 560),
        title=None,
    )
    return fig
