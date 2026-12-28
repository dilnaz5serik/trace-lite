from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

PAPER = "#1c1613"
PLOT = "#1c1613"
ORANGE = "#f08a2a"
ORANGE_SOFT = "rgba(240, 138, 42, 0.28)"
LINE = "#f4efe8"
GRID = "#322820"
MUTED = "#b7a89c"
TEXT = "#f6f1ea"
UP = "#2fbf71"
DOWN = "#ef6b5a"
FONT = "IBM Plex Sans, Segoe UI, sans-serif"
RISK_COLORS = {
    "низкий": "#8ea0b5",
    "средний": "#f0b429",
    "высокий": "#ef6b5a",
}

PLOTLY_CONFIG = {
    "displayModeBar": False,
    "responsive": True,
    "scrollZoom": False,
}


def sparkline_svg(values: list[float], width: int = 168, height: int = 38) -> str:
    series = [float(v) for v in values] or [0.0, 0.0]
    if len(series) == 1:
        series = [series[0], series[0]]
    lo, hi = min(series), max(series)
    span = (hi - lo) or 1.0
    points = []
    last = len(series) - 1
    for i, value in enumerate(series):
        x = 2 + (width - 4) * (i / last)
        y = height - 4 - (height - 8) * ((value - lo) / span)
        points.append((x, y))
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    area = f"2,{height - 2} {line} {width - 2},{height - 2}"
    return (
        f'<svg class="spark" viewBox="0 0 {width} {height}" preserveAspectRatio="none" aria-hidden="true">'
        f'<polygon points="{area}" fill="rgba(240,138,42,0.22)"/>'
        f'<polyline points="{line}" fill="none" stroke="{LINE}" stroke-width="1.8" '
        f'stroke-linejoin="round" stroke-linecap="round"/>'
        f"</svg>"
    )


def mini_bars_svg(values: list[float], width: int = 168, height: int = 38, inverse: bool = False) -> str:
    series = [float(v) for v in values] or [0.0]
    peak = max(series) or 1.0
    n = len(series)
    gap = min(2.0, (width - 4) / n * 0.3)
    bar_w = (width - 4 - gap * (n - 1)) / n
    parts = [
        f'<svg class="spark" viewBox="0 0 {width} {height}" preserveAspectRatio="none" aria-hidden="true">'
    ]
    prev = None
    for i, value in enumerate(series):
        h = max(2.0, (height - 8) * (value / peak))
        x = 2 + i * (bar_w + gap)
        y = height - 3 - h
        if inverse:
            color = DOWN if value > (prev or 0) else UP
        else:
            color = UP if prev is None or value >= prev else DOWN
        prev = value
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" rx="1.2" fill="{color}"/>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _volume_colors(values: list[float]) -> list[str]:
    colors = []
    prev = None
    for value in values:
        colors.append(UP if prev is None or value >= prev else DOWN)
        prev = value
    return colors


def _hover() -> dict:
    return dict(
        bgcolor="#f7f3ee",
        bordercolor="#f7f3ee",
        font=dict(color="#1c1613", family=FONT, size=12),
    )


def _base_layout(fig: go.Figure, height: int, *, spikes: bool = False) -> go.Figure:
    fig.update_layout(
        paper_bgcolor=PAPER,
        plot_bgcolor=PLOT,
        font=dict(color=TEXT, family=FONT, size=13),
        margin=dict(l=18, r=56, t=18, b=42),
        height=height,
        showlegend=False,
        hovermode="x unified" if spikes else "closest",
        hoverlabel=_hover(),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            x=0,
            font=dict(color=MUTED, size=12),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(
        gridcolor=GRID,
        zeroline=False,
        showline=False,
        tickfont=dict(color=MUTED, size=11),
        title_font=dict(color=MUTED, size=12),
        showspikes=spikes,
        spikemode="across",
        spikedash="dot",
        spikecolor="#d8cfc6",
        spikethickness=1,
        spikesnap="cursor",
    )
    fig.update_yaxes(
        gridcolor=GRID,
        zeroline=False,
        showline=False,
        side="right",
        tickfont=dict(color=MUTED, size=11),
        title_font=dict(color=MUTED, size=12),
    )
    return fig


def bar_chart(series: pd.Series, *, height: int = 300, colors: list[str] | None = None) -> go.Figure:
    values = [float(v) for v in series.values]
    fig = go.Figure(
        go.Bar(
            x=[str(x) for x in series.index],
            y=values,
            marker=dict(color=colors or ORANGE, line=dict(width=0)),
            hovertemplate="%{x}<br>%{y}<extra></extra>",
        )
    )
    fig.update_traces(marker_cornerradius=3)
    return _base_layout(fig, height)


def area_chart(
    x,
    y,
    *,
    name: str = "Значение",
    y2=None,
    name2: str | None = None,
    height: int = 340,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=list(x),
            y=list(y),
            name=name,
            mode="lines",
            line=dict(color=LINE, width=2.2),
            fill="tozeroy",
            fillcolor=ORANGE_SOFT,
            hovertemplate="%{x|%d.%m}<br>" + name + ": %{y}<extra></extra>",
        )
    )
    if y2 is not None:
        fig.add_trace(
            go.Scatter(
                x=list(x),
                y=list(y2),
                name=name2 or "Сравнение",
                mode="lines",
                line=dict(color=ORANGE, width=1.6, dash="dot"),
                hovertemplate="%{x|%d.%m}<br>" + (name2 or "Сравнение") + ": %{y}<extra></extra>",
            )
        )
    fig.update_xaxes(tickformat="%d.%m", type="date")
    fig = _base_layout(fig, height, spikes=True)
    if y2 is not None:
        fig.update_layout(showlegend=True, margin=dict(l=18, r=56, t=18, b=58))
    return fig


def market_chart(index, turnover, counts, *, height: int = 430) -> go.Figure:
    days = list(index)
    volume = [float(v) for v in turnover]
    ops = [float(v) for v in counts]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.72, 0.28],
        vertical_spacing=0.04,
    )
    fig.add_trace(
        go.Scatter(
            x=days,
            y=volume,
            name="Оборот",
            mode="lines",
            line=dict(color=LINE, width=2.3),
            fill="tozeroy",
            fillcolor=ORANGE_SOFT,
            hovertemplate="%{x|%d.%m}<br>Оборот: %{y:,.0f} ₸<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(
            x=days,
            y=ops,
            name="Операции",
            marker=dict(color=_volume_colors(volume), line=dict(width=0)),
            hovertemplate="%{x|%d.%m}<br>Операции: %{y:.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )
    fig.update_layout(
        paper_bgcolor=PAPER,
        plot_bgcolor=PLOT,
        font=dict(color=TEXT, family=FONT, size=13),
        margin=dict(l=16, r=58, t=16, b=36),
        height=height,
        showlegend=False,
        hovermode="x unified",
        hoverlabel=_hover(),
        bargap=0.28,
    )
    fig.update_xaxes(
        gridcolor=GRID,
        zeroline=False,
        showline=False,
        tickfont=dict(color=MUTED, size=11),
        tickformat="%d.%m",
        type="date",
        showspikes=True,
        spikemode="across",
        spikedash="dot",
        spikecolor="#d8cfc6",
        spikesnap="cursor",
    )
    fig.update_yaxes(
        gridcolor=GRID,
        zeroline=False,
        showline=False,
        side="right",
        tickfont=dict(color=MUTED, size=11),
    )
    fig.update_yaxes(title_text="", row=1, col=1)
    fig.update_yaxes(title_text="", row=2, col=1)
    return fig


def donut_chart(labels: list[str], values: list[float], *, center: str, subtitle: str, height: int = 340) -> go.Figure:
    colors = [RISK_COLORS.get(label, ORANGE) for label in labels]
    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.72,
            marker=dict(colors=colors, line=dict(color=PAPER, width=3)),
            textinfo="none",
            hovertemplate="%{label}: %{value} (%{percent})<extra></extra>",
            sort=False,
        )
    )
    fig.update_layout(
        paper_bgcolor=PAPER,
        plot_bgcolor=PLOT,
        font=dict(color=TEXT, family=FONT, size=13),
        margin=dict(l=12, r=12, t=12, b=36),
        height=height,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.02,
            x=0.5,
            xanchor="center",
            font=dict(color=MUTED, size=12),
        ),
        hoverlabel=_hover(),
        annotations=[
            dict(text=center, x=0.5, y=0.54, font=dict(size=28, color=TEXT, family=FONT), showarrow=False),
            dict(text=subtitle, x=0.5, y=0.40, font=dict(size=12, color=MUTED, family=FONT), showarrow=False),
        ],
    )
    return fig
