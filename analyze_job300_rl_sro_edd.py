#!/usr/bin/env python3
"""
Reproduce the conclusion (job_300 sheet):
- RL and SRO mean/variance
- Use a selected column (EDD or MS) as "congestion" indicator
- Analyze when RL < SRO vs RL > SRO

This script avoids external dependencies (no pandas/matplotlib).
It parses .xlsx directly (zip + XML) and outputs:
- CSV with columns: RL, <metric>, SRO, delta
- HTML report with inline SVG charts
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import os
import zipfile
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET


XLSX_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
XLSX_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
OFFICE_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _ns(tag: str, ns: str = XLSX_MAIN_NS) -> str:
    return f"{{{ns}}}{tag}"


def _col_letters(cell_ref: str) -> str:
    return "".join(ch for ch in cell_ref if ch.isalpha())


def _try_float(x: Any) -> Optional[float]:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def _quantile_linear(xs: Sequence[float], p: float) -> float:
    if not xs:
        return float("nan")
    if len(xs) == 1:
        return xs[0]
    ys = sorted(xs)
    idx = p * (len(ys) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return ys[lo]
    frac = idx - lo
    return ys[lo] * (1 - frac) + ys[hi] * frac


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def _var_sample(xs: Sequence[float]) -> float:
    if len(xs) < 2:
        return float("nan")
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def _var_pop(xs: Sequence[float]) -> float:
    if not xs:
        return float("nan")
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / len(xs)


def _corr_sample(xs: Sequence[float], ys: Sequence[float]) -> float:
    if len(xs) != len(ys) or len(xs) < 2:
        return float("nan")
    mx = _mean(xs)
    my = _mean(ys)
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (len(xs) - 1)
    sx = math.sqrt(_var_sample(xs))
    sy = math.sqrt(_var_sample(ys))
    if sx == 0 or sy == 0:
        return float("nan")
    return cov / (sx * sy)


def _linreg_y_on_x(xs: Sequence[float], ys: Sequence[float]) -> Tuple[float, float]:
    """
    Returns (intercept, slope) for y = intercept + slope * x.
    """
    if len(xs) != len(ys) or len(xs) < 2:
        return (float("nan"), float("nan"))
    mx = _mean(xs)
    my = _mean(ys)
    varx = _var_sample(xs)
    if varx == 0:
        return (float("nan"), float("nan"))
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (len(xs) - 1)
    slope = cov / varx
    intercept = my - slope * mx
    return (intercept, slope)


def _read_shared_strings(z: zipfile.ZipFile) -> List[str]:
    if "xl/sharedStrings.xml" not in z.namelist():
        return []
    root = ET.fromstring(z.read("xl/sharedStrings.xml"))
    out: List[str] = []
    for si in root.findall(_ns("si")):
        # A shared string may be rich text (<r><t>...</t></r>...), concatenate <t>.
        texts = []
        for t in si.findall(".//" + _ns("t")):
            if t.text:
                texts.append(t.text)
        out.append("".join(texts))
    return out


def _cell_value(cell: ET.Element, shared_strings: Sequence[str]) -> Any:
    t = cell.attrib.get("t")
    if t == "inlineStr":
        is_el = cell.find(_ns("is"))
        if is_el is None:
            return None
        texts = []
        for tt in is_el.findall(".//" + _ns("t")):
            if tt.text:
                texts.append(tt.text)
        return "".join(texts)
    v = cell.find(_ns("v"))
    if v is None or v.text is None:
        return None
    if t == "s":
        try:
            idx = int(v.text)
            return shared_strings[idx]
        except Exception:
            return None
    # numeric or plain string in <v>
    if t in (None, "n"):
        f = _try_float(v.text)
        return f if f is not None else v.text
    return v.text


def _sheet_xml_path(z: zipfile.ZipFile, sheet_name: str) -> str:
    workbook = ET.fromstring(z.read("xl/workbook.xml"))
    sheets = workbook.find(_ns("sheets"))
    if sheets is None:
        raise ValueError("Invalid workbook.xml: missing <sheets>")
    name_to_rid: Dict[str, str] = {}
    for sh in sheets.findall(_ns("sheet")):
        name = sh.attrib.get("name")
        rid = sh.attrib.get(f"{{{OFFICE_REL_NS}}}id")
        if name and rid:
            name_to_rid[name] = rid
    if sheet_name not in name_to_rid:
        raise ValueError(f"Sheet not found: {sheet_name!r}. Available: {sorted(name_to_rid)}")

    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    rid_to_target: Dict[str, str] = {}
    for rel in rels.findall(_ns("Relationship", XLSX_REL_NS)):
        rid = rel.attrib.get("Id")
        tgt = rel.attrib.get("Target")
        if rid and tgt:
            rid_to_target[rid] = tgt

    target = rid_to_target.get(name_to_rid[sheet_name])
    if not target:
        raise ValueError(f"Cannot resolve relationship for sheet {sheet_name!r}")
    return target.lstrip("/")


@dataclass(frozen=True)
class Row:
    rl: float
    congestion: float
    sro: float

    @property
    def delta(self) -> float:
        return self.rl - self.sro


def read_sheet_rl_metric_sro(xlsx_path: str, sheet_name: str, metric_name: str) -> List[Row]:
    with zipfile.ZipFile(xlsx_path) as z:
        shared = _read_shared_strings(z)
        sheet_path = _sheet_xml_path(z, sheet_name)
        root = ET.fromstring(z.read(sheet_path))

        header_row = None
        for row in root.findall(_ns("sheetData") + "/" + _ns("row")):
            if row.attrib.get("r") == "1":
                header_row = row
                break
        if header_row is None:
            raise ValueError("Cannot find header row (r=1)")

        header_by_col: Dict[str, str] = {}
        for cell in header_row.findall(_ns("c")):
            ref = cell.attrib.get("r", "")
            col = _col_letters(ref)
            val = _cell_value(cell, shared)
            if isinstance(val, str):
                header_by_col[col] = val.strip()

        want = {"RL": None, metric_name: None, "SRO": None}
        for col, name in header_by_col.items():
            if name in want:
                want[name] = col
        missing = [k for k, v in want.items() if v is None]
        if missing:
            raise ValueError(f"Missing required columns in header row: {missing}. Found: {header_by_col}")

        out: List[Row] = []
        for row in root.findall(_ns("sheetData") + "/" + _ns("row")):
            if row.attrib.get("r") == "1":
                continue
            cells: Dict[str, Any] = {}
            for cell in row.findall(_ns("c")):
                ref = cell.attrib.get("r", "")
                col = _col_letters(ref)
                cells[col] = _cell_value(cell, shared)

            rl = _try_float(cells.get(want["RL"]))
            metric = _try_float(cells.get(want[metric_name]))
            sro = _try_float(cells.get(want["SRO"]))
            if rl is None or metric is None or sro is None:
                continue
            out.append(Row(rl=rl, congestion=metric, sro=sro))
        return out


def _svg_escape(text: str) -> str:
    return html.escape(text, quote=True)


def _svg_axes_ticks(
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    x_ticks: int = 5,
    y_ticks: int = 5,
) -> Tuple[List[float], List[float]]:
    def ticks(a: float, b: float, n: int) -> List[float]:
        if n <= 1 or a == b:
            return [a]
        step = (b - a) / (n - 1)
        return [a + i * step for i in range(n)]

    return ticks(x_min, x_max, x_ticks), ticks(y_min, y_max, y_ticks)


def svg_scatter_metric_delta(
    rows: Sequence[Row],
    title: str,
    metric_label: str,
    width: int = 860,
    height: int = 360,
) -> str:
    margin_l, margin_r, margin_t, margin_b = 60, 20, 38, 42
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    metric = [r.congestion for r in rows]
    delta = [r.delta for r in rows]
    x_min, x_max = min(metric), max(metric)
    y_min, y_max = min(delta), max(delta)
    pad_x = (x_max - x_min) * 0.04 if x_max > x_min else 1.0
    pad_y = (y_max - y_min) * 0.08 if y_max > y_min else 1.0
    x_min -= pad_x
    x_max += pad_x
    y_min -= pad_y
    y_max += pad_y

    def sx(x: float) -> float:
        return margin_l + (x - x_min) / (x_max - x_min) * plot_w

    def sy(y: float) -> float:
        return margin_t + (1 - (y - y_min) / (y_max - y_min)) * plot_h

    # Fit line: delta = a + b*EDD
    a, b = _linreg_y_on_x(metric, delta)

    x_ticks, y_ticks = _svg_axes_ticks(x_min, x_max, y_min, y_max)
    grid_lines = []
    for xt in x_ticks:
        x = sx(xt)
        grid_lines.append(f'<line x1="{x:.2f}" y1="{margin_t}" x2="{x:.2f}" y2="{margin_t+plot_h}" stroke="#eee" />')
    for yt in y_ticks:
        y = sy(yt)
        grid_lines.append(f'<line x1="{margin_l}" y1="{y:.2f}" x2="{margin_l+plot_w}" y2="{y:.2f}" stroke="#eee" />')

    # axis lines
    axis = [
        f'<rect x="{margin_l}" y="{margin_t}" width="{plot_w}" height="{plot_h}" fill="white" stroke="#ccc" />',
    ]

    # y=0 reference
    if y_min <= 0 <= y_max:
        y0 = sy(0.0)
        axis.append(f'<line x1="{margin_l}" y1="{y0:.2f}" x2="{margin_l+plot_w}" y2="{y0:.2f}" stroke="#888" stroke-dasharray="4,4" />')

    # regression line
    if not (math.isnan(a) or math.isnan(b)):
        x1, x2 = x_min, x_max
        y1, y2 = a + b * x1, a + b * x2
        axis.append(
            f'<line x1="{sx(x1):.2f}" y1="{sy(y1):.2f}" x2="{sx(x2):.2f}" y2="{sy(y2):.2f}" stroke="#222" stroke-width="1.5" />'
        )

    # ticks + labels
    labels = []
    for xt in x_ticks:
        x = sx(xt)
        labels.append(f'<text x="{x:.2f}" y="{margin_t+plot_h+18}" text-anchor="middle" font-size="11" fill="#444">{xt:.0f}</text>')
    for yt in y_ticks:
        y = sy(yt)
        labels.append(f'<text x="{margin_l-8}" y="{y+4:.2f}" text-anchor="end" font-size="11" fill="#444">{yt:.0f}</text>')

    # points
    pts = []
    for r in rows:
        color = "#1f77b4" if r.delta < 0 else "#d62728"
        pts.append(f'<circle cx="{sx(r.congestion):.2f}" cy="{sy(r.delta):.2f}" r="2.2" fill="{color}" fill-opacity="0.85" />')

    # legend
    legend = [
        f'<rect x="{margin_l+10}" y="{margin_t+10}" width="165" height="44" fill="white" stroke="#ddd" />',
        f'<circle cx="{margin_l+24}" cy="{margin_t+25}" r="4" fill="#d62728" />',
        f'<text x="{margin_l+36}" y="{margin_t+29}" font-size="12" fill="#333">RL &gt; SRO (delta&gt;0)</text>',
        f'<circle cx="{margin_l+24}" cy="{margin_t+45}" r="4" fill="#1f77b4" />',
        f'<text x="{margin_l+36}" y="{margin_t+49}" font-size="12" fill="#333">RL &lt; SRO (delta&lt;0)</text>',
    ]

    x_label = f'<text x="{margin_l+plot_w/2:.2f}" y="{height-10}" text-anchor="middle" font-size="12" fill="#111">{_svg_escape(metric_label)} (congestion indicator)</text>'
    y_label = (
        f'<text x="14" y="{margin_t+plot_h/2:.2f}" transform="rotate(-90 14,{margin_t+plot_h/2:.2f})" '
        f'text-anchor="middle" font-size="12" fill="#111">RL - SRO</text>'
    )
    title_el = f'<text x="{margin_l}" y="20" font-size="14" font-weight="600" fill="#111">{_svg_escape(title)}</text>'

    return "\n".join(
        [
            f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">',
            title_el,
            "\n".join(grid_lines),
            "\n".join(axis),
            "\n".join(pts),
            "\n".join(labels),
            "\n".join(legend),
            x_label,
            y_label,
            "</svg>",
        ]
    )


def svg_quartile_bars(
    rows: Sequence[Row],
    title: str,
    metric_label: str,
    width: int = 860,
    height: int = 260,
) -> str:
    margin_l, margin_r, margin_t, margin_b = 60, 20, 38, 42
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    metric = [r.congestion for r in rows]
    q25 = _quantile_linear(metric, 0.25)
    q50 = _quantile_linear(metric, 0.50)
    q75 = _quantile_linear(metric, 0.75)

    bins = [
        ("Q1 (low)", -float("inf"), q25),
        ("Q2", q25, q50),
        ("Q3", q50, q75),
        ("Q4 (high)", q75, float("inf")),
    ]

    counts = []
    max_total = 0
    for label, lo, hi in bins:
        idx = [r for r in rows if (r.congestion >= lo) and (r.congestion < hi or hi == float("inf"))]
        neg = sum(1 for r in idx if r.delta < 0)
        pos = sum(1 for r in idx if r.delta > 0)
        total = neg + pos
        max_total = max(max_total, total)
        counts.append((label, neg, pos, total))

    def sx(i: int) -> float:
        return margin_l + i * (plot_w / len(bins))

    def sy(v: float) -> float:
        return margin_t + (1 - v / max_total) * plot_h if max_total else margin_t + plot_h

    # grid/axes
    grid = [f'<rect x="{margin_l}" y="{margin_t}" width="{plot_w}" height="{plot_h}" fill="white" stroke="#ccc" />']
    for j in range(6):
        v = max_total * j / 5 if max_total else 0
        y = sy(v)
        grid.append(f'<line x1="{margin_l}" y1="{y:.2f}" x2="{margin_l+plot_w}" y2="{y:.2f}" stroke="#eee" />')
        grid.append(f'<text x="{margin_l-8}" y="{y+4:.2f}" text-anchor="end" font-size="11" fill="#444">{v:.0f}</text>')

    bars = []
    for i, (label, neg, pos, total) in enumerate(counts):
        x0 = sx(i) + 14
        x1 = sx(i + 1) - 14
        w = max(1.0, x1 - x0)

        # stacked: bottom=neg (blue), top=pos (red)
        y_base = sy(0)
        y_neg = sy(neg)
        y_total = sy(total)
        if neg:
            bars.append(f'<rect x="{x0:.2f}" y="{y_neg:.2f}" width="{w:.2f}" height="{(y_base-y_neg):.2f}" fill="#1f77b4" fill-opacity="0.85" />')
        if pos:
            bars.append(f'<rect x="{x0:.2f}" y="{y_total:.2f}" width="{w:.2f}" height="{(y_neg-y_total):.2f}" fill="#d62728" fill-opacity="0.85" />')

        bars.append(
            f'<text x="{(x0+w/2):.2f}" y="{margin_t+plot_h+18}" text-anchor="middle" font-size="11" fill="#444">{_svg_escape(label)}</text>'
        )
        bars.append(
            f'<text x="{(x0+w/2):.2f}" y="{y_total-6:.2f}" text-anchor="middle" font-size="11" fill="#111">{total}</text>'
        )

    legend = [
        f'<rect x="{margin_l+10}" y="{margin_t+10}" width="185" height="44" fill="white" stroke="#ddd" />',
        f'<rect x="{margin_l+22}" y="{margin_t+18}" width="10" height="10" fill="#d62728" />',
        f'<text x="{margin_l+38}" y="{margin_t+27}" font-size="12" fill="#333">RL &gt; SRO</text>',
        f'<rect x="{margin_l+22}" y="{margin_t+34}" width="10" height="10" fill="#1f77b4" />',
        f'<text x="{margin_l+38}" y="{margin_t+43}" font-size="12" fill="#333">RL &lt; SRO</text>',
    ]

    title_el = f'<text x="{margin_l}" y="20" font-size="14" font-weight="600" fill="#111">{_svg_escape(title)}</text>'
    x_label = f'<text x="{margin_l+plot_w/2:.2f}" y="{height-10}" text-anchor="middle" font-size="12" fill="#111">{_svg_escape(metric_label)} quartiles</text>'
    y_label = (
        f'<text x="14" y="{margin_t+plot_h/2:.2f}" transform="rotate(-90 14,{margin_t+plot_h/2:.2f})" '
        f'text-anchor="middle" font-size="12" fill="#111">Count</text>'
    )

    return "\n".join(
        [
            f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">',
            title_el,
            "\n".join(grid),
            "\n".join(bars),
            "\n".join(legend),
            x_label,
            y_label,
            "</svg>",
        ]
    )


def svg_boxplot_metric_by_group(
    rows: Sequence[Row],
    title: str,
    metric_label: str,
    width: int = 860,
    height: int = 220,
) -> str:
    margin_l, margin_r, margin_t, margin_b = 60, 20, 38, 30
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b

    metric_neg = [r.congestion for r in rows if r.delta < 0]
    metric_pos = [r.congestion for r in rows if r.delta > 0]

    groups = [("RL < SRO", metric_neg, "#1f77b4"), ("RL > SRO", metric_pos, "#d62728")]
    all_metric = [r.congestion for r in rows]
    x_min, x_max = min(all_metric), max(all_metric)
    pad = (x_max - x_min) * 0.05 if x_max > x_min else 1.0
    x_min -= pad
    x_max += pad

    def sx(x: float) -> float:
        return margin_l + (x - x_min) / (x_max - x_min) * plot_w

    def gy(i: int) -> float:
        # centers: 1/3 and 2/3 of plot height
        return margin_t + (i + 0.5) * (plot_h / len(groups))

    x_ticks, _ = _svg_axes_ticks(x_min, x_max, 0, 1, x_ticks=6, y_ticks=2)

    grid = [f'<rect x="{margin_l}" y="{margin_t}" width="{plot_w}" height="{plot_h}" fill="white" stroke="#ccc" />']
    for xt in x_ticks:
        x = sx(xt)
        grid.append(f'<line x1="{x:.2f}" y1="{margin_t}" x2="{x:.2f}" y2="{margin_t+plot_h}" stroke="#eee" />')
        grid.append(f'<text x="{x:.2f}" y="{height-10}" text-anchor="middle" font-size="11" fill="#444">{xt:.0f}</text>')

    boxes = []
    for i, (label, vals, color) in enumerate(groups):
        if not vals:
            continue
        v_min, v_q1, v_med, v_q3, v_max = (
            min(vals),
            _quantile_linear(vals, 0.25),
            _quantile_linear(vals, 0.50),
            _quantile_linear(vals, 0.75),
            max(vals),
        )
        y = gy(i)
        box_h = 26
        # whiskers
        boxes.append(f'<line x1="{sx(v_min):.2f}" y1="{y:.2f}" x2="{sx(v_max):.2f}" y2="{y:.2f}" stroke="#444" />')
        boxes.append(f'<line x1="{sx(v_min):.2f}" y1="{(y-box_h/3):.2f}" x2="{sx(v_min):.2f}" y2="{(y+box_h/3):.2f}" stroke="#444" />')
        boxes.append(f'<line x1="{sx(v_max):.2f}" y1="{(y-box_h/3):.2f}" x2="{sx(v_max):.2f}" y2="{(y+box_h/3):.2f}" stroke="#444" />')
        # box
        boxes.append(
            f'<rect x="{sx(v_q1):.2f}" y="{(y-box_h/2):.2f}" width="{(sx(v_q3)-sx(v_q1)):.2f}" height="{box_h:.2f}" fill="{color}" fill-opacity="0.20" stroke="{color}" />'
        )
        # median
        boxes.append(f'<line x1="{sx(v_med):.2f}" y1="{(y-box_h/2):.2f}" x2="{sx(v_med):.2f}" y2="{(y+box_h/2):.2f}" stroke="{color}" stroke-width="2" />')
        # label
        boxes.append(f'<text x="{margin_l-10}" y="{y+4:.2f}" text-anchor="end" font-size="12" fill="#111">{_svg_escape(label)}</text>')

    title_el = f'<text x="{margin_l}" y="20" font-size="14" font-weight="600" fill="#111">{_svg_escape(title)}</text>'
    x_label = f'<text x="{margin_l+plot_w/2:.2f}" y="{height-4}" text-anchor="middle" font-size="12" fill="#111">{_svg_escape(metric_label)}</text>'

    return "\n".join(
        [
            f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">',
            title_el,
            "\n".join(grid),
            "\n".join(boxes),
            x_label,
            "</svg>",
        ]
    )


def analyze_rows(rows: Sequence[Row], metric_name: str) -> Dict[str, Any]:
    rl = [r.rl for r in rows]
    sro = [r.sro for r in rows]
    metric = [r.congestion for r in rows]
    delta = [r.delta for r in rows]

    n = len(rows)
    neg = [r for r in rows if r.delta < 0]
    pos = [r for r in rows if r.delta > 0]

    q25 = _quantile_linear(metric, 0.25)
    q50 = _quantile_linear(metric, 0.50)
    q75 = _quantile_linear(metric, 0.75)

    corr = _corr_sample(metric, delta)
    intercept, slope = _linreg_y_on_x(metric, delta)
    metric_zero = (-intercept / slope) if (not math.isnan(intercept) and not math.isnan(slope) and slope != 0) else float("nan")

    # "guarantee" thresholds:
    # If EDD < min(EDD where delta<0), then RL>SRO holds for all such points in this sheet.
    # If EDD > max(EDD where delta>0), then RL<SRO holds for all such points in this sheet.
    min_metric_neg = min((r.congestion for r in neg), default=float("nan"))
    max_metric_pos = max((r.congestion for r in pos), default=float("nan"))

    bins = [
        ("Q1(low)", -float("inf"), q25),
        ("Q2", q25, q50),
        ("Q3", q50, q75),
        ("Q4(high)", q75, float("inf")),
    ]
    quartiles: List[Dict[str, Any]] = []
    for label, lo, hi in bins:
        subset = [r for r in rows if (r.congestion >= lo) and (r.congestion < hi or hi == float("inf"))]
        win = sum(1 for r in subset if r.delta < 0)  # RL < SRO
        lose = sum(1 for r in subset if r.delta > 0)  # RL > SRO
        total = win + lose
        win_rate = (win / total) if total else float("nan")
        quartiles.append(
            {
                "label": label,
                "n": total,
                "win": win,
                "lose": lose,
                "win_rate": win_rate,
                "metric_mean": _mean([r.congestion for r in subset]) if subset else float("nan"),
            }
        )

    summary = {
        "n": n,
        "rl_mean": _mean(rl),
        "rl_var_sample": _var_sample(rl),
        "rl_var_pop": _var_pop(rl),
        "sro_mean": _mean(sro),
        "sro_var_sample": _var_sample(sro),
        "sro_var_pop": _var_pop(sro),
        "count_rl_lt_sro": len(neg),
        "count_rl_gt_sro": len(pos),
        f"{metric_name}_mean_rl_lt_sro": _mean([r.congestion for r in neg]) if neg else float("nan"),
        f"{metric_name}_mean_rl_gt_sro": _mean([r.congestion for r in pos]) if pos else float("nan"),
        f"{metric_name}_q25": q25,
        f"{metric_name}_median": q50,
        f"{metric_name}_q75": q75,
        f"corr_{metric_name}_delta": corr,
        "reg_intercept": intercept,
        "reg_slope": slope,
        f"{metric_name}_delta_zero": metric_zero,
        f"low_congestion_all_rl_gt_sro_if_{metric_name}_lt": min_metric_neg,
        f"high_congestion_all_rl_lt_sro_if_{metric_name}_gt": max_metric_pos,
        "quartiles": quartiles,
    }
    return summary

def build_report(rows: Sequence[Row], metric_name: str) -> Tuple[str, Dict[str, Any]]:
    summary = analyze_rows(rows, metric_name)

    scatter = svg_scatter_metric_delta(rows, title=f"Scatter: {metric_name} vs (RL - SRO)", metric_label=metric_name)
    bars = svg_quartile_bars(rows, title=f"Counts by {metric_name} quartiles", metric_label=metric_name)
    box = svg_boxplot_metric_by_group(rows, title=f"{metric_name} distribution by (RL vs SRO)", metric_label=metric_name)

    def fmt(x: Any) -> str:
        if isinstance(x, (int,)):
            return str(x)
        if isinstance(x, float):
            if math.isnan(x) or math.isinf(x):
                return "NaN"
            if abs(x) >= 100:
                return f"{x:.2f}"
            return f"{x:.4f}"
        return _svg_escape(str(x))

    summary_rows = "\n".join(
        f"<tr><td>{_svg_escape(k)}</td><td style='text-align:right'>{fmt(v)}</td></tr>"
        for k, v in summary.items()
        if k != "quartiles"
    )
    quartile_rows = "\n".join(
        f"<tr><td>{_svg_escape(q['label'])}</td><td style='text-align:right'>{fmt(q['n'])}</td>"
        f"<td style='text-align:right'>{fmt(q['win'])}</td><td style='text-align:right'>{fmt(q['lose'])}</td>"
        f"<td style='text-align:right'>{fmt(100*q['win_rate'])}%</td></tr>"
        for q in (summary.get("quartiles") or [])
    )

    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>job_300: RL vs SRO vs EDD</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; margin: 18px; color: #111; }}
    h1 {{ font-size: 18px; margin: 0 0 10px 0; }}
    .note {{ color: #444; margin-bottom: 14px; }}
    .card {{ border: 1px solid #e6e6e6; border-radius: 10px; padding: 12px; margin: 12px 0; background: #fff; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
    td {{ padding: 6px 8px; border-bottom: 1px solid #f0f0f0; }}
    td:first-child {{ color: #333; width: 56%; }}
    .grid {{ display: grid; grid-template-columns: 1fr; gap: 12px; }}
    .svgwrap {{ overflow-x: auto; }}
    code {{ background: #f6f6f6; padding: 2px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>job_300：用 {_svg_escape(metric_name)} 分析 RL vs SRO</h1>
  <div class="note">
    结论复现：{_svg_escape(metric_name)} 越大，(RL - SRO) 越倾向为负（即 RL 更可能小于 SRO）。
    “保证区间”（基于该 sheet 数据）：当 <code>{_svg_escape(metric_name)} &lt; {fmt(min_metric_neg)}</code> 时全部是 <code>RL &gt; SRO</code>；
    当 <code>{_svg_escape(metric_name)} &gt; {fmt(max_metric_pos)}</code> 时全部是 <code>RL &lt; SRO</code>。
  </div>

  <div class="card">
    <div class="svgwrap">{scatter}</div>
  </div>
  <div class="card">
    <div class="svgwrap">{bars}</div>
  </div>
  <div class="card">
    <div class="svgwrap">{box}</div>
  </div>

  <div class="card">
    <h2 style="font-size:14px; margin: 0 0 10px 0;">Summary</h2>
    <table>
      {summary_rows}
    </table>
  </div>
  <div class="card">
    <h2 style="font-size:14px; margin: 0 0 10px 0;">Quartile win-rate (RL &lt; SRO)</h2>
    <table>
      <tr><td>Quartile</td><td style='text-align:right'>n</td><td style='text-align:right'>win</td><td style='text-align:right'>lose</td><td style='text-align:right'>win-rate</td></tr>
      {quartile_rows}
    </table>
  </div>
</body>
</html>
"""
    return html_doc, summary


def write_csv_metric(rows: Sequence[Row], metric_name: str, out_csv: str) -> None:
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["RL", metric_name, "SRO", "delta"])
        for r in rows:
            w.writerow([f"{r.rl:.10g}", f"{r.congestion:.10g}", f"{r.sro:.10g}", f"{r.delta:.10g}"])


def write_text(path: str, content: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def _fmt_num(x: Any, nd: int = 4) -> str:
    if isinstance(x, (int,)):
        return str(x)
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return "NaN"
        return f"{x:.{nd}f}"
    return str(x)


def write_summary_csv(analyses: Sequence[Tuple[str, Dict[str, Any]]], metric_name: str, out_csv: str) -> None:
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    headers = [
        "sheet",
        "n",
        f"corr_{metric_name}_delta",
        "reg_intercept",
        "reg_slope",
        f"{metric_name}_delta_zero",
        f"{metric_name}_q25",
        f"{metric_name}_median",
        f"{metric_name}_q75",
    ]
    # quartiles (fixed 4)
    for i in range(1, 5):
        headers += [f"Q{i}_n", f"Q{i}_win", f"Q{i}_lose", f"Q{i}_win_rate"]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for sheet, s in analyses:
            row = [
                sheet,
                s.get("n", ""),
                _fmt_num(s.get(f"corr_{metric_name}_delta", float("nan"))),
                _fmt_num(s.get("reg_intercept", float("nan"))),
                _fmt_num(s.get("reg_slope", float("nan"))),
                _fmt_num(s.get(f"{metric_name}_delta_zero", float("nan"))),
                _fmt_num(s.get(f"{metric_name}_q25", float("nan")), nd=2),
                _fmt_num(s.get(f"{metric_name}_median", float("nan")), nd=2),
                _fmt_num(s.get(f"{metric_name}_q75", float("nan")), nd=2),
            ]
            qs = s.get("quartiles") or []
            for i in range(4):
                q = qs[i] if i < len(qs) else {}
                row += [
                    q.get("n", ""),
                    q.get("win", ""),
                    q.get("lose", ""),
                    _fmt_num(q.get("win_rate", float("nan"))),
                ]
            w.writerow(row)


def svg_multi_job_quartile_winrates(
    analyses: Sequence[Tuple[str, Dict[str, Any]]],
    metric_label: str,
    width: int = 860,
    height: int = 260,
) -> str:
    """
    One compact figure: per sheet, 4 bars = quartile win-rate (win means RL<SRO).
    """
    margin_l, margin_r, margin_t, margin_b = 80, 20, 38, 42
    plot_w = width - margin_l - margin_r
    plot_h = height - margin_t - margin_b
    n_rows = max(1, len(analyses))
    row_h = plot_h / n_rows

    def sy_row(i: int, v: float) -> float:
        # v in [0,1], map within row panel
        y0 = margin_t + i * row_h
        return y0 + (1 - v) * (row_h * 0.72) + (row_h * 0.18)

    def sx(i: int, j: int) -> float:
        # j quartile 0..3
        per_row_w = plot_w
        group_w = per_row_w / 4
        return margin_l + j * group_w + 14

    elements: List[str] = []
    elements.append(
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
    )
    elements.append(f'<text x="{margin_l}" y="20" font-size="14" font-weight="600" fill="#111">Win-rate by {html.escape(metric_label)} quartiles (win = RL &lt; SRO)</text>')
    elements.append(f'<rect x="{margin_l}" y="{margin_t}" width="{plot_w}" height="{plot_h}" fill="white" stroke="#ccc" />')

    # global y grid (0, 0.5, 1)
    for gv in (0.0, 0.5, 1.0):
        y = margin_t + (1 - gv) * plot_h
        elements.append(f'<line x1="{margin_l}" y1="{y:.2f}" x2="{margin_l+plot_w}" y2="{y:.2f}" stroke="#eee" />')
        elements.append(f'<text x="{margin_l-8}" y="{y+4:.2f}" text-anchor="end" font-size="11" fill="#444">{gv:.1f}</text>')

    for i, (sheet, s) in enumerate(analyses):
        y0 = margin_t + i * row_h
        # row label
        elements.append(
            f'<text x="{margin_l-10}" y="{y0 + row_h*0.5:.2f}" text-anchor="end" font-size="12" fill="#111">{html.escape(sheet)}</text>'
        )
        # row separator
        if i:
            elements.append(f'<line x1="{margin_l}" y1="{y0:.2f}" x2="{margin_l+plot_w}" y2="{y0:.2f}" stroke="#f0f0f0" />')

        qs = s.get("quartiles") or []
        group_w = plot_w / 4
        for j in range(4):
            q = qs[j] if j < len(qs) else {}
            wr = q.get("win_rate", float("nan"))
            n = q.get("n", 0)
            if wr is None or math.isnan(wr):
                continue
            x = sx(i, j)
            w = max(1.0, group_w - 28)
            y_top = sy_row(i, wr)
            y_base = sy_row(i, 0.0)
            elements.append(
                f'<rect x="{x:.2f}" y="{y_top:.2f}" width="{w:.2f}" height="{(y_base-y_top):.2f}" fill="#1f77b4" fill-opacity="0.80" />'
            )
            elements.append(
                f'<text x="{(x+w/2):.2f}" y="{y_top-6:.2f}" text-anchor="middle" font-size="11" fill="#111">{wr*100:.0f}%</text>'
            )
            elements.append(
                f'<text x="{(x+w/2):.2f}" y="{y_base+14:.2f}" text-anchor="middle" font-size="10" fill="#555">n={n}</text>'
            )

    # x labels
    for j, lab in enumerate(["Q1", "Q2", "Q3", "Q4"]):
        x = margin_l + (j + 0.5) * (plot_w / 4)
        elements.append(f'<text x="{x:.2f}" y="{height-10}" text-anchor="middle" font-size="12" fill="#111">{lab}</text>')

    elements.append("</svg>")
    return "\n".join(elements)


def build_summary_report(analyses: Sequence[Tuple[str, Dict[str, Any]]], metric_name: str) -> str:
    fig = svg_multi_job_quartile_winrates(analyses, metric_label=metric_name)

    def td(x: Any, right: bool = True) -> str:
        style = "text-align:right" if right else ""
        if isinstance(x, float):
            if math.isnan(x) or math.isinf(x):
                s = "NaN"
            else:
                s = f"{x:.4f}" if abs(x) < 1000 else f"{x:.2f}"
        else:
            s = str(x)
        return f"<td style='{style}'>{html.escape(s)}</td>"

    rows_html = []
    for sheet, s in analyses:
        corr = s.get(f"corr_{metric_name}_delta", float("nan"))
        thr = s.get(f"{metric_name}_delta_zero", float("nan"))
        q25 = s.get(f"{metric_name}_q25", float("nan"))
        q50 = s.get(f"{metric_name}_median", float("nan"))
        q75 = s.get(f"{metric_name}_q75", float("nan"))
        qs = s.get("quartiles") or []
        row = [td(sheet, right=False), td(s.get("n", "")), td(corr), td(thr), td(q25), td(q50), td(q75)]
        for i in range(4):
            q = qs[i] if i < len(qs) else {}
            wr = q.get("win_rate", float("nan"))
            row.append(td(wr))
        rows_html.append("<tr>" + "".join(row) + "</tr>")

    table = f"""
    <table>
      <tr>
        <td>Sheet</td><td style='text-align:right'>n</td><td style='text-align:right'>corr({metric_name}, RL-SRO)</td>
        <td style='text-align:right'>threshold ({metric_name} @ delta=0)</td>
        <td style='text-align:right'>q25</td><td style='text-align:right'>median</td><td style='text-align:right'>q75</td>
        <td style='text-align:right'>Q1 win-rate</td><td style='text-align:right'>Q2 win-rate</td><td style='text-align:right'>Q3 win-rate</td><td style='text-align:right'>Q4 win-rate</td>
      </tr>
      {''.join(rows_html)}
    </table>
    """

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>RL vs SRO summary ({metric_name})</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, sans-serif; margin: 18px; color: #111; }}
    h1 {{ font-size: 18px; margin: 0 0 10px 0; }}
    .note {{ color: #444; margin-bottom: 14px; }}
    .card {{ border: 1px solid #e6e6e6; border-radius: 10px; padding: 12px; margin: 12px 0; background: #fff; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
    td {{ padding: 6px 8px; border-bottom: 1px solid #f0f0f0; }}
    .svgwrap {{ overflow-x: auto; }}
    code {{ background: #f6f6f6; padding: 2px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>最省力但有效的分析：3 个规模 × 1 个 proxy ({html.escape(metric_name)})</h1>
  <div class="note">
    建议选 <code>job_70</code>（训练规模）、<code>job_140</code>（中等）、<code>job_300</code>（最大）。
    指标：<code>corr({html.escape(metric_name)}, RL-SRO)</code> + 四分位 win-rate（win=RL&lt;SRO）；
    可选：线性拟合阈值（delta=0 的交点）。
  </div>
  <div class="card">
    <div class="svgwrap">{fig}</div>
  </div>
  <div class="card">
    {table}
  </div>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default="1results1.xlsx", help="Path to xlsx (default: 1results1.xlsx)")
    ap.add_argument("--sheet", default="job_300", help="Single sheet name (default: job_300)")
    ap.add_argument(
        "--sheets",
        default=None,
        help="Comma-separated sheet names (e.g. job_70,job_140,job_300). If set, runs a combined summary.",
    )
    ap.add_argument("--metric", default="EDD", choices=["EDD", "MS"], help="Use this column as congestion indicator")
    ap.add_argument("--out-html", default=None, help="Output HTML report path")
    ap.add_argument("--out-csv", default=None, help="Output CSV path")
    ap.add_argument("--summary-html", default=None, help="Combined summary HTML path (multi-sheet mode)")
    ap.add_argument("--summary-csv", default=None, help="Combined summary CSV path (multi-sheet mode)")
    args = ap.parse_args()

    metric_name = str(args.metric).strip()

    sheets: List[str]
    if args.sheets:
        sheets = [s.strip() for s in str(args.sheets).split(",") if s.strip()]
    else:
        sheets = [args.sheet]

    metric_slug = metric_name.lower()

    if len(sheets) > 1:
        analyses: List[Tuple[str, Dict[str, Any]]] = []
        for sh in sheets:
            rows = read_sheet_rl_metric_sro(args.xlsx, sh, metric_name)
            if not rows:
                raise SystemExit(f"No rows parsed for sheet {sh!r}.")
            sheet_slug = sh.replace("job_", "job").replace(" ", "_")
            out_csv = f"results/{sheet_slug}_rl_sro_{metric_slug}.csv"
            write_csv_metric(rows, metric_name, out_csv)
            analyses.append((sh, analyze_rows(rows, metric_name)))

        summary_csv = args.summary_csv or f"results/rl_sro_{metric_slug}_summary.csv"
        summary_html = args.summary_html or f"results/rl_sro_{metric_slug}_summary_report.html"
        write_summary_csv(analyses, metric_name, summary_csv)
        write_text(summary_html, build_summary_report(analyses, metric_name))

        print(f"Sheets: {', '.join(sheets)}")
        print(f"Metric: {metric_name}")
        print(f"Summary HTML: {summary_html}")
        print(f"Summary CSV:  {summary_csv}")
    else:
        sh = sheets[0]
        rows = read_sheet_rl_metric_sro(args.xlsx, sh, metric_name)
        if not rows:
            raise SystemExit("No rows parsed (check sheet name / file).")

        sheet_slug = sh.replace("job_", "job").replace(" ", "_")
        out_csv = args.out_csv or f"results/{sheet_slug}_rl_sro_{metric_slug}.csv"
        out_html = args.out_html or f"results/{sheet_slug}_rl_sro_{metric_slug}_report.html"

        write_csv_metric(rows, metric_name, out_csv)
        report, summary = build_report(rows, metric_name)
        write_text(out_html, report)

        # Also print the key numbers in console for quick check.
        print(f"Parsed rows: {summary['n']}")
        print(f"RL mean={summary['rl_mean']:.2f} var(sample)={summary['rl_var_sample']:.2f}")
        print(f"SRO mean={summary['sro_mean']:.2f} var(sample)={summary['sro_var_sample']:.2f}")
        print(f"Counts: RL<SRO={summary['count_rl_lt_sro']}, RL>SRO={summary['count_rl_gt_sro']}")
        print(f"corr({metric_name}, RL-SRO)={summary[f'corr_{metric_name}_delta']:.4f}")
        print(f"HTML: {out_html}")
        print(f"CSV:  {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
