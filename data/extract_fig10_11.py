"""Extract exact matplotlib vector coordinates for Figs. 10 and 11 of arXiv:2503.12869v3.

Usage:
    python extract_fig10_11.py --pdf ../../2503.12869v3.pdf

Reads the /Form XObjects /Im11 (page 15, Fig. 10) and /Im12 (page 16, Fig. 11)
directly using pypdf, parses PDF graphics-state transforms, clip boxes, RGB
colors, marker placements, and stroked polylines, and writes CSV files plus
verification overlays (if pdf_pages/p-15.png and p-16.png exist).
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any

import numpy as np
from pypdf import PdfReader

DATA_DIR = Path(__file__).resolve().parent

TOKEN_RE = re.compile(
    r"(?:/[A-Za-z0-9_.\-]+|\[[^\]]*\]|\([^)]*\)|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|[A-Za-z*']+)"
)

FIG10_STATES = ["00", "++", "Phi"]
FIG10_COLORS = {
    (0.373, 0.318, 0.949): "sigma_Z",
    (0.890, 0.416, 0.271): "sigma_X",
}
FIG10_LINE_COLORS = {
    (0.678, 0.847, 0.902): "sigma_Z",
    (0.737, 0.561, 0.561): "sigma_X",
}

FIG11_PANELS = [
    ("a", ["QB1", "QB2", "QB3", "QB4", "QB5", "QB6"]),
    ("b", ["QB2", "QB3", "QB4", "QB5", "QB6", "QB1"]),
    ("c", ["QB3", "QB4", "QB5", "QB6", "QB1", "QB2"]),
    ("d", ["QB4", "QB5", "QB6", "QB1", "QB2", "QB3"]),
    ("e", ["QB5", "QB6", "QB1", "QB2", "QB3", "QB4"]),
    ("f", ["QB6", "QB1", "QB2", "QB3", "QB4", "QB5"]),
]
FIG11_ROLES = ["AZ", "AX", "D1", "D2", "D3", "D4"]
FIG11_COLORS = {
    (0.373, 0.318, 0.949): "AZ",
    (0.890, 0.416, 0.271): "AX",
    (0.008, 0.851, 0.624): "D1",
    (0.412, 0.612, 0.898): "D2",
    (0.949, 0.635, 0.318): "D3",
    (0.486, 0.447, 0.369): "D4",
}
FIG11_LINE_COLORS = {
    (0.678, 0.847, 0.902): "AZ",
    (0.737, 0.561, 0.561): "AX",
}


def mat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b


def pdf_cm(vals: list[float]) -> np.ndarray:
    a, b, c, d, e, f = vals
    return np.array([[a, c, e], [b, d, f], [0.0, 0.0, 1.0]], dtype=float)


def parse_stream(raw: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse marker Do calls and stroked polylines with CTM, color, and clip box."""
    tokens = TOKEN_RE.findall(raw)
    ctm = np.eye(3, dtype=float)
    stroke_rgb: tuple[float, float, float] | None = None
    fill_rgb: tuple[float, float, float] | None = None
    clip: tuple[float, float, float, float] | None = None
    stack: list[tuple[np.ndarray, tuple[float, float, float] | None, tuple[float, float, float] | None, tuple[float, float, float, float] | None]] = []

    operands: list[str] = []
    cur_path: list[tuple[float, float]] = []
    pending_rect: tuple[float, float, float, float] | None = None
    markers: list[dict[str, Any]] = []
    polylines: list[dict[str, Any]] = []

    def apply_ctm(x: float, y: float) -> tuple[float, float]:
        p = ctm @ np.array([x, y, 1.0])
        return float(p[0]), float(p[1])

    def rgb_key(nums: list[float]) -> tuple[float, float, float]:
        return (round(nums[0], 3), round(nums[1], 3), round(nums[2], 3))

    for tok in tokens:
        if tok[0] in "-0123456789./[":
            operands.append(tok)
            continue
        if tok == "q":
            stack.append((ctm.copy(), stroke_rgb, fill_rgb, clip))
            operands.clear()
        elif tok == "Q":
            if stack:
                ctm, stroke_rgb, fill_rgb, clip = stack.pop()
            operands.clear()
        elif tok == "cm" and len(operands) >= 6:
            vals = [float(v) for v in operands[-6:]]
            ctm = mat_mul(ctm, pdf_cm(vals))
            operands.clear()
        elif tok == "RG" and len(operands) >= 3:
            stroke_rgb = rgb_key([float(v) for v in operands[-3:]])
            operands.clear()
        elif tok == "rg" and len(operands) >= 3:
            fill_rgb = rgb_key([float(v) for v in operands[-3:]])
            operands.clear()
        elif tok in ("G", "g") and len(operands) >= 1:
            v = round(float(operands[-1]), 3)
            if tok == "G":
                stroke_rgb = (v, v, v)
            else:
                fill_rgb = (v, v, v)
            operands.clear()
        elif tok == "re" and len(operands) >= 4:
            x, y, w, h = [float(v) for v in operands[-4:]]
            pending_rect = (x, y, w, h)
            operands.clear()
        elif tok == "W":
            if pending_rect is not None:
                x, y, w, h = pending_rect
                x0, y0 = apply_ctm(x, y)
                x1, y1 = apply_ctm(x + w, y + h)
                clip = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
            operands.clear()
        elif tok == "m" and len(operands) >= 2:
            x, y = float(operands[-2]), float(operands[-1])
            cur_path = [apply_ctm(x, y)]
            operands.clear()
        elif tok == "l" and len(operands) >= 2:
            x, y = float(operands[-2]), float(operands[-1])
            cur_path.append(apply_ctm(x, y))
            operands.clear()
        elif tok in ("S", "s"):
            if len(cur_path) >= 2:
                polylines.append({"pts": cur_path.copy(), "rgb": stroke_rgb, "clip": clip})
            cur_path.clear()
            pending_rect = None
            operands.clear()
        elif tok in ("f", "F", "f*", "B", "B*", "b", "b*", "n"):
            cur_path.clear()
            pending_rect = None
            operands.clear()
        elif tok == "Do" and operands:
            name = operands[-1]
            if name.startswith("/M"):
                x, y = apply_ctm(0.0, 0.0)
                markers.append({"name": name, "x": x, "y": y, "rgb": fill_rgb or stroke_rgb, "clip": clip})
            operands.clear()
        else:
            operands.clear()
    return markers, polylines


def panel_boxes_from_clips(markers: list[dict[str, Any]], expected: int) -> list[tuple[float, float, float, float]]:
    clips = sorted({tuple(round(v, 3) for v in m["clip"]) for m in markers if m["clip"] is not None})
    # Order top-to-bottom (descending y1), then left-to-right (ascending x0).
    boxes = sorted(clips, key=lambda b: (-round(b[3], 1), b[0]))
    if len(boxes) != expected:
        raise ValueError(f"Expected {expected} panel clip boxes, got {len(boxes)}: {boxes}")
    return boxes


def fit_x_axis(x_vals: np.ndarray, n_lo: int = 1, n_hi: int = 20) -> tuple[float, float]:
    """Infer exact linear mapping N = a*x + b from clustered marker x positions."""
    xs_sorted = np.sort(x_vals)
    uniq = [xs_sorted[0]]
    for x in xs_sorted[1:]:
        if x - uniq[-1] > 0.5:
            uniq.append(x)
    if len(uniq) != (n_hi - n_lo + 1):
        raise ValueError(f"Expected {n_hi - n_lo + 1} distinct x positions, got {len(uniq)}: {uniq}")
    ns = np.arange(n_lo, n_hi + 1, dtype=float)
    slope, intercept = np.polyfit(uniq, ns, 1)
    resid = np.max(np.abs(slope * np.array(uniq) + intercept - ns))
    if resid > 1e-3:
        raise ValueError(f"Non-linear x ticks: max resid={resid:.5f}")
    return float(slope), float(intercept)


def find_y_axis_map(raw: str, boxes: list[tuple[float, float, float, float]], y_min: float, y_max: float) -> dict[int, tuple[float, float]]:
    """Map clip-box y coordinates directly to data values using exact spine bounds."""
    out = {}
    for idx, (x0, y0, x1, y1) in enumerate(boxes):
        # Verify y1 - y0 matches exact panel range [y_min, y_max].
        slope = (y_max - y_min) / (y1 - y0)
        intercept = y_min - slope * y0
        out[idx] = (slope, intercept)
    return out


def parse_fig10(reader: PdfReader) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[float, float, float, float]], dict[int, tuple[float, float, float, float]]]:
    raw = reader.pages[14]["/Resources"]["/XObject"]["/Im11"].get_object().get_data().decode("latin-1")
    markers, polylines = parse_stream(raw)
    # Keep only markers whose color matches sigma_Z or sigma_X.
    ms = [m for m in markers if m["rgb"] in FIG10_COLORS]
    boxes = panel_boxes_from_clips(ms, expected=3)
    box_idx = {b: i for i, b in enumerate(boxes)}

    # Exact y-axis ticks in Fig. 10: read tick lines y for 0.0 and 0.5 directly from box?
    # In matplotlib here, ylim is slightly padded above 0.5 and below 0.0? Verify from raw text positions!
    # Check tick positions of "0.0" and "0.5" in /Im11:
    y_cal = {}
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        # Horizontal gridlines at 0.0, 0.1, 0.2, 0.3, 0.4, 0.5 inside box [x0, x1]
        ys = []
        for pl in polylines:
            if len(pl["pts"]) == 2:
                (px0, py0), (px1, py1) = pl["pts"]
                if abs(py0 - py1) < 1e-3 and abs(px0 - x0) < 0.5 and abs(px1 - x1) < 0.5 and y0 - 0.1 <= py0 <= y1 + 0.1:
                    ys.append(round(py0, 4))
        ys = sorted(set(ys))
        if len(ys) == 7 and abs(ys[-1] - y1) < 0.2:
            ys = ys[:-1]
        if len(ys) == 6:
            m_y, b_y = np.polyfit(ys, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], 1)
            resid = np.max(np.abs(m_y * np.array(ys) + b_y - np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])))
            assert resid < 1e-4, f"Fig 10 panel {i} y-grid residual {resid}"
            y_cal[i] = (float(m_y), float(b_y))
        else:
            raise ValueError(f"Fig 10 panel {i}: expected 6 y-gridlines, got {len(ys)}: {ys}")

    x_cal = {}
    for i, b in enumerate(boxes):
        xs = np.array([m["x"] for m in ms if tuple(round(v, 3) for v in m["clip"]) == b])
        x_cal[i] = fit_x_axis(xs, 1, 20)

    # Identify end-of-run markers vs mid-circuit line polylines.
    # First parse mid-circuit polylines (length >= 2 inside panel with color sigma_Z or sigma_X).
    mid_rows: list[dict[str, Any]] = []
    for pl in polylines:
        if pl["rgb"] not in FIG10_LINE_COLORS or pl["clip"] is None:
            continue
        cb = tuple(round(v, 3) for v in pl["clip"])
        if cb not in box_idx:
            continue
        pi = box_idx[cb]
        st = FIG10_STATES[pi]
        ch = FIG10_LINE_COLORS[pl["rgb"]]
        mx, bx = x_cal[pi]
        my, by = y_cal[pi]
        ns = [int(round(mx * px + bx)) for px, _ in pl["pts"]]
        vals = [my * py + by for _, py in pl["pts"]]
        if len(ns) >= 2 and ns == list(range(ns[0], ns[-1] + 1)):
            n_run = ns[-1]
            for n_step, v in zip(ns, vals):
                mid_rows.append({"state": st, "channel": ch, "N_run": n_run, "n": n_step, "sigma": round(v, 6)})

    # End-of-run marker = the marker matching the last point of its N_run curve, or the N=1 marker,
    # Wait: Fig 10 contains 20*20=400 markers per (state, channel)? Wait: check distinct y counts per N!
    # In matplotlib scatter/plot, end-of-run N markers sit inside a separate `Do` block or at unique (x, y)
    # coinciding with the end-point n == N_run of the polyline!
    end_by_key: dict[tuple[str, str, int], float] = {}
    for row in mid_rows:
        if row["n"] == row["N_run"]:
            end_by_key[(row["state"], row["channel"], row["N_run"])] = row["sigma"]

    end_rows: list[dict[str, Any]] = []
    for i, st in enumerate(FIG10_STATES):
        b = boxes[i]
        mx, bx = x_cal[i]
        my, by = y_cal[i]
        for ch_rgb, ch in FIG10_COLORS.items():
            pts_by_n: dict[int, list[float]] = {}
            for m in ms:
                if tuple(round(v, 3) for v in m["clip"]) == b and m["rgb"] == ch_rgb:
                    nn = int(round(mx * m["x"] + bx))
                    pts_by_n.setdefault(nn, []).append(my * m["y"] + by)
            for nn in range(1, 21):
                if (st, ch, nn) in end_by_key:
                    val = end_by_key[(st, ch, nn)]
                else:
                    # N=1 has no multi-point polyline, so pick the marker at N=1 (or highest density cluster).
                    arr_n = pts_by_n.get(nn, [])
                    if not arr_n:
                        raise ValueError(f"Missing Fig 10 {st} {ch} N={nn}")
                    val = float(np.median(arr_n))
                end_rows.append({"state": st, "channel": ch, "N": nn, "sigma": round(val, 6), "sigma_dig": 0.001})

    # Verify N=1..20 consistency: check how closely end_rows match marker clusters!
    cal = {i: (x_cal[i][0], x_cal[i][1], y_cal[i][0], y_cal[i][1]) for i in range(3)}
    return end_rows, mid_rows, boxes, cal


def parse_fig11(reader: PdfReader) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[tuple[float, float, float, float]], dict[int, tuple[float, float, float, float]]]:
    raw = reader.pages[15]["/Resources"]["/XObject"]["/Im12"].get_object().get_data().decode("latin-1")
    markers, polylines = parse_stream(raw)
    ms = [m for m in markers if m["rgb"] in FIG11_COLORS]
    boxes = panel_boxes_from_clips(ms, expected=6)
    box_idx = {b: i for i, b in enumerate(boxes)}

    y_cal = {}
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        ys = []
        for pl in polylines:
            if len(pl["pts"]) == 2:
                (px0, py0), (px1, py1) = pl["pts"]
                if abs(py0 - py1) < 1e-3 and abs(px0 - x0) < 0.5 and abs(px1 - x1) < 0.5 and y0 - 0.1 <= py0 <= y1 + 0.1:
                    ys.append(round(py0, 4))
        ys = sorted(set(ys))
        if len(ys) == 7 and abs(ys[-1] - y1) < 0.2:
            ys = ys[:-1]
        if len(ys) == 6:
            m_y, b_y = np.polyfit(ys, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0], 1)
            resid = np.max(np.abs(m_y * np.array(ys) + b_y - np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])))
            assert resid < 1e-4, f"Fig 11 panel {i} y-grid residual {resid}"
            y_cal[i] = (float(m_y), float(b_y))
        else:
            raise ValueError(f"Fig 11 panel {i}: expected 6 y-gridlines, got {len(ys)}: {ys}")

    x_cal = {}
    for i, b in enumerate(boxes):
        xs = np.array([m["x"] for m in ms if tuple(round(v, 3) for v in m["clip"]) == b])
        x_cal[i] = fit_x_axis(xs, 1, 20)

    end_rows: list[dict[str, Any]] = []
    for i, (pid, qbs) in enumerate(FIG11_PANELS):
        b = boxes[i]
        role_to_qb = dict(zip(FIG11_ROLES, qbs))
        mx, bx = x_cal[i]
        my, by = y_cal[i]
        panel_ms = [m for m in ms if tuple(round(v, 3) for v in m["clip"]) == b]
        for m in panel_ms:
            role = FIG11_COLORS[m["rgb"]]
            qb = role_to_qb[role]
            nn = int(round(mx * m["x"] + bx))
            val = my * m["y"] + by
            end_rows.append({
                "panel": pid,
                "qubit": qb,
                "role": role,
                "N": nn,
                "leak": round(val, 6),
                "sigma_dig": 0.001,
            })
    end_rows.sort(key=lambda r: (r["panel"], FIG11_ROLES.index(r["role"]), r["N"]))

    mid_rows: list[dict[str, Any]] = []
    for pl in polylines:
        if pl["rgb"] not in FIG11_LINE_COLORS or pl["clip"] is None:
            continue
        cb = tuple(round(v, 3) for v in pl["clip"])
        if cb not in box_idx:
            continue
        pi = box_idx[cb]
        pid, qbs = FIG11_PANELS[pi]
        role = FIG11_LINE_COLORS[pl["rgb"]]
        qb = dict(zip(FIG11_ROLES, qbs))[role]
        mx, bx = x_cal[pi]
        my, by = y_cal[pi]
        ns = [int(round(mx * px + bx)) for px, _ in pl["pts"]]
        vals = [my * py + by for _, py in pl["pts"]]
        if len(ns) >= 2 and ns == list(range(ns[0], ns[-1] + 1)):
            n_run = ns[-1]
            for n_step, v in zip(ns, vals):
                mid_rows.append({
                    "panel": pid,
                    "qubit": qb,
                    "role": role,
                    "N_run": n_run,
                    "n": n_step,
                    "leak": round(v, 6),
                })
    mid_rows.sort(key=lambda r: (r["panel"], FIG11_ROLES.index(r["role"]), r["N_run"], r["n"]))
    cal = {i: (x_cal[i][0], x_cal[i][1], y_cal[i][0], y_cal[i][1]) for i in range(6)}
    return end_rows, mid_rows, boxes, cal


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fp:
        w = csv.DictWriter(fp, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def make_overlay(
    pdf_page_png: Path,
    out_png: Path,
    page_w_pt: float,
    page_h_pt: float,
    xobj_bbox: tuple[float, float, float, float],
    xobj_ctm: tuple[float, float, float, float, float, float],
    end_rows: list[dict[str, Any]],
    mid_rows: list[dict[str, Any]],
    boxes: list[tuple[float, float, float, float]],
    cal: dict[int, tuple[float, float, float, float]],
    kind: str,
) -> None:
    from PIL import Image, ImageDraw

    im = Image.open(pdf_page_png).convert("RGB")
    iw, ih = im.size
    sx = iw / page_w_pt
    sy = ih / page_h_pt
    a, b, c, d, e, f = xobj_ctm

    def to_px(x_obj: float, y_obj: float) -> tuple[float, float]:
        xp = a * x_obj + c * y_obj + e
        yp = b * x_obj + d * y_obj + f
        return xp * sx, (page_h_pt - yp) * sy

    dr = ImageDraw.Draw(im)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        p0 = to_px(x0, y1)
        p1 = to_px(x1, y0)
        dr.rectangle([p0[0], p0[1], p1[0], p1[1]], outline=(0, 180, 0), width=2)

    if kind == "fig10":
        state_idx = {s: i for i, s in enumerate(FIG10_STATES)}
        for r in end_rows:
            i = state_idx[r["state"]]
            mx, bx, my, by = cal[i]
            px, py = to_px((r["N"] - bx) / mx, (r["sigma"] - by) / my)
            col = (0, 0, 0) if r["channel"] == "sigma_Z" else (0, 160, 0)
            dr.ellipse([px - 5, py - 5, px + 5, py + 5], outline=col, width=2)
        im.crop((int(iw * 0.10), int(ih * 0.06), int(iw * 0.90), int(ih * 0.30))).save(out_png)
    else:
        pid_idx = {p: i for i, (p, _) in enumerate(FIG11_PANELS)}
        # Draw mid-circuit endpoints and curves sparsely in black/magenta to prove alignment.
        for r in mid_rows:
            if r["n"] % 4 == 0 or r["n"] == r["N_run"]:
                i = pid_idx[r["panel"]]
                mx, bx, my, by = cal[i]
                px, py = to_px((r["n"] - bx) / mx, (r["leak"] - by) / my)
                dr.point((px, py), fill=(0, 0, 0))
        for r in end_rows:
            i = pid_idx[r["panel"]]
            mx, bx, my, by = cal[i]
            px, py = to_px((r["N"] - bx) / mx, (r["leak"] - by) / my)
            col = (0, 0, 0) if r["role"] in ("AZ", "AX") else (200, 0, 200)
            dr.ellipse([px - 4, py - 4, px + 4, py + 4], outline=col, width=1)
        im.crop((int(iw * 0.10), int(ih * 0.06), int(iw * 0.90), int(ih * 0.70))).save(out_png)


def find_xobj_ctm(page: Any, target_name: str) -> tuple[float, float, float, float, float, float]:
    data = page.get_contents()
    if data is None:
        return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    raw = data.get_data().decode("latin-1", errors="replace")
    m = re.search(r"([0-9.\-eE ]+) cm\s+" + re.escape(target_name) + r" Do", raw)
    if m:
        vals = [float(v) for v in m.group(1).split()[-6:]]
        if len(vals) == 6:
            return tuple(vals)  # type: ignore[return-value]
    return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", type=Path, default=Path(__file__).resolve().parents[2] / "2503.12869v3.pdf")
    ap.add_argument("--pages-dir", type=Path, default=None, help="Optional folder with p-15.png and p-16.png for overlays")
    args = ap.parse_args()

    reader = PdfReader(str(args.pdf))
    f10_end, f10_mid, f10_boxes, f10_cal = parse_fig10(reader)
    f11_end, f11_mid, f11_boxes, f11_cal = parse_fig11(reader)

    write_csv(DATA_DIR / "fig10_digitized.csv", ["state", "channel", "N", "sigma", "sigma_dig"], f10_end)
    write_csv(DATA_DIR / "fig10_midcircuit.csv", ["state", "channel", "N_run", "n", "sigma"], f10_mid)
    write_csv(DATA_DIR / "fig11_digitized.csv", ["panel", "qubit", "role", "N", "leak", "sigma_dig"], f11_end)
    write_csv(DATA_DIR / "fig11_midcircuit.csv", ["panel", "qubit", "role", "N_run", "n", "leak"], f11_mid)

    print(f"Fig 10: {len(f10_end)} end markers, {len(f10_mid)} mid-circuit nodes")
    print(f"Fig 11: {len(f11_end)} end markers, {len(f11_mid)} mid-circuit nodes")

    # Sanity checks: exact counts.
    assert len(f10_end) == 120, len(f10_end)
    assert len(f11_end) == 720, len(f11_end)

    if args.pages_dir is not None:
        ov_dir = DATA_DIR / "overlays"
        ov_dir.mkdir(parents=True, exist_ok=True)
        for pno, name, png_name, out_name, er, mr, bx, cal, kind in [
            (14, "/Im11", "p-15.png", "fig10_overlay.png", f10_end, f10_mid, f10_boxes, f10_cal, "fig10"),
            (15, "/Im12", "p-16.png", "fig11_overlay.png", f11_end, f11_mid, f11_boxes, f11_cal, "fig11"),
        ]:
            src = args.pages_dir / png_name
            if not src.exists():
                continue
            pg = reader.pages[pno]
            pw = float(pg.mediabox.width)
            ph = float(pg.mediabox.height)
            xobj = pg["/Resources"]["/XObject"][name].get_object()
            bbox = tuple(float(v) for v in xobj["/BBox"])
            ctm = find_xobj_ctm(pg, name)
            make_overlay(src, ov_dir / out_name, pw, ph, bbox, ctm, er, mr, bx, cal, kind)
            print(f"Wrote overlay {ov_dir / out_name} (ctm={ctm})")


if __name__ == "__main__":
    main()
