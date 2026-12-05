#!/usr/bin/env python3
"""Extract exact Hatta et al. (2021) and Shao et al. (2024) theory curves from vector PDFs."""

import json
import numpy as np
from pypdf import PdfReader
from pypdf.generic import ContentStream


def extract_curves_from_pdf(pdf_path: str, y_min: float, y_max: float, mapping: dict) -> dict:
    reader = PdfReader(pdf_path)
    cs = ContentStream(reader.pages[0].get_contents(), reader)
    ops = cs.operations

    rects = []
    for args, op in ops:
        if op == b"re":
            x, y, w, h = [float(z) for z in args]
            if 140 < w < 175 and 140 < h < 175 and y > 85:
                box = (round(x, 6), round(x + w, 6), round(y, 6), round(y + h, 6))
                if box not in rects:
                    rects.append(box)
    rects = sorted(rects, key=lambda b: b[0])

    # Verify major y-axis ticks on left edge of panel 0 (xl = rects[0][0])
    xl0 = rects[0][0]
    major_ticks_y = []
    for idx, (args, op) in enumerate(ops):
        if op == b"m" and idx + 1 < len(ops) and ops[idx + 1][1] == b"l":
            x0, y0 = [float(z) for z in args]
            x1, y1 = [float(z) for z in ops[idx + 1][0]]
            if abs(y0 - y1) < 1e-4 and abs(x0 - xl0) < 0.05 and (x1 - x0) > 4.0 and 89 < y0 < 251:
                val = y_min + (y_max - y_min) * (y0 - rects[0][2]) / (rects[0][3] - rects[0][2])
                major_ticks_y.append(round(val, 4))
    print(f"{pdf_path}: verified major y-ticks = {sorted(set(major_ticks_y))}")

    out = {}
    cur_color = None
    i = 0
    while i < len(ops):
        args, op = ops[i]
        if op == b"RG":
            cur_color = tuple(round(float(x), 2) for x in args)
        elif op == b"m" and cur_color in ((0.0, 0.0, 1.0), (0.0, 0.6, 1.0)):
            pts = [[float(x) for x in args]]
            j = i + 1
            while j < len(ops) and ops[j][1] == b"l":
                pts.append([float(x) for x in ops[j][0]])
                j += 1
            if len(pts) >= 5:
                arr = np.array(pts)
                x0 = arr[0, 0]
                panel_idx = min(range(3), key=lambda p: abs(x0 - rects[p][0]))
                xl, xr, yb, yt = rects[panel_idx]
                qt = 40.0 * (arr[:, 0] - xl) / (xr - xl)
                yv = y_min + (y_max - y_min) * (arr[:, 1] - yb) / (yt - yb)
                key = mapping[(panel_idx, cur_color)]
                out[key] = {
                    "qt": np.round(qt, 5).tolist(),
                    "val": np.round(yv, 6).tolist(),
                }
            i = j - 1
        i += 1
    return out


def main():
    import argparse, os, pathlib
    ap = argparse.ArgumentParser(description="Extract theory curves from CADI vector PDFs")
    ap.add_argument("--pdf-dir", default=os.environ.get("HIN24022_PDF_DIR", "./figures/results"))
    ap.add_argument("--out", default=str(pathlib.Path(__file__).resolve().parent / "data" / "theory_curves.json"))
    args = ap.parse_args()
    base = args.pdf_dir
    data = {}
    data.update(
        extract_curves_from_pdf(
            f"{base}/v2_theories.pdf",
            -0.1,
            0.9,
            {
                (0, (0.0, 0.0, 1.0)): "v2_hatta2021_R2",
                (0, (0.0, 0.6, 1.0)): "v2_shao2024_R2",
                (1, (0.0, 0.0, 1.0)): "v2_hatta2021_R4",
                (1, (0.0, 0.6, 1.0)): "v2_shao2024_R4",
                (2, (0.0, 0.0, 1.0)): "v2_hatta2021_R6",
                (2, (0.0, 0.6, 1.0)): "v2_shao2024_R6",
            },
        )
    )
    # Note: let's check [-0.3, 0.45] vs [-0.3, 0.5] via major ticks!
    data.update(
        extract_curves_from_pdf(
            f"{base}/v4_2021_theory.pdf",
            -0.3,
            0.45,
            {
                (0, (0.0, 0.0, 1.0)): "v4_hatta2021_R2",
                (1, (0.0, 0.0, 1.0)): "v4_hatta2021_R4",
                (2, (0.0, 0.0, 1.0)): "v4_hatta2021_R6",
            },
        )
    )
    out_path = args.out
    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    for k, v in data.items():
        qt_arr, val_arr = v["qt"], v["val"]
        print(f"  {k:20s}: N={len(qt_arr):3d}, QT=[{qt_arr[0]:.2f}, {qt_arr[-1]:.2f}], val=[{val_arr[0]:.4f}, {val_arr[-1]:.4f}]")


if __name__ == "__main__":
    main()
