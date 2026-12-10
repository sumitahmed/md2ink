"""Calibrate blank paper sheets (bordered_plain, ruled, or blank) and extract reference scans.

Reads settings from config.yaml, extracts pages from PDF/image inputs in paper/,
detects writing bounds / borders / horizontal ruled lines, optionally builds a 0°/180°
rotated sheet pool, saves paper_calibration.json, and emits visual verification overlays.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymupdf

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp")
GENERATED_SHEET_RE = re.compile(r"^sheet_\d+(?:_180)?\.png$", re.IGNORECASE)


def load_config(config_path: str) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "paths": {
            "paper_dir": "paper",
            "paper_calibration": "paper_calibration.json",
            "references_dir": "references",
            "output_dir": "output",
        },
        "paper": {
            "mode": "bordered_plain",
            "dpi": 250,
            "rotate_180_pool": True,
            "clean_dust": True,
            "target_paper_rgb": [224, 226, 229],
            "target_luminance_range": [222, 232],
            "blank_margins_px": {"left": 130, "right": 130, "top": 150, "bottom": 130},
            "ruled_line_snap": {"enabled": True, "baseline_offset_px": -4, "snap_strength": 0.88},
        },
    }
    if os.path.isfile(config_path):
        import yaml  # type: ignore

        with open(config_path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        for section in ("paths", "paper"):
            if isinstance(loaded.get(section), dict):
                cfg[section].update({k: v for k, v in loaded[section].items() if v is not None})
    return cfg


def extract_reference_pdfs(refs_dir: str, dpi: int = 200, max_pages_per_pdf: int = 6) -> List[str]:
    """Render any PDF files in references/ to PNGs so agents can inspect them visually."""
    created: List[str] = []
    if not os.path.isdir(refs_dir):
        return created
    for name in sorted(os.listdir(refs_dir)):
        if not name.lower().endswith(".pdf"):
            continue
        pdf_path = os.path.join(refs_dir, name)
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", os.path.splitext(name)[0]).strip("_") or "ref"
        doc = pymupdf.open(pdf_path)
        n_pages = len(doc)
        if n_pages <= max_pages_per_pdf:
            indices = list(range(n_pages))
        else:
            indices = sorted(set(int(round(i)) for i in np.linspace(0, n_pages - 1, max_pages_per_pdf)))
        for idx in indices:
            out_png = os.path.join(refs_dir, f"ref_{stem}_p{idx + 1:02d}.png")
            if not os.path.exists(out_png):
                pix = doc[idx].get_pixmap(dpi=dpi)
                pix.save(out_png)
                created.append(out_png)
                print(f"Extracted reference scan: {out_png} ({pix.width}x{pix.height})")
    return created


def collect_raw_sheets(paper_dir: str, dpi: int) -> List[str]:
    """Collect PDF pages and raw images from paper/ into paper/raw/sheet_XX.png."""
    raw_dir = os.path.join(paper_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    existing_raw = sorted(glob.glob(os.path.join(raw_dir, "sheet_*.png")))
    source_entries: List[str] = []
    for name in sorted(os.listdir(paper_dir)):
        if name.startswith(".") or GENERATED_SHEET_RE.match(name):
            continue
        full = os.path.join(paper_dir, name)
        if os.path.isfile(full) and (name.lower().endswith(".pdf") or name.lower().endswith(IMAGE_EXTS)):
            source_entries.append(full)

    if not source_entries and existing_raw:
        return existing_raw
    if not source_entries:
        raise FileNotFoundError(
            f"No blank paper PDF or image files found in '{paper_dir}/'. Place at least 1 blank sheet there first."
        )

    raw_paths: List[str] = []
    sheet_idx = 1
    for src in source_entries:
        if src.lower().endswith(".pdf"):
            doc = pymupdf.open(src)
            for page in doc:
                pix = page.get_pixmap(dpi=dpi)
                out_p = os.path.join(raw_dir, f"sheet_{sheet_idx:02d}.png")
                pix.save(out_p)
                raw_paths.append(out_p)
                sheet_idx += 1
        else:
            img = cv2.imread(src)
            if img is None:
                continue
            out_p = os.path.join(raw_dir, f"sheet_{sheet_idx:02d}.png")
            cv2.imwrite(out_p, img)
            raw_paths.append(out_p)
            sheet_idx += 1
    return raw_paths


def clean_and_normalize_sheet(raw_path: str, out_path: str, clean_dust: bool = True) -> Tuple[int, int]:
    """Clean tiny dust specks/hairs and normalize sheet tone while preserving real paper grain & lines."""
    img = cv2.imread(raw_path)
    if img is None:
        raise RuntimeError(f"Failed to read paper image: {raw_path}")
    h, w = img.shape[:2]

    # Blend out thin dark top scanner strip if present (top 12 px)
    top_med = float(np.median(img[:10]))
    body_med = float(np.median(img[int(h * 0.1):int(h * 0.9), int(w * 0.1):int(w * 0.9)]))
    if body_med - top_med > 22.0:
        img_f = img.astype(np.float32)
        ref_band = img_f[14:26, :, :].mean(axis=0, keepdims=True)
        for r in range(0, 14):
            alpha = r / 14.0
            img_f[r, :, :] = (1.0 - alpha) * ref_band[0] + alpha * img_f[r, :, :]
        img = np.clip(img_f, 0, 255).astype(np.uint8)

    if clean_dust:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mx, my = max(20, int(w * 0.05)), max(20, int(h * 0.04))
        roi = gray[my:h - my, mx:w - mx]
        bg = cv2.GaussianBlur(roi, (51, 51), 0)
        diff = bg.astype(np.int16) - roi.astype(np.int16)
        dust_bin = (diff >= 22).astype(np.uint8)
        mask_full = np.zeros((h, w), dtype=np.uint8)
        num_d, lbl_d, st_d, _ = cv2.connectedComponentsWithStats(dust_bin)
        for k in range(1, num_d):
            area = st_d[k, cv2.CC_STAT_AREA]
            bw, bh = st_d[k, cv2.CC_STAT_WIDTH], st_d[k, cv2.CC_STAT_HEIGHT]
            # Only remove compact isolated specks (never remove long borders or ruled lines)
            if 3 <= area <= 180 and bw < 28 and bh < 28:
                mask_full[my + st_d[k, cv2.CC_STAT_TOP]:my + st_d[k, cv2.CC_STAT_TOP] + bh,
                          mx + st_d[k, cv2.CC_STAT_LEFT]:mx + st_d[k, cv2.CC_STAT_LEFT] + bw] |= (
                    (lbl_d[st_d[k, cv2.CC_STAT_TOP]:st_d[k, cv2.CC_STAT_TOP] + bh,
                           st_d[k, cv2.CC_STAT_LEFT]:st_d[k, cv2.CC_STAT_LEFT] + bw] == k).astype(np.uint8) * 255
                )
        if np.any(mask_full):
            mask_full = cv2.dilate(mask_full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
            img = cv2.inpaint(img, mask_full, 3, cv2.INPAINT_TELEA)

    # Gentle white-balance & Lab chroma smoothing toward neutral pre-composite target (~195 BGR)
    target_bgr = np.array([200.0, 196.0, 194.0], dtype=np.float32)
    interior = img[int(h * 0.1):int(h * 0.9), int(w * 0.1):int(w * 0.9)]
    med_bgr = np.median(interior.reshape(-1, 3), axis=0).astype(np.float32)
    gains = np.clip(target_bgr / np.maximum(med_bgr, 1.0), 0.72, 1.35)
    balanced = np.clip(img.astype(np.float32) * gains[None, None, :], 0, 255).astype(np.uint8)
    cv2.imwrite(out_path, balanced)
    return w, h


def detect_borders_direct(img_path: str, fallback_margins: Dict[str, int]) -> Dict[str, float]:
    """Detect 4-sided hand-drawn or printed borders; fallback cleanly to margins if an edge is missing."""
    img_bgr = cv2.imread(img_path)
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (51, 51), 0)
    diff = np.clip(bg.astype(np.int16) - gray.astype(np.int16), 0, 255).astype(np.uint8)

    def find_v(x0: int, x1: int, default_x: float) -> Tuple[float, float]:
        band = diff[int(0.08 * h):int(0.92 * h), x0:x1]
        if band.size == 0:
            return default_x, default_x
        ys, xs = [], []
        n_chunks = 30
        ch = max(1, band.shape[0] // n_chunks)
        for k in range(n_chunks):
            y_s = k * ch
            sub = band[y_s:y_s + ch, :]
            if sub.size == 0:
                continue
            prof = np.mean(sub, axis=0)
            bc = int(np.argmax(prof))
            if prof[bc] > 0.35:
                xs.append(x0 + bc)
                ys.append(int(0.08 * h) + y_s + ch / 2.0)
        if len(xs) < 6:
            return default_x, default_x
        xa, ya = np.array(xs), np.array(ys)
        med = np.median(xa)
        keep = np.abs(xa - med) < 40
        if np.sum(keep) < 4:
            return default_x, default_x
        sl, ic = np.polyfit(ya[keep], xa[keep], 1)
        return float(sl * 0 + ic), float(sl * h + ic)

    def find_h(y0: int, y1: int, default_y: float) -> Tuple[float, float]:
        band = diff[y0:y1, int(0.08 * w):int(0.92 * w)]
        if band.size == 0:
            return default_y, default_y
        xs, ys = [], []
        n_chunks = 30
        cw = max(1, band.shape[1] // n_chunks)
        for k in range(n_chunks):
            x_s = k * cw
            sub = band[:, x_s:x_s + cw]
            if sub.size == 0:
                continue
            prof = np.mean(sub, axis=1)
            br = int(np.argmax(prof))
            if prof[br] > 0.35:
                ys.append(y0 + br)
                xs.append(int(0.08 * w) + x_s + cw / 2.0)
        if len(ys) < 6:
            return default_y, default_y
        xa, ya = np.array(xs), np.array(ys)
        med = np.median(ya)
        keep = np.abs(ya - med) < 40
        if np.sum(keep) < 4:
            return default_y, default_y
        sl, ic = np.polyfit(xa[keep], ya[keep], 1)
        return float(sl * 0 + ic), float(sl * w + ic)

    lt, lb = find_v(int(0.006 * w), int(0.11 * w), float(fallback_margins["left"] - 54))
    rt, rb = find_v(int(0.89 * w), int(0.996 * w), float(w - fallback_margins["right"] + 56))
    tl, tr = find_h(int(0.004 * h), int(0.07 * h), float(fallback_margins["top"] - 92))
    bl, br = find_h(int(0.93 * h), int(0.996 * h), float(h - fallback_margins["bottom"] + 80))
    return {"lt": lt, "lb": lb, "rt": rt, "rb": rb, "tl": tl, "tr": tr, "bl": bl, "br": br}


def detect_ruled_lines(img_path: str, safe_box: Dict[str, int]) -> Tuple[List[int], float, Optional[int]]:
    """Detect horizontal ruled lines and optional left vertical margin line inside ruled sheets."""
    img_bgr = cv2.imread(img_path)
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (15, 51), 0)
    diff = np.clip(bg.astype(np.float32) - gray.astype(np.float32), 0.0, 255.0)

    # Detect left vertical margin line (often red/pink/blue in 8%..22% width)
    margin_x: Optional[int] = None
    v_roi = diff[int(0.12 * h):int(0.88 * h), int(0.05 * w):int(0.24 * w)]
    if v_roi.size > 0:
        v_prof = np.mean(v_roi, axis=0)
        best_c = int(np.argmax(v_prof))
        if v_prof[best_c] > max(2.2, float(np.median(v_prof)) * 3.0):
            margin_x = int(0.05 * w) + best_c

    # Detect horizontal ruled lines across interior width
    x0 = max(int(0.15 * w), (margin_x + 24) if margin_x else safe_box["left"])
    x1 = min(int(0.92 * w), safe_box["right"])
    h_roi = diff[:, x0:x1]
    row_prof = np.mean(h_roi, axis=1)
    thresh = max(1.6, float(np.percentile(row_prof, 70)) + 2.2 * float(np.std(row_prof[row_prof < np.percentile(row_prof, 85)])))

    peaks: List[int] = []
    min_dist = max(28, int(h * 0.015))
    r = int(0.05 * h)
    while r < int(0.96 * h):
        if row_prof[r] > thresh:
            win_end = min(int(0.96 * h), r + min_dist // 2)
            local_r = r + int(np.argmax(row_prof[r:win_end]))
            if not peaks or (local_r - peaks[-1]) >= min_dist:
                peaks.append(local_r)
            r = local_r + min_dist // 2
        else:
            r += 1

    if len(peaks) >= 4:
        diffs = np.diff(peaks)
        med_pitch = float(np.median(diffs[(diffs >= 30) & (diffs <= 180)])) if np.any((diffs >= 30) & (diffs <= 180)) else 85.0
    else:
        med_pitch = 85.0

    return peaks, round(med_pitch, 1), margin_x


def make_sheet_entry(
    file_path: str,
    w: int,
    h: int,
    dpi: int,
    mode: str,
    borders: Dict[str, float],
    rot: int,
    blank_margins: Dict[str, int],
) -> dict:
    if mode == "blank":
        border_left = max(10, blank_margins["left"] - 54)
        border_right = min(w - 10, w - blank_margins["right"] + 56)
        border_top = max(10, blank_margins["top"] - 92)
        border_bottom = min(h - 10, h - blank_margins["bottom"] + 80)
        lt = lb = float(border_left)
        rt = rb = float(border_right)
        tl = tr = float(border_top)
        bl = br = float(border_bottom)
        safe_left = blank_margins["left"]
        safe_right = w - blank_margins["right"]
        safe_top = blank_margins["top"]
        safe_bottom = h - blank_margins["bottom"]
        p_tag_y = max(48, safe_top - 42)
    else:
        lt, lb = borders["lt"], borders["lb"]
        rt, rb = borders["rt"], borders["rb"]
        tl, tr = borders["tl"], borders["tr"]
        bl, br = borders["bl"], borders["br"]
        border_left = int(round(max(lt, lb)))
        border_right = int(round(min(rt, rb)))
        border_top = int(round(max(tl, tr)))
        border_bottom = int(round(min(bl, br)))

        tr_local_top = tl + (tr - tl) * ((border_right - 120) / float(max(w, 1)))
        p_tag_y = int(round(max(border_top, tr_local_top))) + 52
        safe_top = max(border_top + 92, p_tag_y + 42)
        safe_left = border_left + 54
        safe_right = border_right - 56
        safe_bottom = border_bottom - 80

    safe_box = {
        "left": int(safe_left),
        "right": int(safe_right),
        "top": int(safe_top),
        "bottom": int(safe_bottom),
        "width": int(safe_right - safe_left),
        "height": int(safe_bottom - safe_top),
    }

    entry: Dict[str, Any] = {
        "file": file_path.replace("\\", "/"),
        "rotation_deg": rot,
        "mode": mode,
        "width": w,
        "height": h,
        "dpi": dpi,
        "detected_border": {
            "left_x_top_to_bottom": [round(lt, 1), round(lb, 1)],
            "right_x_top_to_bottom": [round(rt, 1), round(rb, 1)],
            "top_y_left_to_right": [round(tl, 1), round(tr, 1)],
            "bottom_y_left_to_right": [round(bl, 1), round(br, 1)],
            "inner_box": {
                "left": int(border_left),
                "right": int(border_right),
                "top": int(border_top),
                "bottom": int(border_bottom),
            },
        },
        "safe_writing_box": safe_box,
        "page_label_anchor": {
            "x_right": int(border_right - 44),
            "y_baseline": int(p_tag_y),
        },
    }

    if mode == "ruled":
        ruled_ys, pitch, margin_x = detect_ruled_lines(file_path, safe_box)
        if margin_x is not None and margin_x + 28 > safe_box["left"]:
            safe_box["left"] = int(margin_x + 28)
            safe_box["width"] = int(safe_box["right"] - safe_box["left"])
        if ruled_ys:
            # Keep ruled lines inside safe writing area
            usable_ys = [y for y in ruled_ys if safe_box["top"] - 10 <= y <= safe_box["bottom"] + 10]
            if usable_ys:
                safe_box["top"] = int(max(border_top + 48, usable_ys[0] - int(pitch * 0.72)))
                safe_box["height"] = int(safe_box["bottom"] - safe_box["top"])
            entry["ruled_lines"] = usable_ys
            entry["ruled_pitch"] = pitch
            if margin_x is not None:
                entry["ruled_margin_x"] = int(margin_x)

    return entry


def save_calibration_preview(sheet_key: str, entry: dict, out_dir: str) -> str:
    vis = cv2.imread(entry["file"])
    b = entry["detected_border"]
    sb = entry["safe_writing_box"]
    pa = entry["page_label_anchor"]
    h, w = vis.shape[:2]

    if entry.get("mode") != "blank":
        cv2.line(vis, (int(b["left_x_top_to_bottom"][0]), 0), (int(b["left_x_top_to_bottom"][1]), h), (0, 0, 230), 2)
        cv2.line(vis, (int(b["right_x_top_to_bottom"][0]), 0), (int(b["right_x_top_to_bottom"][1]), h), (0, 0, 230), 2)
        cv2.line(vis, (0, int(b["top_y_left_to_right"][0])), (w, int(b["top_y_left_to_right"][1])), (0, 0, 230), 2)
        cv2.line(vis, (0, int(b["bottom_y_left_to_right"][0])), (w, int(b["bottom_y_left_to_right"][1])), (0, 0, 230), 2)

    cv2.rectangle(vis, (sb["left"], sb["top"]), (sb["right"], sb["bottom"]), (0, 190, 0), 3)
    cv2.circle(vis, (pa["x_right"], pa["y_baseline"]), 9, (255, 40, 40), -1)

    for ry in entry.get("ruled_lines", []):
        cv2.line(vis, (sb["left"], ry), (sb["right"], ry), (240, 160, 0), 1)

    os.makedirs(out_dir, exist_ok=True)
    out_p = os.path.join(out_dir, f"paper_calib_{sheet_key}.png")
    cv2.imwrite(out_p, vis)
    return out_p


def calibrate(config_path: str = "config.yaml", extract_refs: bool = True, save_previews: bool = True) -> None:
    cfg = load_config(config_path)
    paths = cfg["paths"]
    paper_cfg = cfg["paper"]

    paper_dir = paths["paper_dir"]
    refs_dir = paths["references_dir"]
    out_dir = paths["output_dir"]
    calib_path = paths["paper_calibration"]

    mode = str(paper_cfg.get("mode", "bordered_plain")).lower()
    if mode not in ("bordered_plain", "ruled", "blank"):
        raise ValueError(f"Invalid paper.mode '{mode}'. Expected: bordered_plain, ruled, or blank.")

    dpi = int(paper_cfg.get("dpi", 250))
    rotate_180 = bool(paper_cfg.get("rotate_180_pool", True))
    clean_dust = bool(paper_cfg.get("clean_dust", True))
    blank_margins = paper_cfg.get("blank_margins_px", {"left": 130, "right": 130, "top": 150, "bottom": 130})

    if extract_refs:
        extract_reference_pdfs(refs_dir, dpi=min(dpi, 220))

    raw_sheets = collect_raw_sheets(paper_dir, dpi=dpi)
    sheets_out: Dict[str, Any] = {}
    rotation_order: List[str] = []

    for idx, raw_p in enumerate(raw_sheets, 1):
        s_path = os.path.join(paper_dir, f"sheet_{idx}.png")
        w, h = clean_and_normalize_sheet(raw_p, s_path, clean_dust=clean_dust)
        borders = detect_borders_direct(s_path, blank_margins) if mode != "blank" else {}
        key_0 = f"sheet_{idx}_0"
        sheets_out[key_0] = make_sheet_entry(s_path, w, h, dpi, mode, borders, 0, blank_margins)
        rotation_order.append(key_0)

    if rotate_180:
        for idx in range(1, len(raw_sheets) + 1):
            src_p = os.path.join(paper_dir, f"sheet_{idx}.png")
            dst_p = os.path.join(paper_dir, f"sheet_{idx}_180.png")
            img = cv2.imread(src_p)
            rot_img = cv2.rotate(img, cv2.ROTATE_180)
            cv2.imwrite(dst_p, rot_img)
            h, w = rot_img.shape[:2]

            b0 = sheets_out[f"sheet_{idx}_0"]["detected_border"]
            lt0, lb0 = b0["left_x_top_to_bottom"]
            rt0, rb0 = b0["right_x_top_to_bottom"]
            tl0, tr0 = b0["top_y_left_to_right"]
            bl0, br0 = b0["bottom_y_left_to_right"]

            borders_180 = {
                "lt": (w - 1) - rb0,
                "lb": (w - 1) - rt0,
                "rt": (w - 1) - lb0,
                "rb": (w - 1) - lt0,
                "tl": (h - 1) - br0,
                "tr": (h - 1) - bl0,
                "bl": (h - 1) - tr0,
                "br": (h - 1) - tl0,
            }
            key_180 = f"sheet_{idx}_180"
            sheets_out[key_180] = make_sheet_entry(dst_p, w, h, dpi, mode, borders_180, 180, blank_margins)
            rotation_order.append(key_180)

    calib = {
        "mode": mode,
        "target_paper_rgb": paper_cfg.get("target_paper_rgb", [224, 226, 229]),
        "target_luminance_range": paper_cfg.get("target_luminance_range", [222, 232]),
        "rotation_order": rotation_order,
        "sheets": sheets_out,
    }
    with open(calib_path, "w", encoding="utf-8") as f:
        json.dump(calib, f, indent=2)
    print(f"Saved {calib_path} ({len(rotation_order)} calibrated sheet variants, mode={mode})")

    if save_previews:
        for skey in rotation_order:
            prev_p = save_calibration_preview(skey, sheets_out[skey], out_dir)
            print(f"  Calibration preview: {prev_p}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate paper sheets and extract reference scans.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml.")
    parser.add_argument("--no-extract-refs", action="store_true", help="Skip rendering PDFs in references/.")
    parser.add_argument("--no-previews", action="store_true", help="Skip saving calibration overlay PNGs.")
    args = parser.parse_args()
    calibrate(config_path=args.config, extract_refs=not args.no_extract_refs, save_previews=not args.no_previews)


if __name__ == "__main__":
    main()
