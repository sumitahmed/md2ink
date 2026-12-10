"""Normalize any inktype.cc / OpenType handwriting TTF into v1..v5 variants + PUA ligatures.

Reads user-specific glyph exclusions/repairs from font_overrides.json (never hardcoded),
normalizes baseline/x-height/cap-height/ascenders/descenders across all variants, generates
synthetic variants for high-frequency letters & punctuation, and renders
output/font_contact_sheet.png for visual auditing.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import shutil
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
from fontTools.ttLib.tables._g_l_y_f import GlyphCoordinates
from PIL import Image, ImageDraw, ImageFont

# Normalized target metric bands (at 1000 unitsPerEm; scaled proportionally if font UPM differs)
BASE_UPM = 1000.0
CAP_TARGET = 675.0
DIGIT_TARGET = 635.0
X_HEIGHT_TARGET = 380.0
ASCENDER_TARGET = 720.0
T_HEIGHT_TARGET = 555.0
I_STEM_TARGET = 375.0
I_DOT_TOP_TARGET = 560.0
BRACKET_Y_MIN = -110.0
BRACKET_Y_MAX = 700.0

VARIANT_BIAS = {1: 1.000, 2: 0.985, 3: 1.015}

LSB_LETTER = 15
RSB_LETTER = 15
LSB_LIGA = 13
RSB_LIGA = 13
LSB_CAP_DIGIT = 18
RSB_CAP_DIGIT = 18

GENERATED_SUFFIXES = ("_v1", "_v2", "_v3", "_v4", "_v5", "_ligas", "_alt", "_raw")

DEFAULT_OVERRIDES: Dict[str, Any] = {
    "excluded_ligatures": [],
    "variant_exclusions": {},
    "copy_glyphs": [],
    "replace_from_clean": [],
    "y_offsets": {},
    "scale_overrides": {},
    "liga_slice_overrides": {},
    "liga_scale_floors": {},
}

# Generic structural slice heuristics for x-height core estimation on common ligatures
GENERIC_X_SLICE = {
    "the": (0.64, 0.96),
    "Th": (0.62, 0.96),
    "he": (0.58, 0.96),
    "ha": (0.55, 0.96),
    "le": (0.48, 0.96),
    "de": (0.56, 0.96),
    "ed": (0.04, 0.44),
    "and": (0.04, 0.48),
    "nd": (0.04, 0.45),
    "al": (0.04, 0.48),
    "at": (0.04, 0.48),
    "ch": (0.04, 0.42),
    "st": (0.04, 0.42),
    "th": (0.64, 0.96),
    "te": (0.52, 0.96),
    "to": (0.54, 0.96),
    "for": (0.56, 0.96),
    "her": (0.50, 0.96),
    "ter": (0.42, 0.96),
    "ent": (0.04, 0.56),
    "ion": (0.36, 0.96),
    "tion": (0.48, 0.96),
}

GENERIC_ASC_LIGA_FLOORS = {
    "ll": 1.46,
    "fi": 1.46,
    "fl": 1.42,
    "ff": 1.42,
    "ffi": 1.42,
    "ffl": 1.42,
    "ti": 1.46,
    "tt": 1.42,
}

# Sample context words for contact-sheet ligature preview
LIGA_PREVIEW_WORDS: Dict[str, Tuple[str, str, str]] = {
    "tion": ("na", "tion", "al"),
    "and": ("st", "and", "s"),
    "ent": ("curr", "ent", "s"),
    "ffi": ("su", "ffi", "ce"),
    "ffl": ("ba", "ffl", "e"),
    "for": ("be", "for", "e"),
    "her": ("ot", "her", "s"),
    "ing": ("test", "ing", ""),
    "ion": ("reg", "ion", "s"),
    "ter": ("wa", "ter", "s"),
    "the": ("", "the", "m"),
    "Th": ("", "Th", "is"),
    "al": ("re", "al", "ly"),
    "an": ("m", "an", "y"),
    "ar": ("st", "ar", "t"),
    "as": ("p", "as", "s"),
    "at": ("st", "at", "e"),
    "ch": ("whi", "ch", ""),
    "co": ("de", "co", "de"),
    "de": ("co", "de", "d"),
    "ea": ("id", "ea", "l"),
    "ed": ("fix", "ed", ""),
    "ee": ("s", "ee", "n"),
    "en": ("op", "en", "s"),
    "er": ("pow", "er", ""),
    "es": ("us", "es", ""),
    "ff": ("o", "ff", "er"),
    "fi": ("de", "fi", "ne"),
    "fl": ("in", "fl", "ow"),
    "ft": ("le", "ft", ""),
    "ha": ("s", "ha", "pe"),
    "he": ("w", "he", "re"),
    "hi": ("w", "hi", "te"),
    "ic": ("log", "ic", "s"),
    "in": ("b", "in", "ary"),
    "is": ("th", "is", ""),
    "it": ("un", "it", "s"),
    "le": ("tab", "le", ""),
    "ll": ("ca", "ll", "ed"),
    "me": ("sa", "me", ""),
    "nd": ("fi", "nd", "s"),
    "ng": ("lo", "ng", ""),
    "nt": ("poi", "nt", "s"),
    "of": ("", "of", "ten"),
    "on": ("c", "on", "e"),
    "oo": ("l", "oo", "p"),
    "or": ("f", "or", "m"),
    "ou": ("f", "ou", "r"),
    "re": ("a", "re", "a"),
    "ri": ("p", "ri", "nt"),
    "ro": ("g", "ro", "w"),
    "se": ("ba", "se", "s"),
    "ss": ("pa", "ss", ""),
    "st": ("te", "st", ""),
    "te": ("no", "te", "s"),
    "th": ("pa", "th", ""),
    "ti": ("ra", "ti", "o"),
    "to": ("", "to", "p"),
    "tt": ("le", "tt", "er"),
    "ve": ("ga", "ve", ""),
}


def load_config(config_path: str) -> Dict[str, Any]:
    defaults = {
        "paths": {
            "fonts_dir": "fonts",
            "raw_font": "",
            "font_overrides": "font_overrides.json",
            "ligatures_json": "ligatures.json",
            "output_dir": "output",
        }
    }
    if os.path.isfile(config_path):
        import yaml  # type: ignore

        with open(config_path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        if isinstance(loaded.get("paths"), dict):
            defaults["paths"].update({k: v for k, v in loaded["paths"].items() if v is not None})
    return defaults


def resolve_raw_font(fonts_dir: str, configured_raw: str = "", cli_font: Optional[str] = None) -> str:
    if cli_font and os.path.isfile(cli_font):
        return cli_font
    if configured_raw and os.path.isfile(configured_raw):
        return configured_raw
    candidates = []
    for ext in ("*.ttf", "*.otf"):
        for p in sorted(glob.glob(os.path.join(fonts_dir, ext))):
            stem = os.path.splitext(os.path.basename(p))[0]
            if not any(stem.endswith(sfx) for sfx in GENERATED_SUFFIXES):
                candidates.append(p)
    if not candidates:
        raise FileNotFoundError(
            f"No source font found in '{fonts_dir}/'. Place your handwriting .ttf in '{fonts_dir}/' first."
        )
    return candidates[0]


def load_or_create_overrides(path: str) -> Dict[str, Any]:
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        merged = copy.deepcopy(DEFAULT_OVERRIDES)
        merged.update(data)
        return merged
    with open(path, "w", encoding="utf-8") as f:
        json.dump(DEFAULT_OVERRIDES, f, indent=2)
    return copy.deepcopy(DEFAULT_OVERRIDES)


def _ensure_raw_backup(src_font: str, fonts_dir: str) -> Tuple[str, str]:
    stem = os.path.splitext(os.path.basename(src_font))[0]
    raw_dir = os.path.join(fonts_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    raw_backup = os.path.join(raw_dir, f"{stem}_raw{os.path.splitext(src_font)[1]}")
    if not os.path.exists(raw_backup):
        shutil.copy2(src_font, raw_backup)
    return raw_backup, stem


def _unwrap_subtable(lookup, subtable):
    if lookup.LookupType == 7 and hasattr(subtable, "ExtSubTable"):
        return subtable.ExtSubTable, subtable.ExtensionLookupType
    return subtable, lookup.LookupType


def extract_gsub_tables(tt: TTFont) -> Tuple[Dict[str, list], List[Dict[str, str]]]:
    """Dynamically extract ligature rules and calt/salt SingleSubst alternate maps from GSUB."""
    liga_rules: Dict[str, list] = {}
    alt_maps: List[Dict[str, str]] = []
    if "GSUB" not in tt:
        return liga_rules, alt_maps

    gsub = tt["GSUB"].table
    if not gsub.FeatureList or not gsub.LookupList:
        return liga_rules, alt_maps

    liga_lookup_indices: Set[int] = set()
    alt_lookup_indices: List[int] = []
    for frec in gsub.FeatureList.FeatureRecord:
        tag = frec.FeatureTag
        if tag == "liga":
            liga_lookup_indices.update(frec.Feature.LookupListIndex)
        elif tag in ("calt", "salt"):
            for idx in frec.Feature.LookupListIndex:
                if idx not in alt_lookup_indices:
                    alt_lookup_indices.append(idx)

    # Also fallback to scanning all lookups if feature tags are non-standard
    for idx in sorted(liga_lookup_indices) if liga_lookup_indices else range(len(gsub.LookupList.Lookup)):
        lookup = gsub.LookupList.Lookup[idx]
        for st_raw in lookup.SubTable:
            st, ltype = _unwrap_subtable(lookup, st_raw)
            if ltype == 4 and hasattr(st, "ligatures"):
                for fg, llist in st.ligatures.items():
                    liga_rules.setdefault(fg, []).extend(llist)

    scan_alt = alt_lookup_indices if alt_lookup_indices else list(range(len(gsub.LookupList.Lookup)))
    for idx in scan_alt:
        lookup = gsub.LookupList.Lookup[idx]
        merged_map: Dict[str, str] = {}
        for st_raw in lookup.SubTable:
            st, ltype = _unwrap_subtable(lookup, st_raw)
            if ltype == 1 and hasattr(st, "mapping"):
                merged_map.update(st.mapping)
            elif ltype == 3 and hasattr(st, "alternates"):
                # AlternateSubst: pick first / second alternates if present
                for k, alts in st.alternates.items():
                    if alts:
                        merged_map[k] = alts[0]
        if merged_map:
            alt_maps.append(merged_map)

    return liga_rules, alt_maps


def _fix_bounds(glyph, coords: List[Tuple[int, int]]) -> None:
    glyph.coordinates = GlyphCoordinates(coords)
    xs = [x for x, _ in coords]
    ys = [y for _, y in coords]
    glyph.xMin, glyph.xMax = min(xs), max(xs)
    glyph.yMin, glyph.yMax = min(ys), max(ys)


def _transform_glyph_coords(
    glyph,
    hmtx_table,
    gname: str,
    y_fn,
    sx: float,
    min_lsb: int = LSB_LETTER,
    min_rsb: int = RSB_LETTER,
    lsb_scale: float = 0.55,
) -> None:
    if getattr(glyph, "numberOfContours", 0) <= 0 or not hasattr(glyph, "coordinates"):
        return

    coords = list(glyph.coordinates)
    old_x_min = min(x for x, _ in coords)
    new_coords = []
    for x, y in coords:
        nx = (x - old_x_min) * sx
        ny = y_fn(float(y))
        new_coords.append((int(round(nx)), int(round(ny))))

    old_adv, old_lsb = hmtx_table[gname]
    old_w = max(1, (glyph.xMax - glyph.xMin) if hasattr(glyph, "xMax") else 100)
    old_rsb = max(0, old_adv - old_lsb - old_w)

    target_lsb = min(min_lsb + 4, max(min_lsb, int(round(min(32, old_lsb) * lsb_scale * sx))))
    shifted_coords = [(x + target_lsb, y) for x, y in new_coords]
    _fix_bounds(glyph, shifted_coords)

    new_w = glyph.xMax - glyph.xMin
    target_rsb = min(min_rsb + 4, max(min_rsb, int(round(min(32, old_rsb) * lsb_scale * sx))))
    hmtx_table[gname] = (new_w + target_lsb + target_rsb, target_lsb)


def _compute_sy_sx(cur_h: float, target_h: float, is_scaled_variant: bool = False) -> Tuple[float, float]:
    sy = target_h / max(cur_h, 40.0)
    if is_scaled_variant:
        sx = max(0.78, min(1.58, sy ** 0.78))
    else:
        sx = max(0.76, min(1.32, sy ** 0.52))
    return sy, sx


def _lowest_hole_top(g) -> Optional[float]:
    if getattr(g, "numberOfContours", 0) < 2:
        return None
    coords = list(g.coordinates)
    c0_end = g.endPtsOfContours[0]
    start = c0_end + 1
    holes = []
    for end in g.endPtsOfContours[1:]:
        ys = [coords[k][1] for k in range(start, end + 1)]
        if ys:
            holes.append((min(ys), max(ys), 0.5 * (min(ys) + max(ys))))
        start = end + 1
    if not holes:
        return None
    holes.sort(key=lambda h: h[2])
    return float(holes[0][1])


def _boost_small_dot_contours(glyph, u_scale: float, min_dim: float = 82.0, boost: float = 1.28) -> None:
    if getattr(glyph, "numberOfContours", 0) < 2:
        return
    coords = list(glyph.coordinates)
    new_coords = list(coords)
    start = 0
    changed = False
    for end in glyph.endPtsOfContours:
        pts = coords[start:end + 1]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        cw = max(xs) - min(xs)
        ch_b = max(ys) - min(ys)
        if cw < min_dim * u_scale and ch_b < min_dim * u_scale and max(ys) > 300 * u_scale:
            cx = 0.5 * (min(xs) + max(xs))
            cy = 0.5 * (min(ys) + max(ys))
            for k in range(start, end + 1):
                px, py = coords[k]
                new_coords[k] = (int(round(cx + (px - cx) * boost)), int(round(cy + (py - cy) * boost)))
            changed = True
        start = end + 1
    if changed:
        _fix_bounds(glyph, new_coords)


def _normalize_single_glyph(
    tt: TTFont,
    gname: str,
    ch: str,
    variant_idx: int,
    is_small_capture: bool,
    u_scale: float,
    overrides: Dict[str, Any],
) -> None:
    glyf = tt["glyf"]
    hmtx = tt["hmtx"]
    g = glyf[gname]
    if getattr(g, "numberOfContours", 0) <= 0:
        return

    coords = list(g.coordinates)
    y_min = float(min(y for _, y in coords))
    y_max = float(max(y for _, y in coords))
    cur_h = max(20.0 * u_scale, y_max - y_min)

    vtag = f"v{variant_idx}"
    bias = VARIANT_BIAS.get(variant_idx, 1.0)
    round_overshoot = (-6.0 * u_scale) if ch in set("CGOSUcgeosa0235689") else 0.0

    # Optional user overrides from font_overrides.json
    y_off_map = overrides.get("y_offsets", {}).get(ch, {})
    extra_y_off = float(y_off_map.get(vtag, y_off_map.get("*", 0.0))) * u_scale
    sc_ov_map = overrides.get("scale_overrides", {}).get(ch, {})
    extra_scale = float(sc_ov_map.get(vtag, sc_ov_map.get("*", 1.0)))

    cap_t = CAP_TARGET * u_scale
    dig_t = DIGIT_TARGET * u_scale
    xh_t = X_HEIGHT_TARGET * u_scale
    asc_t = ASCENDER_TARGET * u_scale
    t_t = T_HEIGHT_TARGET * u_scale
    i_stem_t = I_STEM_TARGET * u_scale
    i_dot_t = I_DOT_TOP_TARGET * u_scale
    brk_min = BRACKET_Y_MIN * u_scale
    brk_max = BRACKET_Y_MAX * u_scale

    def sb(val: int) -> int:
        return max(1, int(round(val * u_scale)))

    if "A" <= ch <= "Z":
        target_h = cap_t * bias * extra_scale
        sy, sx = _compute_sy_sx(cur_h, target_h, is_small_capture)
        _transform_glyph_coords(
            g, hmtx, gname,
            lambda y: (y - y_min) * sy + round_overshoot + extra_y_off,
            sx, sb(LSB_CAP_DIGIT), sb(RSB_CAP_DIGIT),
        )
        return

    if "0" <= ch <= "9":
        target_h = dig_t * bias * extra_scale
        sy, sx = _compute_sy_sx(cur_h, target_h, is_small_capture)
        _transform_glyph_coords(
            g, hmtx, gname,
            lambda y: (y - y_min) * sy + round_overshoot + extra_y_off,
            sx, sb(LSB_CAP_DIGIT), sb(RSB_CAP_DIGIT),
        )
        return

    if ch in set("acemnorsuvwxz"):
        target_h = xh_t * bias * extra_scale
        sy, sx = _compute_sy_sx(cur_h, target_h, is_small_capture)
        _transform_glyph_coords(
            g, hmtx, gname,
            lambda y: (y - y_min) * sy + round_overshoot + extra_y_off,
            sx, sb(LSB_LETTER), sb(RSB_LETTER),
        )
        return

    if ch in ("b", "d", "h"):
        hole_top = _lowest_hole_top(g) if ch in ("b", "d") else None
        if hole_top is not None:
            bowl_top = hole_top + max(18.0 * u_scale, cur_h * 0.045)
        else:
            bowl_top = y_min + cur_h * (0.48 if variant_idx == 2 else 0.44)
        bowl_top = max(y_min + cur_h * 0.28, min(y_max - cur_h * 0.25, bowl_top))
        target_bowl = xh_t * 1.01 * bias * extra_scale
        target_top = asc_t * bias * extra_scale
        sy_bowl = target_bowl / (bowl_top - y_min)
        sy_stem = (target_top - target_bowl) / (y_max - bowl_top)
        sy_avg = (sy_bowl + sy_stem) * 0.5
        sx = max(0.78, min(1.55, sy_avg ** (0.78 if is_small_capture else 0.50)))

        def y_piece(y: float) -> float:
            if y <= bowl_top:
                return (y - y_min) * sy_bowl + extra_y_off
            return target_bowl + (y - bowl_top) * sy_stem + extra_y_off

        _transform_glyph_coords(g, hmtx, gname, y_piece, sx, sb(LSB_LETTER), sb(RSB_LETTER))
        return

    if ch == "i" and g.numberOfContours >= 2:
        start = 0
        ctrs = []
        for end in g.endPtsOfContours:
            pts_y = [coords[k][1] for k in range(start, end + 1)]
            ctrs.append((min(pts_y), max(pts_y)))
            start = end + 1
        stem_min, stem_max = min(ctrs, key=lambda c: c[0])
        stem_h = max(40.0 * u_scale, float(stem_max - stem_min))
        sy_stem = (i_stem_t * bias * extra_scale) / stem_h
        top_dots = [c for c in ctrs if c[0] > stem_min + stem_h * 0.5]
        sx = max(0.82, min(1.55, sy_stem ** (0.78 if is_small_capture else 0.52)))
        if top_dots and y_max > stem_max + 20 * u_scale:
            dot_min = float(min(c[0] for c in top_dots))
            new_stem_top = i_stem_t * bias * extra_scale
            new_dot_bot = max(
                new_stem_top + 65.0 * u_scale,
                min(new_stem_top + 135.0 * u_scale, new_stem_top + (dot_min - stem_max) * sy_stem * 0.85),
            )
            dot_scale = (i_dot_t * bias - new_dot_bot) / max(30.0 * u_scale, float(y_max - dot_min))

            def y_i(y: float) -> float:
                if y <= stem_max:
                    return (y - stem_min) * sy_stem + extra_y_off
                return new_dot_bot + (y - dot_min) * dot_scale + extra_y_off

            _transform_glyph_coords(g, hmtx, gname, y_i, sx, sb(22), sb(22))
        else:
            _transform_glyph_coords(g, hmtx, gname, lambda y: (y - stem_min) * sy_stem + extra_y_off, sx, sb(22), sb(22))
        _boost_small_dot_contours(g, u_scale, min_dim=85.0, boost=1.28)
        return

    if ch in ("k", "l"):
        target_h = asc_t * bias * extra_scale
        sy, sx = _compute_sy_sx(cur_h, target_h, is_small_capture)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + extra_y_off, sx, sb(LSB_LETTER), sb(RSB_LETTER))
        return
    if ch == "f":
        target_h = (asc_t + 40.0 * u_scale) * bias * extra_scale
        sy, sx = _compute_sy_sx(cur_h, target_h, is_small_capture)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy - 50.0 * u_scale + extra_y_off, sx, sb(LSB_LETTER), sb(RSB_LETTER))
        return
    if ch == "t":
        target_h = t_t * bias * extra_scale
        sy, sx = _compute_sy_sx(cur_h, target_h, is_small_capture)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + extra_y_off, sx, sb(LSB_LETTER), sb(RSB_LETTER))
        return

    desc_bots = {"g": -230.0, "p": -175.0, "q": -205.0, "y": -215.0, "j": -85.0}
    if ch in desc_bots:
        target_top = (i_dot_t + 15.0 * u_scale) * bias if ch == "j" else xh_t * 1.02 * bias
        target_bot = desc_bots[ch] * u_scale
        sy, sx = _compute_sy_sx(cur_h, (target_top - target_bot) * extra_scale, is_small_capture)
        pad_x = sb(LSB_LETTER + (2 if ch in ("p", "j") else 0))
        _transform_glyph_coords(g, hmtx, gname, lambda y: target_top - (y_max - y) * sy + extra_y_off, sx, pad_x, pad_x)
        return

    if ch in ("(", "[", "{"):
        sy, sx = _compute_sy_sx(cur_h, brk_max - brk_min, is_small_capture)
        sx = min(sx, 1.04)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + brk_min + extra_y_off, sx, sb(76), sb(98))
        return
    if ch in (")", "]", "}"):
        sy, sx = _compute_sy_sx(cur_h, brk_max - brk_min, is_small_capture)
        sx = min(sx, 1.04)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + brk_min + extra_y_off, sx, sb(96), sb(76))
        return

    if ch == ".":
        sy, sx = _compute_sy_sx(cur_h, 92.0 * u_scale, is_small_capture)
        sx = max(sx, 1.35)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + extra_y_off, sx, sb(44), sb(34))
        return
    if ch == ",":
        sy, sx = _compute_sy_sx(cur_h, 200.0 * u_scale, is_small_capture)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy - 80.0 * u_scale + extra_y_off, sx, sb(22), sb(28))
        return
    if ch == ";":
        sy, sx = _compute_sy_sx(cur_h, 450.0 * u_scale, is_small_capture)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy - 75.0 * u_scale + extra_y_off, sx, sb(24), sb(28))
        return
    if ch == ":":
        sy, sx = _compute_sy_sx(cur_h, 350.0 * u_scale, is_small_capture)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + 18.0 * u_scale + extra_y_off, sx, sb(30), sb(30))
        return
    if ch == "!":
        sy, sx = _compute_sy_sx(cur_h, 610.0 * u_scale, is_small_capture)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + extra_y_off, sx, sb(30), sb(30))
        return
    if ch == "?":
        sy, sx = _compute_sy_sx(cur_h, 650.0 * u_scale, is_small_capture)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + extra_y_off, sx, sb(28), sb(28))
        return
    if ch == "-":
        cy = (y_min + y_max) * 0.5
        _transform_glyph_coords(g, hmtx, gname, lambda y: y - cy + 250.0 * u_scale + extra_y_off, 1.0, sb(34), sb(34))
        return
    if ch == "/":
        sy, sx = _compute_sy_sx(cur_h, 585.0 * u_scale, is_small_capture)
        sx = min(sx, 1.02)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy - 42.0 * u_scale + extra_y_off, sx, sb(10), sb(10))
        return
    if ch == "&":
        sy, sx = _compute_sy_sx(cur_h, cap_t * 0.94 * bias, is_small_capture)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy - 10.0 * u_scale + extra_y_off, sx, sb(16), sb(16))
        return
    if ch == "%":
        if g.numberOfContours >= 3:
            start = 0
            ctrs = []
            for end in g.endPtsOfContours:
                pts = coords[start:end + 1]
                xs_c = [p[0] for p in pts]
                ys_c = [p[1] for p in pts]
                ctrs.append((start, end, max(ys_c) - min(ys_c), float(np.mean(xs_c)), float(np.mean(ys_c))))
                start = end + 1
            slash_idx = max(range(len(ctrs)), key=lambda idx: ctrs[idx][2])
            s0, e0, sh, _, _ = ctrs[slash_idx]
            slash_ymin = float(min(coords[k][1] for k in range(s0, e0 + 1)))
            slash_xmin = float(min(coords[k][0] for k in range(s0, e0 + 1)))
            sy_s = dig_t / max(40.0 * u_scale, sh)
            sx_s = max(0.85, sy_s * 0.92)
            slash_w = (max(coords[k][0] for k in range(s0, e0 + 1)) - slash_xmin) * sx_s
            other_idxs = sorted([idx for idx in range(len(ctrs)) if idx != slash_idx], key=lambda idx: ctrs[idx][4], reverse=True)
            new_pts = list(coords)
            for k in range(s0, e0 + 1):
                new_pts[k] = (int(round(130.0 * u_scale + (coords[k][0] - slash_xmin) * sx_s)), int(round((coords[k][1] - slash_ymin) * sy_s)))
            targets = [(78.0 * u_scale, 515.0 * u_scale), (130.0 * u_scale + slash_w + 52.0 * u_scale, 118.0 * u_scale)]
            for t_i, c_idx in enumerate(other_idxs[:2]):
                cs, ce, _, mx, my = ctrs[c_idx]
                tx, ty = targets[t_i]
                for k in range(cs, ce + 1):
                    new_pts[k] = (int(round(tx + (coords[k][0] - mx) * 1.65)), int(round(ty + (coords[k][1] - my) * 1.65)))
            _fix_bounds(g, new_pts)
            min_x = min(p[0] for p in new_pts)
            shifted = [(p[0] - min_x + sb(26), p[1]) for p in new_pts]
            _fix_bounds(g, shifted)
            hmtx[gname] = ((g.xMax - g.xMin) + sb(52), sb(26))
        else:
            sy, sx = _compute_sy_sx(cur_h, dig_t, is_small_capture)
            _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + extra_y_off, sx, sb(26), sb(26))
        return
    if ch == "'":
        sy, sx = _compute_sy_sx(cur_h, 170.0 * u_scale, is_small_capture)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + 485.0 * u_scale + extra_y_off, sx, sb(24), sb(24))
        return
    if ch == '"':
        sy, sx = _compute_sy_sx(cur_h, 205.0 * u_scale, is_small_capture)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + 465.0 * u_scale + extra_y_off, sx, sb(26), sb(26))
        return

    if ch in ("+", "=", "→", "×", "÷", "±", "<", ">"):
        cy = (y_min + y_max) * 0.5
        _transform_glyph_coords(g, hmtx, gname, lambda y: y - cy + 285.0 * u_scale + extra_y_off, 1.0, sb(42), sb(42))
        return
    if ch in ("Δ", "Ω", "∑"):
        sy, sx = _compute_sy_sx(cur_h, 610.0 * u_scale)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + extra_y_off, sx, sb(34), sb(34))
        return
    if ch in ("π", "θ"):
        sy, sx = _compute_sy_sx(cur_h, 450.0 * u_scale)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + extra_y_off, sx, sb(32), sb(32))
        return
    if ch == "λ":
        sy, sx = _compute_sy_sx(cur_h, 670.0 * u_scale)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy + extra_y_off, sx, sb(30), sb(30))
        return
    if ch == "μ":
        sy, sx = _compute_sy_sx(cur_h, 570.0 * u_scale)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy - 155.0 * u_scale + extra_y_off, sx, sb(30), sb(30))
        return
    if ch == "∫":
        sy, sx = _compute_sy_sx(cur_h, 770.0 * u_scale)
        _transform_glyph_coords(g, hmtx, gname, lambda y: (y - y_min) * sy - 85.0 * u_scale + extra_y_off, sx, sb(36), sb(36))
        return


class _MaskPolyPen(BasePen):
    def __init__(self, gs, scale: float, ox: float, oy: float):
        super().__init__(gs)
        self.s, self.ox, self.oy = scale, ox, oy
        self.polys: List[List[Tuple[float, float]]] = []
        self.cur: List[Tuple[float, float]] = []

    def _pt(self, p):
        return (self.ox + p[0] * self.s, self.oy - p[1] * self.s)

    def _moveTo(self, p):
        if len(self.cur) >= 2:
            self.polys.append(self.cur)
        self.cur = [self._pt(p)]

    def _lineTo(self, p):
        self.cur.append(self._pt(p))

    def _qCurveToOne(self, p1, p2):
        p0, c1, c2 = self.cur[-1], self._pt(p1), self._pt(p2)
        for t in (0.25, 0.5, 0.75, 1.0):
            mt = 1.0 - t
            self.cur.append((
                mt * mt * p0[0] + 2 * mt * t * c1[0] + t * t * c2[0],
                mt * mt * p0[1] + 2 * mt * t * c1[1] + t * t * c2[1],
            ))

    def _closePath(self):
        if len(self.cur) >= 2:
            self.polys.append(self.cur)
        self.cur = []

    def _endPath(self):
        if len(self.cur) >= 2:
            self.polys.append(self.cur)
        self.cur = []


def _estimate_liga_baseline_and_scale(
    tt: TTFont,
    gname: str,
    seq: str,
    u_scale: float,
    overrides: Dict[str, Any],
) -> Tuple[float, float, float]:
    glyf = tt["glyf"]
    g = glyf[gname]
    if getattr(g, "numberOfContours", 0) <= 0:
        return 0.0, 1.0, 1.0

    x0, y0, x1, y1 = float(g.xMin), float(g.yMin), float(g.xMax), float(g.yMax)
    w = max(1.0, x1 - x0)
    h = max(20.0 * u_scale, y1 - y0)

    slice_map = dict(GENERIC_X_SLICE)
    slice_map.update(overrides.get("liga_slice_overrides", {}))
    floor_map = dict(GENERIC_ASC_LIGA_FLOORS)
    floor_map.update(overrides.get("liga_scale_floors", {}))

    if seq in ("ll", "fl", "ffl", "ffi", "ff", "fi"):
        offsets = {"ll": 0.0, "fl": 0.0, "fi": 28.0, "ff": 46.0, "ffi": 38.0, "ffl": 65.0}
        yb = y0 + offsets.get(seq, 0.0) * u_scale
        sy = floor_map.get(seq, 1.42)
        return yb, sy, sy

    if seq in ("tt", "ti"):
        return y0, floor_map.get(seq, 1.42), floor_map.get(seq, 1.42)

    s_draw = 0.5 / u_scale
    pen = _MaskPolyPen(tt.getGlyphSet(), s_draw, 40.0 - x0 * s_draw, 450.0)
    tt.getGlyphSet()[gname].draw(pen)
    polys = []
    for p in pen.polys:
        if len(p) < 3:
            continue
        pa = np.array(p, dtype=np.int32)
        py_min_raw = (450.0 - pa[:, 1].max()) / s_draw
        px_w_raw = (pa[:, 0].max() - pa[:, 0].min()) / s_draw
        area_raw = abs(cv2.contourArea(pa)) / (s_draw * s_draw)
        if "i" in seq and area_raw < 4800 * (u_scale ** 2) and py_min_raw > y0 + h * 0.40 and px_w_raw < 82 * u_scale:
            continue
        polys.append(pa)

    img = np.zeros((750, max(120, int(w * s_draw) + 100)), dtype=np.uint8)
    if polys:
        cv2.fillPoly(img, polys, 255)

    fs, fe = slice_map.get(seq, (0.04, 0.96))
    cx0 = int(40.0 + w * s_draw * fs)
    cx1 = max(cx0 + 4, int(40.0 + w * s_draw * fe))
    ys, _ = np.where(img[:, cx0:cx1] > 0)
    if len(ys) < 10:
        ys, _ = np.where(img > 0)
    if len(ys) < 4:
        sy = max(1.0, (X_HEIGHT_TARGET * u_scale) / h)
        return y0, sy, sy

    fy = (450.0 - ys) / s_draw
    if seq in ("th", "Th"):
        yb = float(np.percentile(fy, 2))
        xh_h = max(140.0 * u_scale, float(np.percentile(fy, 60 if seq == "Th" else 70) - yb))
        sy = max(1.18, min(1.60, (375.0 * u_scale) / xh_h))
        return yb, sy, sy

    yb = float(np.percentile(fy, 2))
    yt = float(np.percentile(fy, 98))
    core_h = max(120.0 * u_scale, yt - yb)
    sy = max(1.15, min(1.62, (X_HEIGHT_TARGET * u_scale) / core_h))
    if seq in floor_map:
        sy = max(sy, float(floor_map[seq]))
    return yb, sy, sy


def _mutate_glyph_outline(tt_dst: TTFont, gname_dst: str, tt_src: TTFont, ch: str, mode: int, u_scale: float) -> None:
    """Create a subtly deformed vector outline variant (curve/slant/tail tweak) from a normalized glyph."""
    cm_src = tt_src.getBestCmap()
    if ord(ch) not in cm_src:
        return
    gn_src = cm_src[ord(ch)]
    g_src = copy.deepcopy(tt_src["glyf"][gn_src])
    if getattr(g_src, "numberOfContours", 0) <= 0 or not hasattr(g_src, "coordinates"):
        return
    _, lsb_src = tt_src["hmtx"][gn_src]

    coords = list(g_src.coordinates)
    xs = [p[0] for p in coords]
    ys = [p[1] for p in coords]
    x_min, x_max = float(min(xs)), float(max(xs))
    y_min, y_max = float(min(ys)), float(max(ys))
    w = max(1.0, x_max - x_min)
    h = max(1.0, y_max - y_min)

    mutated = []
    for px, py in coords:
        xn = (px - x_min) / w
        yn = (py - y_min) / h
        dx, dy = 0.0, 0.0
        nx, ny = float(px - x_min), float(py)

        if ch == "r":
            if mode in (1, 3):
                nx *= 1.07
                dx = 0.082 * ny + 22.0 * u_scale * (xn ** 1.45) - (18.0 * u_scale * (0.45 - xn) if xn < 0.45 else 0.0)
                dy = -20.0 * u_scale * math.sin(math.pi * xn) if yn > 0.48 else 0.0
            else:
                nx *= 0.89
                dx = -0.052 * ny + (18.0 * u_scale * (0.48 - xn) if xn < 0.48 else 0.0)
                dy = (18.0 * u_scale * math.sin(math.pi * xn) if yn > 0.55 else 0.0) + (20.0 * u_scale * max(0.0, xn - 0.68) / 0.32 if yn < 0.44 else 0.0)
        elif ch == "t":
            if mode in (1, 3):
                dx = 0.055 * ny + (18.0 * u_scale * max(0.0, xn - 0.35) if yn < 0.30 else 0.0)
                dy = (20.0 + 12.0 * (xn - 0.5)) * u_scale if 0.36 <= yn <= 0.76 else 0.0
            else:
                nx *= 0.92
                dx = -0.040 * ny
                dy = (-18.0 + 10.0 * (0.5 - xn)) * u_scale if 0.36 <= yn <= 0.76 else (18.0 * u_scale * max(0.0, yn - 0.78) / 0.22)
        elif ch == "s":
            if mode in (1, 3):
                dx = 0.055 * ny + (18.0 * u_scale * yn if yn > 0.55 else -10.0 * u_scale * (1.0 - yn))
                dy = 12.0 * u_scale * math.sin(math.pi * yn)
            else:
                nx *= 0.91
                dx = -0.036 * ny + (16.0 * u_scale * (1.0 - yn) if yn < 0.48 else 0.0)
                dy = -12.0 * u_scale * math.sin(math.pi * xn) if yn < 0.35 else 0.0
        elif ch == "e":
            if mode in (1, 3):
                dx = 0.050 * ny + (18.0 * u_scale * max(0.0, xn - 0.70) if yn < 0.38 else 0.0)
                dy = 16.0 * u_scale * max(0.0, yn - 0.52) / 0.48
            elif mode in (2, 4):
                nx *= 0.92
                dx = -0.036 * ny
                dy = -12.0 * u_scale * math.sin(math.pi * xn) if yn < 0.45 else 10.0 * u_scale * (xn - 0.5)
            else:
                nx *= 1.03
                dx = 0.020 * ny
                dy = 8.0 * u_scale * math.sin(math.pi * yn)
        elif ch in ("h", "p", "w"):
            if mode in (1, 3):
                nx *= 1.05
                dx = 0.050 * ny
                dy = 16.0 * u_scale * math.sin(math.pi * xn) if yn > 0.45 else 0.0
            else:
                nx *= 0.92
                dx = -0.042 * ny
                dy = -14.0 * u_scale * math.sin(math.pi * xn) if yn < 0.55 else 0.0
        elif ch == "&":
            if mode in (1, 3):
                nx *= 1.04
                dx = 0.060 * ny + (14.0 * u_scale * xn if yn > 0.5 else 0.0)
                dy = 18.0 * u_scale * (yn - 0.4)
            else:
                nx *= 0.94
                dx = -0.045 * ny
                dy = -16.0 * u_scale * math.sin(math.pi * xn) if yn < 0.5 else 10.0 * u_scale * (yn - 0.5)
        elif ch == "/":
            if mode == 1:
                dx = -0.062 * ny - 12.0 * u_scale * math.sin(math.pi * yn)
                dy = 20.0 * u_scale * (yn - 0.5)
            elif mode == 2:
                dx = 0.064 * ny + 12.0 * u_scale * math.sin(math.pi * yn)
                dy = -20.0 * u_scale * (yn - 0.5)
            elif mode == 3:
                nx *= 0.92
                dx = -0.036 * ny
                dy = 16.0 * u_scale * yn - 18.0 * u_scale
            else:
                nx *= 1.06
                dx = 0.044 * ny
                dy = -14.0 * u_scale * (1.0 - yn) + 16.0 * u_scale
        elif ch == ":":
            if mode in (1, 3):
                dy = (18.0 if yn > 0.5 else -14.0) * u_scale
                dx = 0.052 * ny
            else:
                dy = (-14.0 if yn > 0.5 else 12.0) * u_scale
                dx = -0.042 * ny
                nx *= 0.93
        elif ch == ".":
            s_dot = 1.07 if mode in (1, 3) else 0.93
            nx *= s_dot
            dy = (6.0 * u_scale if mode == 1 else -6.0 * u_scale) + (ny - y_min) * (s_dot - 1.0)
        elif ch == ",":
            dx = (0.058 if mode in (1, 3) else -0.045) * (ny - y_min)
            dy = (-12.0 if mode in (1, 3) else 10.0) * u_scale * (1.0 - yn)
        elif ch == "-":
            if mode in (1, 3):
                nx *= 1.07
                dy = (12.0 * (xn - 0.5) + 7.0 * math.sin(math.pi * xn)) * u_scale
            else:
                nx *= 0.92
                dy = (-14.0 * (xn - 0.5) - 6.0 * math.sin(math.pi * xn)) * u_scale
        elif ch in ("(", ")"):
            sign_b = 1.0 if ch == "(" else -1.0
            if mode in (1, 3):
                dx = 0.046 * ny + sign_b * 14.0 * u_scale * math.sin(math.pi * yn)
                dy = 14.0 * u_scale * (yn - 0.5)
            else:
                dx = -0.038 * ny - sign_b * 12.0 * u_scale * math.sin(math.pi * yn)
                dy = -14.0 * u_scale * (yn - 0.5)
        else:
            # Generic gentle slant & width perturbation for any digit/letter
            if mode in (0, 1, 3):
                nx *= 1.03
                dx = 0.032 * ny
                dy = 10.0 * u_scale * math.sin(math.pi * xn)
            else:
                nx *= 0.95
                dx = -0.026 * ny
                dy = -8.0 * u_scale * math.sin(math.pi * xn)

        mutated.append((int(round(nx + dx + lsb_src)), int(round(ny + dy))))

    _fix_bounds(g_src, mutated)
    tt_dst["glyf"][gname_dst] = g_src
    new_w = g_src.xMax - g_src.xMin
    tt_dst["hmtx"][gname_dst] = (new_w + int(lsb_src) * 2, int(lsb_src))


def _copy_normalized_glyph(tt_dst: TTFont, tt_src: TTFont, ch: str, scale: float = 1.0) -> None:
    cm_src = tt_src.getBestCmap()
    cm_dst = tt_dst.getBestCmap()
    if ord(ch) not in cm_src or ord(ch) not in cm_dst:
        return
    gs = cm_src[ord(ch)]
    gd = cm_dst[ord(ch)]
    g_copy = copy.deepcopy(tt_src["glyf"][gs])
    if scale != 1.0 and getattr(g_copy, "numberOfContours", 0) > 0:
        coords = [(int(round(x * scale)), int(round(y * scale))) for x, y in g_copy.coordinates]
        _fix_bounds(g_copy, coords)
    tt_dst["glyf"][gd] = g_copy
    adv, lsb = tt_src["hmtx"][gs]
    tt_dst["hmtx"][gd] = (int(round(adv * scale)), int(round(lsb * scale)))


def render_contact_sheet(
    out_path: str,
    variant_paths: Dict[str, str],
    liga_path: str,
    lig_meta: Dict[str, dict],
    lookup_order: List[str],
    overrides: Dict[str, Any],
) -> None:
    """Render output/font_contact_sheet.png showing v1..v5 variants and all active ligatures."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    size = 56
    fonts: Dict[str, ImageFont.FreeTypeFont] = {}
    for tag in ("v1", "v2", "v3", "v4", "v5"):
        if tag in variant_paths and os.path.isfile(variant_paths[tag]):
            fonts[tag] = ImageFont.truetype(variant_paths[tag], size)
    fl = ImageFont.truetype(liga_path, size) if os.path.isfile(liga_path) else fonts["v1"]

    tt_v1 = TTFont(variant_paths["v1"])
    cmap_v1 = tt_v1.getBestCmap()
    base_chars = list("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789.:;!?()-'/&%+,=\"")
    extra_syms = [c for c in ("Δ", "Ω", "θ", "λ", "π", "∑", "∫", "→", "×", "÷", "±", "μ") if ord(c) in cmap_v1]
    all_chars = [c for c in base_chars if ord(c) in cmap_v1] + extra_syms

    cols = 6
    cw, ch_c = 275, 102
    rows_chars = (len(all_chars) + cols - 1) // cols

    cols_lig = 5
    cw_lig, ch_lig = 330, 92
    rows_lig = max(1, (len(lookup_order) + cols_lig - 1) // cols_lig) if lookup_order else 0

    header_h = 88
    sec1_h = 44 + rows_chars * ch_c
    sec2_h = (52 + rows_lig * ch_lig) if lookup_order else 48
    total_w = max(cols * cw, cols_lig * cw_lig) + 40
    total_h = header_h + sec1_h + sec2_h + 30

    img = Image.new("RGB", (total_w, total_h), (250, 250, 252))
    draw = ImageDraw.Draw(img)

    title = f"Font Contact Sheet  |  Chars: {len(all_chars)}  |  Variants: {', '.join(sorted(fonts.keys()))}  |  Active Ligatures: {len(lookup_order)}"
    draw.text((20, 18), title, fill=(20, 24, 34))
    excl_l = ", ".join(overrides.get("excluded_ligatures", [])) or "none"
    excl_v = json.dumps(overrides.get("variant_exclusions", {}))
    draw.text((20, 44), f"Overrides -> excluded_ligatures: [{excl_l}]  |  variant_exclusions: {excl_v}", fill=(95, 40, 40))
    draw.line([(20, 72), (total_w - 20, 72)], fill=(210, 214, 222), width=2)

    # Section 1: Character Variants (v1..v5)
    draw.text((20, header_h + 6), "1. Character Variants (v1, v2, v3, v4, v5)  --  Red = excluded in font_overrides.json", fill=(30, 50, 100))
    var_excl = overrides.get("variant_exclusions", {})
    y_sec1 = header_h + 36
    v_tags = [t for t in ("v1", "v2", "v3", "v4", "v5") if t in fonts]

    for idx, ch in enumerate(all_chars):
        r, c = divmod(idx, cols)
        x0, y0 = 20 + c * cw, y_sec1 + r * ch_c
        by = y0 + 70
        xh_px = int(by - size * 0.38)
        cap_px = int(by - size * 0.675)
        draw.rectangle([x0, y0, x0 + cw - 10, y0 + ch_c - 6], outline=(232, 235, 242), width=1)
        draw.line([(x0 + 4, by), (x0 + cw - 14, by)], fill=(195, 205, 232), width=1)
        draw.line([(x0 + 4, xh_px), (x0 + cw - 14, xh_px)], fill=(230, 232, 240), width=1)
        draw.line([(x0 + 4, cap_px), (x0 + cw - 14, cap_px)], fill=(238, 228, 228), width=1)
        draw.text((x0 + 6, y0 + 4), repr(ch)[1:-1], fill=(150, 35, 35))

        excl_for_ch = set(var_excl.get(ch, []))
        cx = x0 + 28
        for vt in v_tags:
            # v4/v5 only cover sparse glyphs (still check cmap)
            tt_vt = TTFont(variant_paths[vt]) if vt in ("v4", "v5") else None
            if tt_vt is not None and ord(ch) not in tt_vt.getBestCmap():
                continue
            col = (190, 45, 45) if vt in excl_for_ch else (14, 34, 92)
            draw.text((cx, by), ch, font=fonts[vt], fill=col, anchor="ls")
            draw.text((cx, y0 + 4), vt, fill=(130, 136, 150))
            cx += 44

    # Section 2: Active Ligatures in context
    y_sec2 = y_sec1 + rows_chars * ch_c + 16
    draw.line([(20, y_sec2 - 8), (total_w - 20, y_sec2 - 8)], fill=(210, 214, 222), width=2)
    if lookup_order:
        draw.text((20, y_sec2 + 2), "2. Active Ligatures Inline Context (Red = ligature glyph; Blue = surrounding single letters)", fill=(30, 50, 100))
        y_grid2 = y_sec2 + 34
        f2 = fonts.get("v2", fonts["v1"])
        for idx, seq in enumerate(lookup_order):
            r, c = divmod(idx, cols_lig)
            x0, y0 = 20 + c * cw_lig, y_grid2 + r * ch_lig
            by = y0 + 64
            xh_px = int(by - size * 0.38)
            draw.rectangle([x0, y0, x0 + cw_lig - 10, y0 + ch_lig - 6], outline=(232, 235, 242), width=1)
            draw.line([(x0 + 4, by), (x0 + cw_lig - 14, by)], fill=(195, 205, 232), width=1)
            draw.line([(x0 + 4, xh_px), (x0 + cw_lig - 14, xh_px)], fill=(230, 232, 240), width=1)
            pre, lig_s, post = LIGA_PREVIEW_WORDS.get(seq, ("", seq, ""))
            draw.text((x0 + 6, y0 + 4), f"{seq}  ({pre}{lig_s}{post})", fill=(120, 35, 35))
            cx = float(x0 + 18)
            for ch in pre:
                draw.text((cx, by), ch, font=fonts["v1"], fill=(14, 34, 92), anchor="ls")
                cx += fonts["v1"].getlength(ch) - 1.0
            pua = lig_meta[seq]["char"]
            draw.text((cx, by), pua, font=fl, fill=(175, 28, 48), anchor="ls")
            cx += fl.getlength(pua) - 1.0
            for ch in post:
                draw.text((cx, by), ch, font=f2, fill=(14, 34, 92), anchor="ls")
                cx += f2.getlength(ch) - 1.0
    else:
        draw.text((20, y_sec2 + 6), "2. Active Ligatures: none found in source font GSUB 'liga' table.", fill=(110, 110, 120))

    img.save(out_path)
    print(f"Saved font contact sheet: {out_path}")


def build_normalized_fonts(config_path: str = "config.yaml", cli_font: Optional[str] = None) -> None:
    cfg = load_config(config_path)
    paths = cfg["paths"]
    fonts_dir = paths["fonts_dir"]
    out_dir = paths.get("output_dir", "output")
    overrides_path = paths.get("font_overrides", "font_overrides.json")
    ligatures_json_path = paths.get("ligatures_json", "ligatures.json")

    src_font = resolve_raw_font(fonts_dir, paths.get("raw_font", ""), cli_font)
    raw_backup, stem = _ensure_raw_backup(src_font, fonts_dir)
    overrides = load_or_create_overrides(overrides_path)

    tt_raw = TTFont(raw_backup)
    if "glyf" not in tt_raw:
        raise RuntimeError(
            f"Font '{src_font}' does not contain a TrueType 'glyf' table (CFF/OTF outlines are not directly supported). "
            "Export a TrueType .ttf font (e.g. from inktype.cc)."
        )

    upm = float(tt_raw["head"].unitsPerEm)
    u_scale = upm / BASE_UPM

    liga_rules, alt_maps = extract_gsub_tables(tt_raw)
    v2_map = alt_maps[0] if len(alt_maps) >= 1 else {}
    v3_map = alt_maps[1] if len(alt_maps) >= 2 else {}
    cmap_raw = dict(tt_raw.getBestCmap() or {})
    rev_cmap = {g: chr(cp) for cp, g in cmap_raw.items()}

    v_paths = {
        "v1": os.path.join(fonts_dir, f"{stem}_v1.ttf"),
        "v2": os.path.join(fonts_dir, f"{stem}_v2.ttf"),
        "v3": os.path.join(fonts_dir, f"{stem}_v3.ttf"),
        "v4": os.path.join(fonts_dir, f"{stem}_v4.ttf"),
        "v5": os.path.join(fonts_dir, f"{stem}_v5.ttf"),
    }
    liga_font_path = os.path.join(fonts_dir, f"{stem}_ligas.ttf")

    # Build v1, v2, v3 normalized fonts
    for v_idx in (1, 2, 3):
        vkey = f"v{v_idx}"
        tt_v = copy.deepcopy(tt_raw)
        if v_idx in (2, 3):
            v_map = v2_map if v_idx == 2 else v3_map
            for subtable in tt_v["cmap"].tables:
                subtable.ensureDecompiled()
                if hasattr(subtable, "cmap"):
                    for cp, main_g in list(subtable.cmap.items()):
                        if main_g in v_map:
                            subtable.cmap[cp] = v_map[main_g]
                        elif v_idx == 3 and main_g in v2_map and chr(cp) in ("?", ",", "-", '"', "(", ")"):
                            subtable.cmap[cp] = v2_map[main_g]

        cur_cmap = tt_v.getBestCmap() or {}
        normalized_g: Set[str] = set()
        for cp, gname in sorted(cur_cmap.items()):
            if gname in normalized_g:
                continue
            normalized_g.add(gname)
            ch = chr(cp)
            is_small = gname in v2_map.values()
            eff_variant = 2 if (gname in v2_map.values()) else (3 if gname in v3_map.values() else 1)
            _normalize_single_glyph(tt_v, gname, ch, eff_variant, is_small, u_scale, overrides)

        tt_v["hhea"].ascent = int(round(820 * u_scale))
        tt_v["hhea"].descent = int(round(-250 * u_scale))
        tt_v["OS/2"].sTypoAscender = int(round(820 * u_scale))
        tt_v["OS/2"].sTypoDescender = int(round(-250 * u_scale))
        tt_v["OS/2"].sCapHeight = int(round(CAP_TARGET * u_scale))
        tt_v["OS/2"].sxHeight = int(round(X_HEIGHT_TARGET * u_scale))
        tt_v["OS/2"].usWinAscent = int(round(920 * u_scale))
        tt_v["OS/2"].usWinDescent = int(round(300 * u_scale))
        tt_v.save(v_paths[vkey])
        print(f"Saved normalized variant font {vkey}: {v_paths[vkey]}")

    # Reload v1..v3 to apply user overrides (copy_glyphs, replace_from_clean) & synthesize punctuation/symbol variants
    tt_pool = {k: TTFont(v_paths[k]) for k in ("v1", "v2", "v3")}

    for item in overrides.get("copy_glyphs", []):
        ch = str(item.get("char", ""))
        src_v = str(item.get("from", "v1"))
        dst_v = str(item.get("to", "v2"))
        sc = float(item.get("scale", 1.0))
        if len(ch) == 1 and src_v in tt_pool and dst_v in tt_pool:
            _copy_normalized_glyph(tt_pool[dst_v], tt_pool[src_v], ch, scale=sc)

    for item in overrides.get("replace_from_clean", []):
        ch = str(item.get("char", ""))
        src_v = str(item.get("from", "v2"))
        dst_v = str(item.get("to", "v1"))
        mode = int(item.get("mode", 0))
        if len(ch) == 1 and src_v in tt_pool and dst_v in tt_pool:
            cm_dst = tt_pool[dst_v].getBestCmap()
            if ord(ch) in cm_dst:
                _mutate_glyph_outline(tt_pool[dst_v], cm_dst[ord(ch)], tt_pool[src_v], ch, mode=mode, u_scale=u_scale)

    # Ensure symbols/punctuation & basic letters have distinct variants in v2/v3 even if raw font lacked calt
    cm1 = tt_pool["v1"].getBestCmap()
    cm2 = tt_pool["v2"].getBestCmap()
    cm3 = tt_pool["v3"].getBestCmap()

    def _same_outline(ta: TTFont, ga: str, tb: TTFont, gb: str) -> bool:
        a, b = ta["glyf"][ga], tb["glyf"][gb]
        ca = tuple(a.coordinates) if hasattr(a, "coordinates") and a.coordinates else ()
        cb = tuple(b.coordinates) if hasattr(b, "coordinates") and b.coordinates else ()
        return ca == cb

    for sym_ch in ("&", "/", ":", ".", ",", "-", "(", ")", "h", "t", "p", "s", "w", "r", "e"):
        cp = ord(sym_ch)
        if cp not in cm1:
            continue
        if cp in cm2 and _same_outline(tt_pool["v1"], cm1[cp], tt_pool["v2"], cm2[cp]):
            _mutate_glyph_outline(tt_pool["v2"], cm2[cp], tt_pool["v1"], sym_ch, mode=1, u_scale=u_scale)
        if cp in cm3 and _same_outline(tt_pool["v1"], cm1[cp], tt_pool["v3"], cm3[cp]):
            _mutate_glyph_outline(tt_pool["v3"], cm3[cp], tt_pool["v1"], sym_ch, mode=2, u_scale=u_scale)

    for k in ("v1", "v2", "v3"):
        tt_pool[k].save(v_paths[k])

    # Generate v4 & v5 sparse synthetic variant pool for punctuation + high-frequency letters
    extra_chars = ("r", "t", "s", "e", "h", "p", "w", "&", "/", ":", ".", ",", "-", "(", ")")
    avail_extra = [ch for ch in extra_chars if ord(ch) in cm1]
    src_v4 = {ch: (tt_pool["v2"] if ch in ("t", "e", "w", ".") else tt_pool["v1"]) for ch in avail_extra}
    src_v5 = {ch: (tt_pool["v3"] if ch in ("r", "s", "e", "h", "p", "&", "/") else tt_pool["v1"]) for ch in avail_extra}
    for vkey, src_for_char, mode in [("v4", src_v4, 3), ("v5", src_v5, 4)]:
        tt_syn = copy.deepcopy(tt_pool["v1"])
        cm_syn = tt_syn.getBestCmap()
        keep_cps = {ord(" ")} | {ord(c) for c in avail_extra}
        for ch, src_tt in src_for_char.items():
            if ord(ch) in cm_syn:
                _mutate_glyph_outline(tt_syn, cm_syn[ord(ch)], src_tt, ch, mode=mode, u_scale=u_scale)
        for subtable in tt_syn["cmap"].tables:
            subtable.ensureDecompiled()
            if hasattr(subtable, "cmap"):
                for cp in list(subtable.cmap.keys()):
                    if cp not in keep_cps:
                        del subtable.cmap[cp]
        tt_syn.save(v_paths[vkey])
        print(f"Saved synthetic variant font {vkey}: {v_paths[vkey]}")

    # Build PUA ligature font + ligatures.json (honoring excluded_ligatures from font_overrides.json)
    excluded_ligas = set(overrides.get("excluded_ligatures", []))
    tt_lig = copy.deepcopy(tt_raw)
    lig_list: List[Tuple[str, str]] = []
    seen_seqs: Set[str] = set()
    for fg, llist in liga_rules.items():
        for lig in llist:
            seq = "".join(rev_cmap.get(g, "?") for g in [fg] + list(lig.Component))
            if "?" not in seq and seq not in excluded_ligas and seq not in seen_seqs:
                seen_seqs.add(seq)
                lig_list.append((seq, lig.LigGlyph))
    lig_list.sort(key=lambda x: (-len(x[0]), x[0]))

    pua_base = 0xE000
    lig_meta: Dict[str, dict] = {}
    glyf_lig = tt_lig["glyf"]
    hmtx_lig = tt_lig["hmtx"]
    pua_cmap: Dict[int, str] = {}

    for idx, (seq, gname) in enumerate(lig_list):
        cp = pua_base + idx
        pua_cmap[cp] = gname
        y_base, sy, sx = _estimate_liga_baseline_and_scale(tt_lig, gname, seq, u_scale, overrides)
        _transform_glyph_coords(
            glyf_lig[gname],
            hmtx_lig,
            gname,
            lambda y, yb=y_base, s=sy: (y - yb) * s,
            sx,
            min_lsb=max(1, int(round(LSB_LIGA * u_scale))),
            min_rsb=max(1, int(round(RSB_LIGA * u_scale))),
            lsb_scale=0.45,
        )
        g_norm = glyf_lig[gname]
        lig_meta[seq] = {
            "codepoint": cp,
            "char": chr(cp),
            "glyph": gname,
            "gid": tt_lig.getGlyphID(gname),
            "length": len(seq),
            "norm_bbox": [
                int(getattr(g_norm, "xMin", 0)),
                int(getattr(g_norm, "yMin", 0)),
                int(getattr(g_norm, "xMax", 0)),
                int(getattr(g_norm, "yMax", 0)),
            ],
            "norm_adv": int(hmtx_lig[gname][0]),
        }

    for subtable in tt_lig["cmap"].tables:
        subtable.ensureDecompiled()
        if hasattr(subtable, "cmap"):
            space_g = subtable.cmap.get(32)
            subtable.cmap.update(pua_cmap)
            if space_g:
                subtable.cmap[32] = space_g

    tt_lig["hhea"].ascent = int(round(820 * u_scale))
    tt_lig["hhea"].descent = int(round(-250 * u_scale))
    tt_lig["OS/2"].sTypoAscender = int(round(820 * u_scale))
    tt_lig["OS/2"].sTypoDescender = int(round(-250 * u_scale))
    tt_lig["OS/2"].sCapHeight = int(round(CAP_TARGET * u_scale))
    tt_lig["OS/2"].sxHeight = int(round(X_HEIGHT_TARGET * u_scale))
    tt_lig["OS/2"].usWinAscent = int(round(920 * u_scale))
    tt_lig["OS/2"].usWinDescent = int(round(300 * u_scale))
    tt_lig.save(liga_font_path)
    print(f"Saved normalized ligature font ({len(lig_meta)} ligatures): {liga_font_path}")

    lookup_order = [seq for seq, _ in lig_list]
    with open(ligatures_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "source_font": raw_backup,
                "font_stem": stem,
                "variants": v_paths,
                "liga_font": liga_font_path,
                "pua_base": pua_base,
                "count": len(lig_meta),
                "lookup_order": lookup_order,
                "ligatures": lig_meta,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved ligature & variant manifest: {ligatures_json_path}")

    contact_sheet_path = os.path.join(out_dir, "font_contact_sheet.png")
    render_contact_sheet(contact_sheet_path, v_paths, liga_font_path, lig_meta, lookup_order, overrides)


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize handwriting TTF variants/ligatures and render contact sheet.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml.")
    parser.add_argument("--font", default=None, help="Optional explicit path to source .ttf font.")
    args = parser.parse_args()
    build_normalized_fonts(config_path=args.config, cli_font=args.font)


if __name__ == "__main__":
    main()
