"""Deterministic handwritten-to-scanned-PDF document renderer.

Driven by config.yaml, font_overrides.json, ligatures.json, and paper_calibration.json.
Supports 1-pen or 2-pen ink mode, ruled-line snapping or unruled organic baseline wave,
hand-drawn rough tables/diagrams with zero system-font fallbacks, stacked Sigma limits,
non-breaking inline math, unified color-preserving scan filter, and optional PDF size target.
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import img2pdf
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------------------------
# Default Configuration (overridden by config.yaml)
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: Dict[str, Any] = {
    "paths": {
        "fonts_dir": "fonts",
        "font_overrides": "font_overrides.json",
        "ligatures_json": "ligatures.json",
        "paper_calibration": "paper_calibration.json",
        "diagrams_dir": "diagrams",
        "output_dir": "output",
    },
    "paper": {
        "mode": "bordered_plain",
        "ruled_line_snap": {"enabled": True, "baseline_offset_px": -4, "snap_strength": 0.88},
    },
    "inks": {
        "mode": "two_pen",
        "primary_pen": "blue",
        "heading_pen": "black",
        "blue_rgb_base": [14, 34, 92],
        "blue_rgb_range": [[10, 26, 74], [20, 43, 110]],
        "black_rgb_base": [27, 30, 35],
        "black_rgb_range": [[21, 24, 28], [35, 39, 46]],
    },
    "typography": {
        "body_size": 66,
        "h1_size": 74,
        "h2_size": 71,
        "h3_size": 68,
        "caption_size": 62,
        "page_tag_size": 54,
        "table_size": 61,
        "diagram_box_size": 50,
        "diagram_edge_size": 46,
        "line_pitch": 89,
        "para_gap": 16,
        "heading_top_gap": 56,
        "heading_bot_gap": 14,
        "q_top_gap": 58,
        "q_bot_gap": 10,
        "list_indent": 46,
        "nested_indent": 42,
        "ligature_prob": 0.80,
        "show_page_tag": True,
        "page_tag_prefix": "P-",
    },
    "human_physics": {
        "char_y_jitter": 0.35,
        "char_x_jitter": 0.25,
        "char_rot_deg": 0.45,
        "char_shear_line_max": 0.030,
        "char_shear_delta": 0.009,
        "char_stretch_max": 0.022,
        "word_scale_min": 0.968,
        "word_scale_max": 1.032,
        "char_opacity_min": 0.83,
        "char_opacity_max": 0.98,
        "line_tilt_deg": 0.42,
        "line_wave_amp": 4.5,
        "line_left_wobble": 10.5,
        "line_pitch_var": 0.072,
        "right_margin_squeeze_max": 0.12,
    },
    "scan_filter": {
        "enabled": True,
        "target_scan_offwhite_bgr": [234.0, 232.0, 230.0],
        "illum_blur_sigma": 140.0,
        "illum_flatten_blend": 0.65,
        "optical_soften_sigma": 0.35,
        "sharpen_amount": 0.22,
        "sharpen_sigma": 0.85,
        "sensor_noise_sigma": 1.00,
    },
    "pdf": {
        "dpi": 200,
        "jpeg_quality": 84,
        "target_max_mb": 0.0,
    },
}

SUP_SCALE = 0.65
SUB_SCALE = 0.65
LIMIT_SCALE = 0.56

PROCEDURAL_CHARS = {"|", "•", "◦", "·", "∞", "≈", "≤", "≥", "≠", "√", "$", "←", "↔", "∝", "≡", "✓"}

LATEX_SYMBOLS = {
    r"\Delta": "Δ", r"\Omega": "Ω", r"\theta": "θ", r"\lambda": "λ",
    r"\mu": "μ", r"\pi": "π", r"\Sigma": "∑", r"\sum": "∑", r"\int": "∫",
    r"\rightarrow": "→", r"\to": "→", r"\pm": "±", r"\times": "×",
    r"\div": "÷", r"\circ": "°", r"\deg": "°", r"\infty": "∞",
    r"\approx": "≈", r"\leq": "≤", r"\le": "≤", r"\geq": "≥", r"\ge": "≥",
    r"\neq": "≠", r"\ne": "≠", r"\sqrt": "√", r"\cdot": "·",
    r"\alpha": "a", r"\beta": "B", r"\gamma": "y", r"\delta": "d",
    r"\epsilon": "e", r"\sigma": "o", r"\omega": "w", r"\phi": "θ",
    r"\max": "max", r"\min": "min", r"\lim": "lim", r"\sin": "sin",
    r"\cos": "cos", r"\tan": "tan", r"\log": "log", r"\ln": "ln", r"\exp": "exp",
    r"\left": "", r"\right": "", r"\,": " ", r"\;": " ", r"\quad": "  ",
}

GREEK_MACROS = {r"\Delta", r"\Omega", r"\theta", r"\lambda", r"\mu", r"\pi", r"\Sigma"}

UNICODE_NORM = {
    "\u2018": "'", "\u2019": "'", "\u201a": ",", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-", "\u2026": "...",
    "\u00a0": " ", "\u22c5": "·", "\u2219": "·", "\u21d2": "→", "\u27f6": "→",
    "\u03b1": "a", "\u03b2": "B", "\u03b3": "y", "\u03b4": "d",
    "\u03b5": "e", "\u03c3": "o", "\u03c9": "w", "\u03c6": "θ",
    "\u2022": "•", "\u25e6": "◦", "\u25a1": "", "\u25a0": "",
}

SUP_UNICODE = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ", "0123456789+-n")
SUB_UNICODE = str.maketrans("₀₁₂₃₄₅₆₇₈₉₊₋", "0123456789+-")


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        elif v is not None:
            out[k] = v
    return out


def load_config(config_path: str) -> Dict[str, Any]:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if os.path.isfile(config_path):
        import yaml  # type: ignore

        with open(config_path, "r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f) or {}
        cfg = _deep_merge(cfg, loaded)
    return cfg


def normalize_plain(text: str) -> str:
    for src, dst in UNICODE_NORM.items():
        text = text.replace(src, dst)
    for k in sorted(LATEX_SYMBOLS.keys(), key=len, reverse=True):
        v = LATEX_SYMBOLS[k]
        if k in GREEK_MACROS:
            text = re.sub(re.escape(k) + r"(?:\s+(?=[A-Za-z0-9(]))?", v, text)
        else:
            text = text.replace(k, v)
    return text


def expand_unicode_scripts(text: str) -> str:
    out: List[str] = []
    i = 0
    sup_set = set("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻ⁿ")
    sub_set = set("₀₁₂₃₄₅₆₇₈₉₊₋")
    while i < len(text):
        if text[i] in sup_set:
            j = i
            while j < len(text) and text[j] in sup_set:
                j += 1
            out.append("^{" + text[i:j].translate(SUP_UNICODE) + "}")
            i = j
        elif text[i] in sub_set:
            j = i
            while j < len(text) and text[j] in sub_set:
                j += 1
            out.append("_{" + text[i:j].translate(SUB_UNICODE) + "}")
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


class InkPalette:
    """Manages 1-pen or 2-pen ink routing and natural per-stroke RGB jitter."""

    def __init__(self, inks_cfg: Dict[str, Any]):
        self.mode = str(inks_cfg.get("mode", "two_pen")).lower()
        self.primary_pen = str(inks_cfg.get("primary_pen", "blue")).lower()
        self.heading_pen = (
            self.primary_pen
            if self.mode == "single_pen"
            else str(inks_cfg.get("heading_pen", "black")).lower()
        )
        self.blue_base = tuple(int(c) for c in inks_cfg.get("blue_rgb_base", [14, 34, 92]))
        self.blue_range = inks_cfg.get("blue_rgb_range", [[10, 26, 74], [20, 43, 110]])
        self.black_base = tuple(int(c) for c in inks_cfg.get("black_rgb_base", [27, 30, 35]))
        self.black_range = inks_cfg.get("black_rgb_range", [[21, 24, 28], [35, 39, 46]])

    def resolve_pen(self, role: str) -> str:
        if self.mode == "single_pen":
            return self.primary_pen
        if role in ("heading", "question", "bold_lead", "rule", "diagram_stroke", "table_border", "bullet"):
            return self.heading_pen
        return self.primary_pen

    def sample(self, pen: str, rng: np.random.Generator, flow_t: Optional[float] = None) -> Tuple[int, int, int]:
        eff_pen = self.primary_pen if self.mode == "single_pen" else pen
        loc_t = float(rng.uniform(0.0, 1.0))
        t = float(np.clip(0.68 * flow_t + 0.32 * loc_t, 0.0, 1.0)) if flow_t is not None else loc_t
        lo, hi = self.blue_range if eff_pen == "blue" else self.black_range
        return (
            int(round(lo[0] + t * (hi[0] - lo[0]))),
            int(round(lo[1] + t * (hi[1] - lo[1]))),
            int(round(lo[2] + t * (hi[2] - lo[2]))),
        )


# ---------------------------------------------------------------------------
# Glyph Engine (Dynamic Font Discovery + Variant Exclusions + PUA Ligatures)
# ---------------------------------------------------------------------------

@dataclass
class GlyphUnit:
    orig_text: str
    font_tag: str
    render_ch: str
    is_liga: bool = False


class GlyphEngine:
    def __init__(
        self,
        fonts_dir: str,
        ligas_json_path: str,
        overrides_path: str,
        liga_prob: float = 0.80,
    ):
        self.liga_prob = liga_prob
        self.liga_order: List[str] = []
        self.liga_meta: Dict[str, dict] = {}
        self.font_paths: Dict[str, str] = {}

        if os.path.isfile(ligas_json_path):
            with open(ligas_json_path, "r", encoding="utf-8") as f:
                ldata = json.load(f)
            self.liga_order = ldata.get("lookup_order", [])
            self.liga_meta = ldata.get("ligatures", {})
            for tag, fp in (ldata.get("variants") or {}).items():
                if fp and os.path.isfile(fp):
                    self.font_paths[tag] = fp
            lf = ldata.get("liga_font")
            if lf and os.path.isfile(lf):
                self.font_paths["liga"] = lf

        # Auto-discover normalized variant fonts in fonts/ if manifest didn't provide them
        if "v1" not in self.font_paths:
            for tag in ("v1", "v2", "v3", "v4", "v5", "ligas"):
                matches = sorted(glob.glob(os.path.join(fonts_dir, f"*_{tag}.ttf")))
                if matches:
                    key = "liga" if tag == "ligas" else tag
                    self.font_paths[key] = matches[0]

        if "v1" not in self.font_paths:
            raise FileNotFoundError(
                f"Normalized fonts (*_v1.ttf) not found in '{fonts_dir}/'. Run scripts/normalize_fonts.py first."
            )

        self.tt_fonts = {k: TTFont(p) for k, p in self.font_paths.items()}
        self.upm = int(self.tt_fonts["v1"]["head"].unitsPerEm)
        self.cmaps = {k: (tt.getBestCmap() or {}) for k, tt in self.tt_fonts.items()}
        self.hmtx = {k: tt["hmtx"] for k, tt in self.tt_fonts.items()}

        # Load user-configured variant exclusions from font_overrides.json
        self.variant_exclusions: Dict[int, Set[str]] = {}
        if os.path.isfile(overrides_path):
            with open(overrides_path, "r", encoding="utf-8") as f:
                ov = json.load(f)
            for k_str, tags in (ov.get("variant_exclusions") or {}).items():
                if len(k_str) == 1:
                    self.variant_exclusions[ord(k_str)] = set(tags)
                elif k_str.isdigit():
                    self.variant_exclusions[int(k_str)] = set(tags)

        def _glyph_sig(tt: TTFont, gname: str):
            g = tt["glyf"][gname]
            if hasattr(g, "coordinates") and g.coordinates:
                return ("pts", tuple(g.coordinates))
            if g.isComposite():
                return ("comp", tt.getGlyphID(gname), tuple((c.glyphName, c.x, c.y) for c in g.components))
            return ("empty", 0)

        self.available_variants: Dict[int, List[str]] = {}
        c1 = self.cmaps["v1"]
        extra_tags = [t for t in ("v2", "v3", "v4", "v5") if t in self.cmaps]
        for cp, g1 in c1.items():
            excl = self.variant_exclusions.get(cp, set())
            vs: List[str] = []
            seen_sigs = set()
            if "v1" not in excl:
                vs.append("v1")
                seen_sigs.add(_glyph_sig(self.tt_fonts["v1"], g1))
            for tag in extra_tags:
                if tag in excl:
                    continue
                cm = self.cmaps[tag]
                if cp in cm:
                    sig = _glyph_sig(self.tt_fonts[tag], cm[cp])
                    if sig not in seen_sigs:
                        vs.append(tag)
                        seen_sigs.add(sig)
            if not vs:
                vs = ["v1"]
            self.available_variants[cp] = vs

        self.liga_by_first: Dict[str, List[str]] = {}
        for seq in self.liga_order:
            self.liga_by_first.setdefault(seq[0], []).append(seq)

        self.class1_defs: Dict[str, int] = {}
        self.class2_defs: Dict[str, int] = {}
        self.kern_matrix: List[List[int]] = []
        self._load_gpos()

        self._pil_fonts: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._tile_cache: Dict[Tuple[str, str, int], Tuple[np.ndarray, int, int, float]] = {}

    def _load_gpos(self) -> None:
        tt1 = self.tt_fonts["v1"]
        if "GPOS" not in tt1:
            return
        gpos = tt1["GPOS"].table
        if not gpos.LookupList:
            return
        for lookup in gpos.LookupList.Lookup:
            if lookup.LookupType != 2:
                continue
            for st in lookup.SubTable:
                if st.Format == 2:
                    self.class1_defs = dict(st.ClassDef1.classDefs)
                    self.class2_defs = dict(st.ClassDef2.classDefs)
                    self.kern_matrix = [
                        [int(c2r.Value1.XAdvance) if (c2r.Value1 and c2r.Value1.XAdvance) else 0 for c2r in c1r.Class2Record]
                        for c1r in st.Class1Record
                    ]
                    return

    def get_pil_font(self, font_tag: str, px_size: int) -> ImageFont.FreeTypeFont:
        key = (font_tag, px_size)
        if key not in self._pil_fonts:
            path = self.font_paths.get(font_tag, self.font_paths["v1"])
            self._pil_fonts[key] = ImageFont.truetype(path, px_size)
        return self._pil_fonts[key]

    def is_supported(self, ch: str) -> bool:
        return (ord(ch) in self.cmaps["v1"]) or (ch in PROCEDURAL_CHARS)

    def sanitize_char(self, ch: str) -> str:
        ch = normalize_plain(ch)
        if not ch:
            return " "
        if self.is_supported(ch[0]):
            return ch[0]
        return "-"

    def choose_variant(
        self,
        ch: str,
        prev_ch: Optional[str],
        prev_tag: Optional[str],
        recent_hist: Dict[str, List[str]],
        rng: Optional[np.random.Generator],
    ) -> str:
        cp = ord(ch)
        opts = self.available_variants.get(cp, ["v1"])
        if len(opts) <= 1 or rng is None:
            return opts[0]

        hist = recent_hist.get(ch, [])
        if prev_ch == ch and prev_tag in opts and len(opts) > 1:
            pool = [o for o in opts if o != prev_tag and (len(opts) < 3 or o != (hist[-2] if len(hist) >= 2 else None))]
            if not pool:
                pool = [o for o in opts if o != prev_tag]
            chosen = str(rng.choice(pool))
        else:
            hi_tell = ch.lower() in "&/:.,-()htpswrxgfkea"
            weights = []
            for o in opts:
                w = 1.0
                if hist:
                    if o == hist[-1]:
                        w *= (0.04 if len(opts) >= 3 else 0.10) if hi_tell else 0.25
                    elif len(hist) >= 2 and o == hist[-2]:
                        w *= 0.26 if hi_tell else 0.45
                    elif len(hist) >= 3 and len(opts) >= 4 and o == hist[-3]:
                        w *= 0.55 if hi_tell else 0.72
                weights.append(w)
            probs = np.array(weights, dtype=np.float64)
            probs /= probs.sum()
            chosen = str(rng.choice(opts, p=probs))

        recent_hist.setdefault(ch, []).append(chosen)
        max_hist = 6 if len(opts) >= 4 else 4
        if len(recent_hist[ch]) > max_hist:
            recent_hist[ch].pop(0)
        return chosen

    def segment_text_units(
        self,
        text: str,
        allow_ligas: bool,
        rng: Optional[np.random.Generator],
        recent_hist: Dict[str, List[str]],
    ) -> List[GlyphUnit]:
        clean = "".join(self.sanitize_char(raw_ch) for raw_ch in text)
        units: List[GlyphUnit] = []
        i = 0
        prev_ch: Optional[str] = None
        prev_tag: Optional[str] = None
        use_ligas = allow_ligas and ("liga" in self.font_paths)

        while i < len(clean):
            ch = clean[i]
            matched_lig = None
            if use_ligas and ch in self.liga_by_first and len(clean) - i >= 2:
                for seq in self.liga_by_first[ch]:
                    slen = len(seq)
                    if i + slen <= len(clean) and clean[i:i + slen] == seq:
                        p_fire = self.liga_prob if slen >= 3 else max(0.0, self.liga_prob - 0.04)
                        if rng is None or float(rng.random()) < p_fire:
                            matched_lig = seq
                        break
            if matched_lig is not None:
                pua_ch = self.liga_meta[matched_lig]["char"]
                units.append(GlyphUnit(orig_text=matched_lig, font_tag="liga", render_ch=pua_ch, is_liga=True))
                prev_ch = matched_lig[-1]
                prev_tag = "liga"
                i += len(matched_lig)
            elif ch in PROCEDURAL_CHARS:
                units.append(GlyphUnit(orig_text=ch, font_tag="proc", render_ch=ch, is_liga=False))
                prev_ch = ch
                prev_tag = "proc"
                i += 1
            elif ch == " ":
                units.append(GlyphUnit(orig_text=" ", font_tag="v1", render_ch=" ", is_liga=False))
                prev_ch = " "
                prev_tag = None
                i += 1
            else:
                tag = self.choose_variant(ch, prev_ch, prev_tag, recent_hist, rng)
                units.append(GlyphUnit(orig_text=ch, font_tag=tag, render_ch=ch, is_liga=False))
                prev_ch = ch
                prev_tag = tag
                i += 1
        return units

    def get_v1_glyph_name(self, unit: GlyphUnit) -> Optional[str]:
        if unit.font_tag in ("proc", "liga"):
            return None
        return self.cmaps["v1"].get(ord(unit.render_ch))

    def get_kern_px(self, prev_unit: Optional[GlyphUnit], cur_unit: Optional[GlyphUnit], size: int) -> float:
        if not prev_unit or not cur_unit:
            return 0.0
        p_ch = prev_unit.orig_text[-1]
        c_ch = cur_unit.orig_text[0]
        if p_ch == " " or c_ch == " ":
            return 0.0

        if p_ch in ("(", "[", "{"):
            return 26.0 * size / self.upm
        if c_ch in ("(", "[", "{"):
            return 22.0 * size / self.upm
        if c_ch in (")", "]", "}"):
            return 24.0 * size / self.upm
        if p_ch in (")", "]", "}"):
            return (16.0 if c_ch in (".", ",", ":", ";", "!", "?") else 24.0) * size / self.upm

        if p_ch == "/" and c_ch == "/":
            return -8.0 * size / self.upm
        if p_ch == ":" and c_ch == "/":
            return 3.0 * size / self.upm
        if p_ch == "s" and c_ch == ":":
            return 9.0 * size / self.upm
        if (p_ch == "w" and c_ch == ".") or (p_ch == "." and c_ch == "w"):
            return 5.0 * size / self.upm
        if p_ch == "/" or c_ch == "/":
            return 2.0 * size / self.upm
        if c_ch in (".", ",", ":", ";", "!", "?"):
            return 16.0 * size / self.upm
        protect = set("|+=*<>÷×±→")
        if p_ch in protect or c_ch in protect:
            return 8.0 * size / self.upm

        if prev_unit.is_liga or cur_unit.is_liga:
            return -2.5 * size / self.upm

        kern_u = 0.0
        g1 = self.get_v1_glyph_name(prev_unit)
        g2 = self.get_v1_glyph_name(cur_unit)
        if g1 and g2 and self.kern_matrix:
            c1 = self.class1_defs.get(g1, 0)
            c2 = self.class2_defs.get(g2, 0)
            if c1 < len(self.kern_matrix) and c2 < len(self.kern_matrix[c1]):
                kern_u = float(max(-14, min(14, self.kern_matrix[c1][c2])))

        tight_u = 0.0
        if p_ch not in ("i", "j", "l", "t") and c_ch not in ("i", "j", "l"):
            if p_ch.islower() and c_ch.islower():
                tight_u = -3.5 if p_ch in "acemnorsuvwxz" else 0.0
        return (kern_u + tight_u) * size / self.upm

    def get_unit_advance_px(self, unit: GlyphUnit, size: int) -> float:
        ch = unit.render_ch
        if unit.font_tag == "proc" or ch in PROCEDURAL_CHARS:
            adv_ratio = {
                "|": 0.28, "•": 0.36, "◦": 0.38, "·": 0.28,
                "∞": 0.72, "≈": 0.56, "≤": 0.56, "≥": 0.56, "≠": 0.56,
                "√": 0.60, "$": 0.52, "←": 0.62, "↔": 0.66, "∝": 0.58, "≡": 0.54, "✓": 0.56,
            }
            return size * adv_ratio.get(ch, 0.48)
        if unit.font_tag == "liga":
            meta = self.liga_meta.get(unit.orig_text)
            if meta:
                return meta["norm_adv"] * size / self.upm
        cp = ord(ch)
        tag = unit.font_tag if unit.font_tag in self.cmaps else "v1"
        cm = self.cmaps[tag]
        if cp not in cm:
            cm = self.cmaps["v1"]
            tag = "v1"
        if cp not in cm:
            return size * 0.42
        gname = cm[cp]
        return self.hmtx[tag][gname][0] * size / self.upm

    def render_dynamic_bullet_2x(self, ch: str, size: int, rng: np.random.Generator) -> Tuple[np.ndarray, int, int, float]:
        s2 = size * 2
        pad = int(s2 * 0.35)
        w = int(s2 * 0.8) + 2 * pad
        h = int(s2 * 1.1) + 2 * pad
        base_y = pad + int(s2 * 0.72)
        ax = pad + int(s2 * 0.04)
        canvas = np.zeros((h, w), dtype=np.uint8)
        stroke = max(3, int(round(s2 * 0.052)))

        cx = ax + int(s2 * 0.16)
        cy = base_y - int(s2 * 0.21)
        rx = max(4.0, s2 * float(rng.uniform(0.088, 0.115)))
        ry = max(4.0, s2 * float(rng.uniform(0.080, 0.112)))
        tilt = float(rng.uniform(-0.45, 0.45))

        if ch == "•":
            pts = []
            for a in np.linspace(0, 2 * math.pi, 14, endpoint=False):
                rr = float(rng.uniform(0.88, 1.12))
                px, py = rx * rr * math.cos(a), ry * rr * math.sin(a)
                pts.append([int(round(cx + px * math.cos(tilt) - py * math.sin(tilt))),
                            int(round(cy + px * math.sin(tilt) + py * math.cos(tilt)))])
            cv2.fillPoly(canvas, [np.array(pts, dtype=np.int32)], 255, cv2.LINE_AA)
        else:
            a0 = float(rng.uniform(-0.4, 0.6))
            a1 = a0 + float(rng.uniform(5.6, 6.6))
            pts = []
            for a in np.linspace(a0, a1, 18):
                rr = 1.0 + 0.09 * math.sin(2.0 * a + tilt) + float(rng.uniform(-0.04, 0.04))
                px, py = rx * rr * math.cos(a), ry * rr * math.sin(a)
                pts.append([int(round(cx + px * math.cos(tilt) - py * math.sin(tilt))),
                            int(round(cy + px * math.sin(tilt) + py * math.cos(tilt)))])
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, 255, stroke, cv2.LINE_AA)

        adv = self.get_unit_advance_px(GlyphUnit(ch, "proc", ch), size)
        return canvas, ax, base_y, adv

    def _render_procedural_2x(self, ch: str, size: int) -> Tuple[np.ndarray, int, int, float]:
        s2 = size * 2
        pad = int(s2 * 0.42)
        w = int(s2 * 1.1) + 2 * pad
        h = int(s2 * 1.6) + 2 * pad
        base_y = pad + int(s2 * 1.05)
        ax = pad + int(s2 * 0.04)
        canvas = np.zeros((h, w), dtype=np.uint8)
        stroke = max(4, int(round(s2 * 0.062)))

        if ch == "|":
            cx = ax + int(s2 * 0.14)
            pts = np.array([
                [cx + int(s2 * 0.02), base_y - int(s2 * 0.70)],
                [cx + int(s2 * 0.005), base_y - int(s2 * 0.30)],
                [cx - int(s2 * 0.015), base_y + int(s2 * 0.09)],
            ], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, 255, stroke, cv2.LINE_AA)
        elif ch == "·":
            cx, cy = ax + int(s2 * 0.14), base_y - int(s2 * 0.28)
            cv2.circle(canvas, (cx, cy), max(3, int(s2 * 0.052)), 255, -1, cv2.LINE_AA)
        elif ch == "∞":
            cy = base_y - int(s2 * 0.25)
            cx = ax + int(s2 * 0.36)
            rx, ry = float(s2 * 0.27), float(s2 * 0.165)
            pts = []
            for t in np.linspace(-0.22, 2.0 * math.pi + 0.26, 44):
                lobe_scale = 0.94 if math.cos(t) < 0 else 1.04
                wob = 1.0 + 0.05 * math.sin(3.0 * t + 0.7)
                px = cx + rx * lobe_scale * wob * math.cos(t)
                py = cy + ry * wob * math.sin(2.0 * t) * 0.56 - 0.04 * (px - cx)
                pts.append([int(round(px)), int(round(py))])
            cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, 255, stroke, cv2.LINE_AA)
        elif ch in ("≤", "≥"):
            cy = base_y - int(s2 * 0.30)
            ww, hh = int(s2 * 0.34), int(s2 * 0.16)
            x0 = ax + int(s2 * 0.08)
            pts = np.array([[x0 + ww, cy - hh], [x0, cy], [x0 + ww, cy + hh]] if ch == "≤" else [[x0, cy - hh], [x0 + ww, cy], [x0, cy + hh]], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, 255, stroke, cv2.LINE_AA)
            cv2.line(canvas, (x0, cy + hh + int(s2 * 0.11)), (x0 + ww, cy + hh + int(s2 * 0.09)), 255, stroke, cv2.LINE_AA)
        elif ch == "≠":
            cy = base_y - int(s2 * 0.28)
            ww, x0 = int(s2 * 0.38), ax + int(s2 * 0.06)
            cv2.line(canvas, (x0, cy - int(s2 * 0.09)), (x0 + ww, cy - int(s2 * 0.10)), 255, stroke, cv2.LINE_AA)
            cv2.line(canvas, (x0, cy + int(s2 * 0.07)), (x0 + ww, cy + int(s2 * 0.06)), 255, stroke, cv2.LINE_AA)
            cv2.line(canvas, (x0 + int(ww * 0.75), cy - int(s2 * 0.24)), (x0 + int(ww * 0.2), cy + int(s2 * 0.22)), 255, stroke, cv2.LINE_AA)
        elif ch == "≈":
            cy = base_y - int(s2 * 0.28)
            ww, x0 = int(s2 * 0.38), ax + int(s2 * 0.06)
            for dy in (-int(s2 * 0.08), int(s2 * 0.08)):
                xs = np.linspace(x0, x0 + ww, 12)
                pts = np.array([[int(x), int(cy + dy + math.sin((x - x0) / ww * 2 * math.pi) * s2 * 0.05)] for x in xs], dtype=np.int32)
                cv2.polylines(canvas, [pts], False, 255, stroke, cv2.LINE_AA)
        elif ch == "√":
            x0 = ax + int(s2 * 0.04)
            pts = np.array([
                [x0, base_y - int(s2 * 0.25)],
                [x0 + int(s2 * 0.12), base_y - int(s2 * 0.02)],
                [x0 + int(s2 * 0.28), base_y - int(s2 * 0.65)],
                [x0 + int(s2 * 0.52), base_y - int(s2 * 0.65)],
            ], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, 255, stroke, cv2.LINE_AA)
        elif ch == "$":
            font = self.get_pil_font("v1", s2)
            pil_im = Image.fromarray(canvas)
            ImageDraw.Draw(pil_im).text((ax + int(s2 * 0.04), base_y), "S", fill=255, font=font, anchor="ls")
            canvas = np.array(pil_im)
            cx = ax + int(s2 * 0.24)
            cv2.line(canvas, (cx, base_y - int(s2 * 0.72)), (cx, base_y + int(s2 * 0.10)), 255, max(2, stroke - 1), cv2.LINE_AA)
        elif ch in ("←", "↔"):
            cy = base_y - int(s2 * 0.28)
            x0, x1 = ax + int(s2 * 0.06), ax + int(s2 * 0.52)
            cv2.line(canvas, (x0, cy), (x1, cy - 2), 255, stroke, cv2.LINE_AA)
            cv2.polylines(canvas, [np.array([[x0 + int(s2 * 0.12), cy - int(s2 * 0.10)], [x0, cy], [x0 + int(s2 * 0.13), cy + int(s2 * 0.10)]], dtype=np.int32)], False, 255, stroke, cv2.LINE_AA)
            if ch == "↔":
                cv2.polylines(canvas, [np.array([[x1 - int(s2 * 0.12), cy - int(s2 * 0.10)], [x1, cy - 2], [x1 - int(s2 * 0.13), cy + int(s2 * 0.09)]], dtype=np.int32)], False, 255, stroke, cv2.LINE_AA)
        elif ch == "∝":
            cy, cx = base_y - int(s2 * 0.26), ax + int(s2 * 0.26)
            ts = np.linspace(-0.75 * math.pi, 0.75 * math.pi, 26)
            pts = np.array([[int(round(cx + s2 * 0.20 * math.cos(t))), int(round(cy + s2 * 0.13 * math.sin(2.0 * t)))] for t in ts], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, 255, stroke, cv2.LINE_AA)
        elif ch == "≡":
            cy = base_y - int(s2 * 0.28)
            x0, x1 = ax + int(s2 * 0.06), ax + int(s2 * 0.44)
            for dy in (-int(s2 * 0.12), 0, int(s2 * 0.12)):
                cv2.line(canvas, (x0, cy + dy), (x1, cy + dy - 1), 255, stroke, cv2.LINE_AA)
        elif ch == "✓":
            pts = np.array([
                [ax + int(s2 * 0.06), base_y - int(s2 * 0.22)],
                [ax + int(s2 * 0.19), base_y - int(s2 * 0.04)],
                [ax + int(s2 * 0.48), base_y - int(s2 * 0.56)],
            ], dtype=np.int32)
            cv2.polylines(canvas, [pts], False, 255, stroke, cv2.LINE_AA)

        adv = self.get_unit_advance_px(GlyphUnit(ch, "proc", ch), size)
        return canvas, ax, base_y, adv

    def get_2x_glyph(
        self,
        unit: GlyphUnit,
        size: int,
        rng: Optional[np.random.Generator] = None,
    ) -> Tuple[np.ndarray, int, int, float]:
        if unit.render_ch in ("•", "◦") and rng is not None:
            return self.render_dynamic_bullet_2x(unit.render_ch, size, rng)

        key = (unit.font_tag, unit.render_ch, size)
        if key in self._tile_cache:
            return self._tile_cache[key]

        if unit.font_tag == "proc" or unit.render_ch in PROCEDURAL_CHARS:
            tile = self._render_procedural_2x(unit.render_ch, size)
            self._tile_cache[key] = tile
            return tile

        s2 = size * 2
        font = self.get_pil_font(unit.font_tag, s2)
        pad = int(s2 * 0.45)
        adv_1x = self.get_unit_advance_px(unit, size)
        w = max(int(adv_1x * 2 + 2 * pad), int(s2 * (2.6 if unit.is_liga else 1.4)) + 2 * pad)
        h = int(s2 * 1.85) + 2 * pad
        ax = pad
        ay = pad + int(s2 * 1.15)

        pil_im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(pil_im).text((ax, ay), unit.render_ch, fill=255, font=font, anchor="ls")
        arr = np.array(pil_im)

        if unit.render_ch.strip():
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            d1 = cv2.dilate(arr, k3)
            if size >= 58:
                d2 = cv2.dilate(d1, k3)
                arr = np.clip(0.58 * d1.astype(np.float32) + 0.42 * d2.astype(np.float32), 0, 255).astype(np.uint8)
            else:
                arr = np.clip(0.68 * d1.astype(np.float32) + 0.32 * arr.astype(np.float32), 0, 255).astype(np.uint8)

        nz = np.where(arr > 2)
        if len(nz[0]) > 0:
            y0, y1 = max(0, int(nz[0].min()) - 14), min(h, int(nz[0].max()) + 15)
            x0, x1 = max(0, int(nz[1].min()) - 14), min(w, int(nz[1].max()) + 15)
            arr = arr[y0:y1, x0:x1]
            ax -= x0
            ay -= y0
        else:
            arr = np.zeros((4, 4), dtype=np.uint8)
            ax, ay = 0, 0

        tile = (arr, ax, ay, adv_1x)
        self._tile_cache[key] = tile
        return tile


# ---------------------------------------------------------------------------
# Inline Math & Rich Text Tokenization
# ---------------------------------------------------------------------------

@dataclass
class TextRun:
    text: str
    scale: float = 1.0
    dy_ratio: float = 0.0
    pen: str = "blue"
    heavy: bool = False
    underline: bool = False
    allow_ligas: bool = True
    units: Optional[List[GlyphUnit]] = None


@dataclass
class InlineToken:
    kind: str  # 'runs', 'space', 'fraction', 'summation'
    runs: List[TextRun] = field(default_factory=list)
    num_runs: List[TextRun] = field(default_factory=list)
    den_runs: List[TextRun] = field(default_factory=list)
    sup_runs: List[TextRun] = field(default_factory=list)
    sub_runs: List[TextRun] = field(default_factory=list)
    pen: str = "blue"
    heavy: bool = False
    underline: bool = False
    word_scale: float = 1.0
    squeeze_x: float = 1.0


def _read_braced(s: str, idx: int) -> Tuple[str, int]:
    if idx >= len(s):
        return "", idx
    if s[idx] == "{":
        depth = 1
        j = idx + 1
        while j < len(s) and depth > 0:
            if s[j] == "{":
                depth += 1
            elif s[j] == "}":
                depth -= 1
            j += 1
        return s[idx + 1:j - 1], j
    if s[idx] == "-" and idx + 1 < len(s):
        j = idx + 1
        while j < len(s) and (s[j].isalnum() or s[j] in "."):
            j += 1
        return s[idx:j], j
    return s[idx], idx + 1


def _parse_math_expr(expr: str, pen: str = "blue", heavy: bool = False) -> List[InlineToken]:
    expr = expand_unicode_scripts(normalize_plain(expr.strip()))
    tokens: List[InlineToken] = []
    i = 0
    cur_runs: List[TextRun] = []

    def flush_cur():
        nonlocal cur_runs
        if cur_runs:
            tokens.append(InlineToken(kind="runs", runs=cur_runs, pen=pen, heavy=heavy))
            cur_runs = []

    while i < len(expr):
        if expr[i].isspace():
            flush_cur()
            while i < len(expr) and expr[i].isspace():
                i += 1
            tokens.append(InlineToken(kind="space", pen=pen, heavy=heavy))
            continue

        if expr.startswith(r"\frac", i):
            flush_cur()
            j = i + 5
            while j < len(expr) and expr[j].isspace():
                j += 1
            num_s, j = _read_braced(expr, j)
            while j < len(expr) and expr[j].isspace():
                j += 1
            den_s, j = _read_braced(expr, j)
            tokens.append(
                InlineToken(
                    kind="fraction",
                    num_runs=_flat_runs(num_s, 0.78, pen=pen, heavy=heavy),
                    den_runs=_flat_runs(den_s, 0.78, pen=pen, heavy=heavy),
                    pen=pen,
                    heavy=heavy,
                )
            )
            i = j
            continue

        if expr[i] == "∑":
            j = i + 1
            sub_s, sup_s = "", ""
            while j < len(expr) and expr[j] in ("_", "^"):
                kind = expr[j]
                arg, j = _read_braced(expr, j + 1)
                if kind == "_":
                    sub_s = arg.strip()
                else:
                    sup_s = arg.strip()
            if sub_s or sup_s:
                flush_cur()
                tokens.append(
                    InlineToken(
                        kind="summation",
                        sub_runs=_flat_runs(sub_s, LIMIT_SCALE, pen=pen, heavy=heavy) if sub_s else [],
                        sup_runs=_flat_runs(sup_s, LIMIT_SCALE, pen=pen, heavy=heavy) if sup_s else [],
                        pen=pen,
                        heavy=heavy,
                    )
                )
                i = j
                continue

        if expr[i] in ("^", "_") and i + 1 < len(expr):
            kind = expr[i]
            arg, j = _read_braced(expr, i + 1)
            arg = arg.strip()
            if kind == "^":
                cur_runs.append(TextRun(text=arg, scale=SUP_SCALE, dy_ratio=-0.38, pen=pen, heavy=heavy, allow_ligas=False))
            else:
                cur_runs.append(TextRun(text=arg, scale=SUB_SCALE, dy_ratio=0.15, pen=pen, heavy=heavy, allow_ligas=False))
            i = j
            continue

        j = i + 1
        while j < len(expr) and not expr[j].isspace() and expr[j] not in ("^", "_", "∑") and not expr.startswith(r"\frac", j):
            j += 1
        seg = expr[i:j].replace("{", "").replace("}", "")
        if seg:
            cur_runs.append(TextRun(text=seg, pen=pen, heavy=heavy, allow_ligas=False))
        i = j

    flush_cur()
    return tokens


def _flat_runs(expr: str, scale: float = 1.0, pen: str = "blue", heavy: bool = False) -> List[TextRun]:
    sub_tokens = _parse_math_expr(expr, pen=pen, heavy=heavy)
    runs: List[TextRun] = []
    for t in sub_tokens:
        if t.kind == "space":
            runs.append(TextRun(text=" ", scale=scale, pen=pen, heavy=heavy, allow_ligas=False))
        elif t.kind == "runs":
            for r in t.runs:
                runs.append(TextRun(text=r.text, scale=scale * r.scale, dy_ratio=r.dy_ratio, pen=pen, heavy=heavy, allow_ligas=False))
    return runs


def tokenize_rich_text(
    text: str,
    default_pen: str = "blue",
    bold_pen: str = "black",
    underline_bold_colon: bool = False,
    default_heavy: bool = False,
    allow_ligas: bool = True,
) -> List[InlineToken]:
    text = expand_unicode_scripts(normalize_plain(text))
    tokens: List[InlineToken] = []

    parts = re.split(r"(\$.+?\$)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("$") and part.endswith("$") and len(part) >= 2:
            inner = part[1:-1]
            mtoks = _parse_math_expr(inner, pen=default_pen, heavy=default_heavy)
            if len(inner.strip()) <= 16 and not any(t.kind in ("fraction", "summation") for t in mtoks):
                nb_runs: List[TextRun] = []
                for mt in mtoks:
                    if mt.kind == "space":
                        nb_runs.append(TextRun(text=" ", pen=default_pen, heavy=default_heavy, allow_ligas=False))
                    elif mt.kind == "runs":
                        nb_runs.extend(mt.runs)
                if nb_runs:
                    tokens.append(InlineToken(kind="runs", runs=nb_runs, pen=default_pen, heavy=default_heavy))
                    continue
            tokens.extend(mtoks)
            continue

        subparts = re.split(r"(\*\*[^*]+\*\*)", part)
        for sp in subparts:
            if not sp:
                continue
            is_bold = False
            if sp.startswith("**") and sp.endswith("**") and len(sp) > 4:
                is_bold = True
                sp = sp[2:-2]
            else:
                sp = re.sub(r"\*([^*]+)\*", r"\1", sp)
                sp = re.sub(r"`([^`]+)`", r"\1", sp)

            pen_use = bold_pen if is_bold else default_pen
            heavy_use = is_bold or default_heavy
            ul = is_bold and underline_bold_colon and (sp.rstrip().endswith(":") or sp.rstrip().endswith(":-"))

            chunks = re.split(r"(\s+)", sp)
            for ch_s in chunks:
                if not ch_s:
                    continue
                if ch_s.isspace():
                    tokens.append(InlineToken(kind="space", pen=pen_use, heavy=heavy_use, underline=ul))
                elif "^" in ch_s or "_" in ch_s or r"\frac" in ch_s or "∑" in ch_s:
                    mtoks = _parse_math_expr(ch_s, pen=pen_use, heavy=heavy_use)
                    for mt in mtoks:
                        mt.underline = ul
                        for r in mt.runs:
                            r.underline = ul
                    tokens.extend(mtoks)
                else:
                    tokens.append(
                        InlineToken(
                            kind="runs",
                            runs=[TextRun(text=ch_s, pen=pen_use, heavy=heavy_use, underline=ul, allow_ligas=allow_ligas)],
                            pen=pen_use,
                            heavy=heavy_use,
                            underline=ul,
                        )
                    )

    merged: List[InlineToken] = []
    for tok in tokens:
        if (
            merged
            and merged[-1].kind == "runs"
            and tok.kind == "runs"
            and merged[-1].runs
            and "".join(r.text for r in merged[-1].runs) in ("(", "[", "{")
        ):
            merged[-1].runs.extend(tok.runs)
        elif (
            merged
            and merged[-1].kind == "runs"
            and tok.kind == "runs"
            and tok.runs
            and all(ch in "),.;:!?" for ch in "".join(r.text for r in tok.runs))
        ):
            merged[-1].runs.extend(tok.runs)
        else:
            merged.append(tok)
    return merged


# ---------------------------------------------------------------------------
# Markdown Document Block Parser
# ---------------------------------------------------------------------------

@dataclass
class DocBlock:
    kind: str
    level: int = 0
    text: str = ""
    prefix: str = ""
    rows: List[List[str]] = field(default_factory=list)
    diagram_desc: str = ""
    caption: str = ""
    lines: List[str] = field(default_factory=list)


def _split_table_row(line: str) -> List[str]:
    """Split a Markdown table row on '|' outside $...$ math spans and escaped '\\|'."""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    cells: List[str] = []
    buf: List[str] = []
    in_math = False
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "\\" and i + 1 < len(s) and s[i + 1] == "|":
            buf.append("|")
            i += 2
            continue
        if ch == "$":
            in_math = not in_math
            buf.append(ch)
        elif ch == "|" and not in_math:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def parse_markdown_blocks(md_text: str) -> List[DocBlock]:
    lines = md_text.splitlines()
    blocks: List[DocBlock] = []
    i = 0

    def is_table_line(ln: str) -> bool:
        s = ln.strip()
        return s.startswith("|") and s.endswith("|") and len(s) > 2

    def is_list_line(ln: str) -> Optional[Tuple[int, str, str]]:
        m = re.match(r"^(\s*)(?:([-*•◦])|(\d+[.)])|([ivxIVX]+\)))\s+(.*)$", ln)
        if not m:
            return None
        indent_spaces = len(m.group(1).replace("\t", "  "))
        level = 1 if indent_spaces >= 2 else 0
        marker = m.group(2) or m.group(3) or m.group(4)
        if marker in ("-", "*"):
            marker = "◦"
        return level, marker, m.group(5)

    while i < len(lines):
        raw = lines[i]
        s = raw.strip()
        if not s:
            i += 1
            continue

        if s in ("---", "***", "[PAGEBREAK]"):
            blocks.append(DocBlock(kind="pagebreak"))
            i += 1
            continue

        if s.upper() == "[VCENTER]":
            vc_lines: List[str] = []
            i += 1
            while i < len(lines) and lines[i].strip().upper() != "[/VCENTER]":
                if lines[i].strip():
                    vc_lines.append(lines[i].strip())
                i += 1
            if i < len(lines):
                i += 1
            if vc_lines:
                blocks.append(DocBlock(kind="vcenter", lines=vc_lines))
            continue

        if s.upper() == "[BOX]":
            bx_lines: List[str] = []
            i += 1
            while i < len(lines) and lines[i].strip().upper() != "[/BOX]":
                if lines[i].strip():
                    bx_lines.append(lines[i].strip())
                i += 1
            if i < len(lines):
                i += 1
            if bx_lines:
                blocks.append(DocBlock(kind="box", lines=bx_lines))
            continue

        if s.startswith("$$"):
            if s.endswith("$$") and len(s) > 4:
                blocks.append(DocBlock(kind="equation", text=s[2:-2].strip()))
                i += 1
                continue
            eq_lines = [s[2:]]
            i += 1
            while i < len(lines) and "$$" not in lines[i]:
                eq_lines.append(lines[i])
                i += 1
            if i < len(lines):
                eq_lines.append(lines[i].split("$$")[0])
                i += 1
            blocks.append(DocBlock(kind="equation", text=" ".join(eq_lines).strip()))
            continue

        hm = re.match(r"^(#{1,3})\s+(.*)$", s)
        if hm:
            blocks.append(DocBlock(kind="heading", level=len(hm.group(1)), text=hm.group(2).strip()))
            i += 1
            continue

        dm = re.match(r"^\[DIAGRAM:\s*(.+?)\]$", s, re.IGNORECASE)
        if dm:
            inner = dm.group(1).strip()
            desc, cap = inner, ""
            if "|" in inner and not inner.upper().startswith(("BLOCKS:", "FLOW:", "CYCLE:")):
                parts = inner.split("|", 1)
                desc, cap = parts[0].strip(), parts[1].strip()
            elif "|" in inner and "fig:" in inner.lower():
                parts = inner.rsplit("|", 1)
                if "fig:" in parts[1].lower():
                    desc, cap = parts[0].strip(), parts[1].strip()
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            if not cap and j < len(lines) and re.match(r"^Fig\s*:", lines[j].strip(), re.IGNORECASE):
                cap = lines[j].strip()
                i = j + 1
            else:
                i += 1
            blocks.append(DocBlock(kind="diagram", diagram_desc=desc, caption=cap))
            continue

        if is_table_line(raw):
            tbl_rows: List[List[str]] = []
            while i < len(lines) and is_table_line(lines[i]):
                cells = _split_table_row(lines[i])
                if all(re.match(r"^:?-{2,}:?$", c.replace(" ", "")) for c in cells if c):
                    i += 1
                    continue
                tbl_rows.append(cells)
                i += 1
            if tbl_rows:
                blocks.append(DocBlock(kind="table", rows=tbl_rows))
            continue

        lm = is_list_line(raw)
        if lm:
            lvl, marker, content = lm
            i += 1
            while i < len(lines):
                nxt = lines[i]
                ns = nxt.strip()
                if not ns or is_list_line(nxt) or is_table_line(nxt) or ns.startswith("#") or ns.startswith("$$") or ns.startswith("[DIAGRAM:"):
                    break
                content += " " + ns
                i += 1
            blocks.append(DocBlock(kind="list_item", level=lvl, prefix=marker, text=content.strip()))
            continue

        if re.match(r"^Fig\s*:", s, re.IGNORECASE):
            blocks.append(DocBlock(kind="para", text=s))
            i += 1
            continue

        para_lines = [s]
        i += 1
        while i < len(lines):
            nxt = lines[i]
            ns = nxt.strip()
            if not ns or is_list_line(nxt) or is_table_line(nxt) or ns.startswith("#") or ns.startswith("$$") or ns.startswith("[DIAGRAM:") or ns in ("---", "***", "[PAGEBREAK]"):
                break
            para_lines.append(ns)
            i += 1
        blocks.append(DocBlock(kind="para", text=" ".join(para_lines)))

    return blocks


# ---------------------------------------------------------------------------
# Page Canvas & Unified Color-Preserving Camera-Scan Filter
# ---------------------------------------------------------------------------

class PageBuffer:
    def __init__(
        self,
        sheet_key: str,
        sheet_info: dict,
        page_num: int,
        cycle_idx: int,
        rng: np.random.Generator,
        cfg: Dict[str, Any],
    ):
        self.sheet_key = sheet_key
        self.info = sheet_info
        self.page_num = page_num
        self.cycle_idx = cycle_idx
        self.cfg = cfg

        paper = cv2.imread(sheet_info["file"])
        if paper is None:
            raise FileNotFoundError(f"Blank paper sheet not found: {sheet_info['file']}")
        self.h, self.w = paper.shape[:2]

        margin_guard = 0
        if cycle_idx >= 1:
            dx = float(rng.uniform(-8.0, 8.0))
            dy = float(rng.uniform(-10.0, 10.0))
            ang = float(rng.uniform(-0.20, 0.20))
            M = cv2.getRotationMatrix2D((self.w * 0.5, self.h * 0.5), ang, 1.0)
            M[0, 2] += dx
            M[1, 2] += dy
            paper = cv2.warpAffine(paper, M, (self.w, self.h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            exp_shift = float(rng.uniform(-3.0, 3.0))
            paper = np.clip(paper.astype(np.float32) + exp_shift, 0, 255).astype(np.uint8)
            margin_guard = 10

        self.paper_bgr = paper
        self.ink_alpha = np.zeros((self.h, self.w), dtype=np.float32)
        self.ink_color = np.zeros((self.h, self.w, 3), dtype=np.float32)

        grid_coarse = rng.uniform(0.86, 1.03, (12, 8)).astype(np.float32)
        grid_med = rng.uniform(0.92, 1.04, (28, 20)).astype(np.float32)
        p_coarse = cv2.resize(grid_coarse, (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        p_med = cv2.resize(grid_med, (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        self.pressure_map = np.clip(0.62 * p_coarse + 0.38 * p_med, 0.83, 1.04)

        para_knots = rng.uniform(0.15, 0.85, 16).astype(np.float32)
        self.ink_flow_y = np.interp(np.linspace(0.0, 15.0, self.h), np.arange(16, dtype=np.float32), para_knots).astype(np.float32)

        box = sheet_info["safe_writing_box"]
        self.left = int(box["left"]) + margin_guard
        self.right = int(box["right"]) - margin_guard
        self.top = int(box["top"]) + margin_guard
        self.bottom = int(box["bottom"]) - margin_guard
        self.usable_w = self.right - self.left

        self.ruled_lines: List[int] = [int(y) for y in sheet_info.get("ruled_lines", [])]
        snap_cfg = cfg["paper"].get("ruled_line_snap", {})
        self.ruled_snap_active = (
            str(sheet_info.get("mode", cfg["paper"].get("mode"))).lower() == "ruled"
            and bool(snap_cfg.get("enabled", True))
            and len(self.ruled_lines) >= 3
        )
        self.ruled_offset = float(snap_cfg.get("baseline_offset_px", -4))
        self.ruled_strength = float(snap_cfg.get("snap_strength", 0.88))

        if self.ruled_snap_active:
            first_lines = [y for y in self.ruled_lines if y >= self.top + 30]
            self.cursor_y = float(first_lines[0] + self.ruled_offset) if first_lines else float(self.top + 24)
        else:
            self.cursor_y = float(self.top + 24)

        self.left_drift = float(rng.uniform(-4.0, 4.0))
        self.margin_phase = float(rng.uniform(0.0, 2.0 * math.pi))
        self.pitch_drift = float(rng.uniform(-0.02, 0.02))

    def snap_cursor_to_ruled(self, min_y: float) -> float:
        """Advance to the next ruled line at/below min_y when ruled-line snapping is active."""
        if not self.ruled_snap_active:
            return min_y
        candidates = [y + self.ruled_offset for y in self.ruled_lines if (y + self.ruled_offset) >= min_y - 12]
        if candidates:
            target = candidates[0]
            return float((1.0 - self.ruled_strength) * min_y + self.ruled_strength * target)
        return min_y

    def bottom_loosen_factor(self, y: Optional[float] = None) -> float:
        yv = self.cursor_y if y is None else y
        frac = (yv - self.top) / max(1.0, float(self.bottom - self.top))
        t = float(np.clip((frac - 0.64) / 0.36, 0.0, 1.0))
        return t * t * (3.0 - 2.0 * t)

    def sample_flow_t(self, y: float) -> float:
        yi = min(self.h - 1, max(0, int(round(y))))
        return float(self.ink_flow_y[yi])

    def next_left_x(self, rng: np.random.Generator, base_offset: float = 0.0) -> float:
        loosen = self.bottom_loosen_factor()
        wobble_lim = float(self.cfg["human_physics"]["line_left_wobble"])
        wave = 2.1 * math.sin(self.cursor_y / 390.0 + self.margin_phase)
        self.left_drift = float(
            np.clip(
                0.80 * self.left_drift + rng.normal(0.0, 1.75 + 0.35 * loosen) + 0.35 * wave,
                -wobble_lim,
                wobble_lim,
            )
        )
        return self.left + base_offset + self.left_drift

    def stamp_patch(
        self,
        alpha_2x: np.ndarray,
        ax_2x: int,
        ay_2x: int,
        x: float,
        y: float,
        angle_deg: float,
        opacity: float,
        color_rgb: Tuple[int, int, int],
        rng: Optional[np.random.Generator] = None,
        double_stroke: bool = False,
        shear_x: float = 0.0,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        pressure_mult: float = 1.0,
    ) -> None:
        if alpha_2x.size == 0:
            return
        h2, w2 = alpha_2x.shape
        pad2 = 12
        padded = cv2.copyMakeBorder(alpha_2x, pad2, pad2, pad2, pad2, cv2.BORDER_CONSTANT, value=0)
        hp, wp = padded.shape
        cx_a, cy_a = float(ax_2x + pad2), float(ay_2x + pad2)

        rad = math.radians(-angle_deg)
        c, s = math.cos(rad), math.sin(rad)
        a00 = scale_x * c
        a01 = -(scale_y * shear_x * c) - scale_y * s
        a10 = scale_x * s
        a11 = -(scale_y * shear_x * s) + scale_y * c
        tx = cx_a - (a00 * cx_a + a01 * cy_a)
        ty = cy_a - (a10 * cx_a + a11 * cy_a)
        M = np.array([[a00, a01, tx], [a10, a11, ty]], dtype=np.float32)

        warped_2x = cv2.warpAffine(padded, M, (wp, hp), flags=cv2.INTER_LINEAR, borderValue=0)

        sx_i = min(self.w - 1, max(0, int(round(x))))
        sy_i = min(self.h - 1, max(0, int(round(y))))
        loc_press = float(self.pressure_map[sy_i, sx_i]) * pressure_mult

        if (w2 >= 68 and h2 >= 68) and (loc_press < 0.93 or (not double_stroke and opacity < 0.87)):
            k_cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
            er = cv2.erode(warped_2x, k_cross)
            w_thin = min(0.16, max(0.0, (0.94 - loc_press) * 1.4))
            warped_2x = np.clip((1.0 - w_thin) * warped_2x.astype(np.float32) + w_thin * er.astype(np.float32), 0, 255).astype(np.uint8)
        elif loc_press > 1.02 or double_stroke:
            k_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            di = cv2.dilate(warped_2x, k_e)
            w_thick = 0.16 if double_stroke else min(0.18, (loc_press - 1.0) * 2.5)
            warped_2x = np.clip((1.0 - w_thick) * warped_2x.astype(np.float32) + w_thick * di.astype(np.float32), 0, 255).astype(np.uint8)

        tw, th = max(1, wp // 2), max(1, hp // 2)
        base_patch = cv2.resize(warped_2x, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

        eff_op = float(np.clip(opacity * (0.92 + 0.08 * loc_press), 0.78, 0.99))
        if rng is not None:
            dry_amp = 0.09 if eff_op >= 0.90 else 0.16
            tex_noise = rng.uniform(1.0 - dry_amp, 1.02, (th, tw)).astype(np.float32)
            tex_noise = cv2.GaussianBlur(tex_noise, (3, 3), 0.55)
            base_patch = np.clip(base_patch * tex_noise, 0.0, 1.0)

        passes = [(0.0, 0.0, eff_op)]
        if double_stroke:
            passes = [(0.0, 0.0, min(0.99, eff_op)), (0.55, 0.35, eff_op * 0.38)]

        bgr = np.array([color_rgb[2], color_rgb[1], color_rgb[0]], dtype=np.float32)
        for ox, oy, op in passes:
            patch = base_patch * op
            px = int(round(x + ox - cx_a / 2.0))
            py = int(round(y + oy - cy_a / 2.0))
            x0, y0 = max(0, px), max(0, py)
            x1, y1 = min(self.w, px + tw), min(self.h, py + th)
            if x1 <= x0 or y1 <= y0:
                continue
            sub_p = patch[y0 - py:y1 - py, x0 - px:x1 - px]
            cur_a = self.ink_alpha[y0:y1, x0:x1]
            new_a = 1.0 - (1.0 - cur_a) * (1.0 - sub_p)
            weight = np.maximum(sub_p, 1e-6)
            self.ink_color[y0:y1, x0:x1] = (
                self.ink_color[y0:y1, x0:x1] * cur_a[:, :, None] + bgr[None, None, :] * weight[:, :, None]
            ) / np.maximum(cur_a[:, :, None] + weight[:, :, None], 1e-6)
            self.ink_alpha[y0:y1, x0:x1] = new_a

    def stamp_line(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        thickness: float,
        color_rgb: Tuple[int, int, int],
        rng: np.random.Generator,
        wobble_amp: float = 1.8,
        overshoot: float = 2.5,
        opacity: float = 0.91,
        taper: bool = True,
        dry_breaks: bool = True,
    ) -> None:
        x1, y1 = p1
        x2, y2 = p2
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        if length < 2:
            return
        ux, uy = dx / length, dy / length
        nx, ny = -uy, ux

        ext_s = float(rng.uniform(0.0, overshoot))
        ext_e = float(rng.uniform(0.0, overshoot))
        sx, sy = x1 - ux * ext_s, y1 - uy * ext_s
        ex, ey = x2 + ux * ext_e, y2 + uy * ext_e

        n_pts = max(12, min(64, int(length / 24)))
        ts = np.linspace(0.0, 1.0, n_pts)
        p1_ph, p2_ph = float(rng.uniform(0, 2 * math.pi)), float(rng.uniform(0, 2 * math.pi))
        bow = float(rng.uniform(-wobble_amp, wobble_amp))
        s_bow = float(rng.uniform(-0.55 * wobble_amp, 0.55 * wobble_amp)) if length >= 160 else 0.0
        pts = []
        for t in ts:
            wave = (
                bow * math.sin(math.pi * t)
                + s_bow * math.sin(2.0 * math.pi * t + p1_ph * 0.5)
                + 0.45 * wobble_amp * math.sin(2.6 * math.pi * t + p1_ph)
                + 0.25 * wobble_amp * math.sin(5.4 * math.pi * t + p2_ph)
                + float(rng.normal(0, 0.30))
            )
            pts.append([sx + (ex - sx) * t + nx * wave, sy + (ey - sy) * t + ny * wave])
        pts_arr = np.array(pts, dtype=np.float32)

        min_x = max(0, int(np.floor(pts_arr[:, 0].min())) - 12)
        max_x = min(self.w, int(np.ceil(pts_arr[:, 0].max())) + 12)
        min_y = max(0, int(np.floor(pts_arr[:, 1].min())) - 12)
        max_y = min(self.h, int(np.ceil(pts_arr[:, 1].max())) + 12)
        if max_x <= min_x or max_y <= min_y:
            return

        lw, lh = max_x - min_x, max_y - min_y
        mask_2x = np.zeros((lh * 2, lw * 2), dtype=np.float32)
        local_pts = (pts_arr - np.array([min_x, min_y])) * 2.0

        base_thick = max(2, int(round(thickness * 2)))
        w_cur = 1.0
        press_peak = float(rng.uniform(0.28, 0.55))
        for idx in range(len(local_pts) - 1):
            t_mid = (idx + 0.5) / max(1, len(local_pts) - 1)
            seg_op = 1.0 - 0.14 * ((t_mid - press_peak) ** 2)
            if taper:
                if t_mid < 0.12:
                    seg_op *= 0.72 + 0.28 * (t_mid / 0.12)
                elif t_mid > 0.78:
                    seg_op *= 0.62 + 0.38 * ((1.0 - t_mid) / 0.22)
            seg_op *= float(rng.uniform(0.88, 1.02))
            if dry_breaks and len(local_pts) >= 10:
                brk_p = 0.08 if t_mid > 0.72 else 0.025
                if float(rng.random()) < brk_p:
                    seg_op *= float(rng.uniform(0.42, 0.75))
            seg_op = float(np.clip(seg_op, 0.35, 1.0))

            w_cur = float(np.clip(0.65 * w_cur + 0.35 * float(rng.uniform(0.80, 1.18)), 0.78, 1.18))
            seg_thick = max(2, int(round(base_thick * w_cur)))
            p_a = tuple(np.round(local_pts[idx]).astype(int))
            p_b = tuple(np.round(local_pts[idx + 1]).astype(int))
            cv2.line(mask_2x, p_a, p_b, seg_op, seg_thick, cv2.LINE_AA)

        mask_1x = cv2.resize(mask_2x, (lw, lh), interpolation=cv2.INTER_AREA).astype(np.float32)
        mask_1x *= float(rng.uniform(max(0.5, opacity - 0.05), min(0.98, opacity + 0.04)))

        cur_a = self.ink_alpha[min_y:max_y, min_x:max_x]
        self.ink_alpha[min_y:max_y, min_x:max_x] = 1.0 - (1.0 - cur_a) * (1.0 - mask_1x)
        bgr = np.array([color_rgb[2], color_rgb[1], color_rgb[0]], dtype=np.float32)
        w_m = np.maximum(mask_1x, 1e-6)
        self.ink_color[min_y:max_y, min_x:max_x] = (
            self.ink_color[min_y:max_y, min_x:max_x] * cur_a[:, :, None] + bgr[None, None, :] * w_m[:, :, None]
        ) / np.maximum(cur_a[:, :, None] + w_m[:, :, None], 1e-6)

    def stamp_arrow(
        self,
        p1: Tuple[float, float],
        p2: Tuple[float, float],
        thickness: float,
        color_rgb: Tuple[int, int, int],
        rng: np.random.Generator,
        head_len: float = 20.0,
    ) -> None:
        self.stamp_line(p1, p2, thickness, color_rgb, rng, wobble_amp=1.8, overshoot=0.8, opacity=0.92, taper=False)
        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        if math.hypot(dx, dy) < 4:
            return
        ang = math.atan2(dy, dx)
        for sign in (-1.0, 1.0):
            wing_ang = ang + math.pi + sign * float(rng.uniform(0.40, 0.56))
            w_len = head_len * float(rng.uniform(0.88, 1.14))
            wx = p2[0] + w_len * math.cos(wing_ang)
            wy = p2[1] + w_len * math.sin(wing_ang)
            self.stamp_line(p2, (wx, wy), thickness * 0.92, color_rgb, rng, wobble_amp=1.0, overshoot=0.5, opacity=0.92, taper=True)

    def composite_and_scan_filter(self, rng: np.random.Generator) -> np.ndarray:
        paper_raw = self.paper_bgr.astype(np.float32)
        paper_gray = cv2.cvtColor(self.paper_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        paper_med = float(np.median(paper_gray))
        local_tex = np.clip(paper_gray / max(paper_med, 1.0), 0.78, 1.15)
        local_bg = cv2.GaussianBlur(paper_gray, (35, 35), 0)

        # Preserve borders/lines if present (skip edge border boost on 'blank' sheets)
        if self.info.get("mode", self.cfg["paper"].get("mode")) != "blank" and "detected_border" in self.info:
            pencil_detail = np.maximum(0.0, local_bg - paper_gray)
            ib = self.info["detected_border"]["inner_box"]
            border_band = np.zeros((self.h, self.w), dtype=np.float32)
            border_band[:min(self.h, ib["top"] + 18), :] = 1.0
            border_band[max(0, ib["bottom"] - 18):, :] = 1.0
            border_band[:, :min(self.w, ib["left"] + 18)] = 1.0
            border_band[:, max(0, ib["right"] - 18):] = 1.0
            pencil_boost = np.where(pencil_detail > 2.5, pencil_detail * (0.18 + 0.52 * border_band), 0.0)
            paper_preserved = np.clip(paper_raw - pencil_boost[:, :, None], 0.0, 255.0)
        else:
            paper_preserved = paper_raw

        ink_bgr = np.where(self.ink_alpha[:, :, None] > 0.002, self.ink_color, 255.0)
        crease_mod = np.clip(paper_gray / np.maximum(local_bg, 1.0), 0.85, 1.06)
        paper_mod = np.clip(0.84 + 0.16 * (local_tex * crease_mod)[:, :, None], 0.74, 1.04)
        ink_factor = (ink_bgr / 255.0) * paper_mod
        multiplied = paper_preserved * np.clip(ink_factor, 0.0, 1.0)
        a3 = np.clip(self.ink_alpha * 0.96, 0.0, 1.0)[:, :, None]
        merged = paper_preserved * (1.0 - a3) + multiplied * a3

        sf = self.cfg["scan_filter"]
        if not sf.get("enabled", True):
            return np.clip(merged, 0.0, 255.0).astype(np.uint8)

        target_offwhite = np.array(sf.get("target_scan_offwhite_bgr", [234.0, 232.0, 230.0]), dtype=np.float32)
        illum_sigma = float(sf.get("illum_blur_sigma", 140.0))
        illum_blend = float(sf.get("illum_flatten_blend", 0.65))
        soft_sigma = float(sf.get("optical_soften_sigma", 0.35))
        usm_amt = float(sf.get("sharpen_amount", 0.22))
        usm_sigma = float(sf.get("sharpen_sigma", 0.85))
        noise_sigma = float(sf.get("sensor_noise_sigma", 1.00))

        illum_field = cv2.GaussianBlur(paper_raw, (0, 0), illum_sigma)
        flattened = merged * (target_offwhite[None, None, :] / np.maximum(illum_field, 24.0))
        global_lift = target_offwhite.mean() / max(paper_med, 1.0)
        unified = illum_blend * flattened + (1.0 - illum_blend) * (merged * global_lift)
        unified = np.clip(unified, 0.0, 255.0)

        lum = 0.114 * unified[:, :, 0] + 0.587 * unified[:, :, 1] + 0.299 * unified[:, :, 2]
        lum_norm = np.clip(lum / 255.0, 1e-4, 1.0)
        lum_target = np.where(
            lum_norm < 0.55,
            lum_norm * 0.94,
            0.55 * 0.94 + (lum_norm - 0.55) * (0.985 - 0.55 * 0.94) / 0.45,
        ) * 255.0
        lum_scale = np.clip(lum_target / np.maximum(lum, 1.0), 0.75, 1.18)
        toned = unified * lum_scale[:, :, None]

        toned_lum = (0.114 * toned[:, :, 0] + 0.587 * toned[:, :, 1] + 0.299 * toned[:, :, 2])[:, :, None]
        chroma_gain = 1.0 + 0.18 * a3
        toned = np.clip(toned_lum + chroma_gain * (toned - toned_lum), 0.0, 242.0)

        soft = cv2.GaussianBlur(toned, (0, 0), soft_sigma)
        blur_usm = cv2.GaussianBlur(soft, (0, 0), usm_sigma)
        sharpened = soft + usm_amt * (soft - blur_usm)

        grain = rng.normal(0.0, noise_sigma, (self.h, self.w, 1)).astype(np.float32)
        return np.clip(sharpened + grain, 0.0, 255.0).astype(np.uint8)


# ---------------------------------------------------------------------------
# Document Renderer
# ---------------------------------------------------------------------------

class DocumentRenderer:
    def __init__(self, cfg: Dict[str, Any], seed: int = 42):
        self.cfg = cfg
        paths = cfg["paths"]
        typo = cfg["typography"]
        self.phys = cfg["human_physics"]
        self.typo = typo
        self.inks = InkPalette(cfg["inks"])

        calib_path = paths["paper_calibration"]
        if not os.path.isfile(calib_path):
            raise FileNotFoundError(f"Missing '{calib_path}'. Run scripts/calibrate_paper.py first.")
        with open(calib_path, "r", encoding="utf-8") as f:
            self.calib = json.load(f)

        self.sheet_keys = self.calib.get("rotation_order", list(self.calib["sheets"].keys()))
        self.diagrams_dir = paths.get("diagrams_dir", "diagrams")
        self.rng = np.random.default_rng(seed)
        self.glyphs = GlyphEngine(
            fonts_dir=paths.get("fonts_dir", "fonts"),
            ligas_json_path=paths.get("ligatures_json", "ligatures.json"),
            overrides_path=paths.get("font_overrides", "font_overrides.json"),
            liga_prob=float(typo.get("ligature_prob", 0.80)),
        )
        self.pages: List[PageBuffer] = []
        self._diagram_counter = 0
        self._recent_variant_hist: Dict[str, List[str]] = {}

    def _new_page(self) -> PageBuffer:
        idx = len(self.pages)
        skey = self.sheet_keys[idx % len(self.sheet_keys)]
        cycle_idx = idx // len(self.sheet_keys)
        page = PageBuffer(skey, self.calib["sheets"][skey], idx + 1, cycle_idx, self.rng, self.cfg)
        self.pages.append(page)
        if self.typo.get("show_page_tag", True):
            self._draw_page_tag(page)
        return page

    def _cur_page(self) -> PageBuffer:
        return self._new_page() if not self.pages else self.pages[-1]

    def _resolve_run_units(self, r: TextRun) -> List[GlyphUnit]:
        if r.units is None:
            allow_lig = r.allow_ligas and (abs(r.scale - 1.0) < 0.08) and (abs(r.dy_ratio) < 0.05)
            r.units = self.glyphs.segment_text_units(r.text, allow_lig, self.rng, self._recent_variant_hist)
        return r.units

    def _prepare_tokens(self, tokens: List[InlineToken], tight_scale: bool = False) -> List[InlineToken]:
        wmin = float(self.phys["word_scale_min"])
        wmax = float(self.phys["word_scale_max"])
        for tok in tokens:
            if tok.kind == "runs":
                for r in tok.runs:
                    self._resolve_run_units(r)
                tok.word_scale = float(self.rng.uniform(0.99, 1.01) if tight_scale else self.rng.uniform(wmin, wmax))
            elif tok.kind == "fraction":
                for r in tok.num_runs:
                    self._resolve_run_units(r)
                for r in tok.den_runs:
                    self._resolve_run_units(r)
                tok.word_scale = float(self.rng.uniform(0.99, 1.01))
            elif tok.kind == "summation":
                for r in tok.sup_runs:
                    self._resolve_run_units(r)
                for r in tok.sub_runs:
                    self._resolve_run_units(r)
                tok.word_scale = float(self.rng.uniform(0.99, 1.01))
        return tokens

    def _draw_page_tag(self, page: PageBuffer) -> None:
        anchor = page.info["page_label_anchor"]
        tag = f"{self.typo.get('page_tag_prefix', 'P-')}{page.page_num}"
        pen = self.inks.resolve_pen("body")
        sz = int(self.typo["page_tag_size"])
        tok = InlineToken(kind="runs", runs=[TextRun(text=tag, pen=pen, allow_ligas=False)], pen=pen)
        self._prepare_tokens([tok], tight_scale=True)
        w = self._measure_token(tok, sz)
        x_start = anchor["x_right"] - w + float(self.rng.uniform(-4, 3))
        y_base = anchor["y_baseline"] + float(self.rng.uniform(-2, 2))
        self._draw_tokens_line(page, [tok], x_start, y_base, sz, tilt_deg=float(self.rng.uniform(-0.30, 0.30)))

    def _measure_runs(self, runs: List[TextRun], base_size: int, word_scale: float = 1.0, squeeze_x: float = 1.0) -> float:
        total = 0.0
        prev_unit: Optional[GlyphUnit] = None
        for r in runs:
            units = self._resolve_run_units(r)
            sz = max(16, int(round(base_size * r.scale)))
            for u in units:
                total += self.glyphs.get_kern_px(prev_unit, u, sz) * word_scale * squeeze_x
                total += self.glyphs.get_unit_advance_px(u, sz) * word_scale * squeeze_x
                prev_unit = u
        return total

    def _measure_token(self, tok: InlineToken, base_size: int, space_scale: float = 1.03) -> float:
        if tok.kind == "space":
            return self.glyphs.get_unit_advance_px(GlyphUnit(" ", "v1", " "), base_size) * space_scale
        if tok.kind == "runs":
            return self._measure_runs(tok.runs, base_size, word_scale=tok.word_scale, squeeze_x=tok.squeeze_x)
        if tok.kind == "fraction":
            w_num = self._measure_runs(tok.num_runs, base_size, word_scale=tok.word_scale)
            w_den = self._measure_runs(tok.den_runs, base_size, word_scale=tok.word_scale)
            return max(w_num, w_den) + base_size * 0.24
        if tok.kind == "summation":
            sym_sz = int(round(base_size * 1.16))
            sym_w = self.glyphs.get_unit_advance_px(GlyphUnit("∑", "v1", "∑"), sym_sz)
            w_sup = self._measure_runs(tok.sup_runs, base_size, word_scale=tok.word_scale) if tok.sup_runs else 0.0
            w_sub = self._measure_runs(tok.sub_runs, base_size, word_scale=tok.word_scale) if tok.sub_runs else 0.0
            return max(sym_w, w_sup, w_sub) + base_size * 0.14
        return 0.0

    def _token_char_len(self, tok: InlineToken) -> int:
        if tok.kind == "runs":
            return sum(len(r.text) for r in tok.runs)
        if tok.kind in ("fraction", "summation"):
            return 4
        return 0

    def _split_long_token(self, tok: InlineToken, max_width: float, base_size: int) -> List[InlineToken]:
        if tok.kind != "runs" or self._measure_token(tok, base_size) <= max_width:
            return [tok]
        raw = "".join(r.text for r in tok.runs)
        if "/" not in raw and "-" not in raw:
            return [tok]
        segs = re.split(r"(?<=[/-])", raw)
        out: List[InlineToken] = []
        buf = ""
        for seg in segs:
            if not seg:
                continue
            cand = buf + seg
            cand_tok = InlineToken(
                kind="runs",
                runs=[TextRun(text=cand, pen=tok.pen, heavy=tok.heavy, underline=tok.underline)],
                pen=tok.pen, heavy=tok.heavy, underline=tok.underline,
            )
            self._prepare_tokens([cand_tok])
            if buf and self._measure_token(cand_tok, base_size) > max_width:
                nt = InlineToken(
                    kind="runs",
                    runs=[TextRun(text=buf, pen=tok.pen, heavy=tok.heavy, underline=tok.underline)],
                    pen=tok.pen, heavy=tok.heavy, underline=tok.underline,
                )
                self._prepare_tokens([nt])
                out.append(nt)
                buf = seg
            else:
                buf = cand
        if buf:
            nt = InlineToken(
                kind="runs",
                runs=[TextRun(text=buf, pen=tok.pen, heavy=tok.heavy, underline=tok.underline)],
                pen=tok.pen, heavy=tok.heavy, underline=tok.underline,
            )
            self._prepare_tokens([nt])
            out.append(nt)
        return out or [tok]

    def _wrap_tokens(self, tokens: List[InlineToken], max_width: float, base_size: int, allow_squeeze: bool = True) -> List[List[InlineToken]]:
        self._prepare_tokens(tokens)
        expanded: List[InlineToken] = []
        for tok in tokens:
            expanded.extend(self._split_long_token(tok, max_width, base_size))
        lines: List[List[InlineToken]] = []
        cur_line: List[InlineToken] = []
        cur_w = 0.0
        squeeze_max = float(self.phys["right_margin_squeeze_max"])

        for tok in expanded:
            tw = self._measure_token(tok, base_size)
            if tok.kind == "space" and not cur_line:
                continue
            if cur_line and cur_w + tw > max_width and tok.kind != "space":
                overflow = (cur_w + tw) - max_width
                if (
                    allow_squeeze
                    and tok.kind == "runs"
                    and len(cur_line) >= 3
                    and 0.0 < overflow <= tw * squeeze_max
                    and self._token_char_len(tok) >= 4
                    and float(self.rng.random()) < 0.68
                ):
                    avail = max_width - cur_w
                    sq = max(0.88, min(0.95, (avail / max(tw, 1.0)) * 0.985))
                    tok.squeeze_x = sq
                    cur_line.append(tok)
                    cur_w += tw * sq
                    continue

                if cur_line and cur_line[-1].kind == "space":
                    cur_line.pop()

                carried: List[InlineToken] = []
                if len([t for t in cur_line if t.kind != "space"]) >= 2:
                    last_tok = cur_line[-1]
                    if last_tok.kind == "runs":
                        last_str = "".join(r.text for r in last_tok.runs)
                        if last_str.startswith(("(", "[", "{")) and len(last_str) <= 5 and last_str.count("(") > last_str.count(")"):
                            carried.append(cur_line.pop())
                            if cur_line and cur_line[-1].kind == "space":
                                cur_line.pop()

                lines.append(cur_line)
                if carried:
                    sp_tok = InlineToken(kind="space", pen=tok.pen, heavy=tok.heavy)
                    cur_line = carried + [sp_tok, tok]
                    cur_w = sum(self._measure_token(t, base_size) for t in cur_line)
                else:
                    cur_line = [tok]
                    cur_w = tw
            else:
                cur_line.append(tok)
                cur_w += tw

        if cur_line and cur_line[-1].kind == "space":
            cur_line.pop()
        if cur_line:
            lines.append(cur_line)

        if len(lines) >= 2:
            last_non_space = [t for t in lines[-1] if t.kind != "space"]
            if len(last_non_space) == 1 and self._token_char_len(last_non_space[0]) <= 8:
                prev_ln = lines[-2]
                prev_non_space_w = sum(self._measure_token(t, base_size) for t in prev_ln if t.kind != "space")
                prev_spaces = sum(1 for t in prev_ln if t.kind == "space") + 1
                orphan_w = self._measure_token(last_non_space[0], base_size)
                space_w = self.glyphs.get_unit_advance_px(GlyphUnit(" ", "v1", " "), base_size)
                if prev_non_space_w + orphan_w + prev_spaces * space_w * 0.78 <= max_width:
                    prev_ln.append(InlineToken(kind="space", pen=last_non_space[0].pen))
                    prev_ln.append(last_non_space[0])
                    lines.pop()
                elif len([t for t in prev_ln if t.kind != "space"]) >= 4:
                    if prev_ln and prev_ln[-1].kind == "space":
                        prev_ln.pop()
                    pulled = prev_ln.pop()
                    if prev_ln and prev_ln[-1].kind == "space":
                        prev_ln.pop()
                    lines[-1] = [pulled, InlineToken(kind="space", pen=pulled.pen)] + last_non_space

        return lines

    def _sample_wave_drift(self, dx: float, tilt_rad: float, wave_knots_x: np.ndarray, wave_knots_y: np.ndarray) -> float:
        return dx * math.tan(tilt_rad) + float(np.interp(dx, wave_knots_x, wave_knots_y))

    def _draw_runs(
        self,
        page: PageBuffer,
        runs: List[TextRun],
        x_start: float,
        base_y: float,
        base_size: int,
        line_origin_x: float,
        tilt_rad: float,
        wave_knots_x: np.ndarray,
        wave_knots_y: np.ndarray,
        slant_knots_y: np.ndarray,
        press_knots_y: np.ndarray,
        space_scale: float = 1.03,
        force_pen: Optional[str] = None,
        force_heavy: bool = False,
        word_scale: float = 1.0,
        squeeze_x: float = 1.0,
        word_press_bias: float = 1.0,
    ) -> Tuple[float, List[Tuple[float, float]]]:
        x = x_start
        prev_unit: Optional[GlyphUnit] = None
        prev_tail_ch: Optional[str] = None
        ul_spans: List[Tuple[float, float]] = []
        ul_start: Optional[float] = None

        word_press = float(np.clip(self.rng.uniform(0.84, 1.08) * word_press_bias, 0.78, 1.12))
        word_slant = float(self.rng.uniform(-0.008, 0.008))
        cur_op = float(self.rng.uniform(0.84, 0.96))

        cy_j = float(self.phys["char_y_jitter"])
        cx_j = float(self.phys["char_x_jitter"])
        c_rot = float(self.phys["char_rot_deg"])
        c_shear_d = float(self.phys["char_shear_delta"])
        c_stretch = float(self.phys["char_stretch_max"])
        op_min = float(self.phys["char_opacity_min"])
        op_max = float(self.phys["char_opacity_max"])

        for r in runs:
            units = self._resolve_run_units(r)
            sz = max(16, int(round(base_size * r.scale)))
            dy_shift = r.dy_ratio * base_size
            pen_name = force_pen if force_pen else r.pen
            is_heavy = r.heavy or force_heavy

            if r.underline and ul_start is None:
                ul_start = x
            elif not r.underline and ul_start is not None:
                ul_spans.append((ul_start, x))
                ul_start = None

            if r.dy_ratio > 0 and prev_tail_ch in ("f", "y", "g", "q", "p", "j"):
                x += max(2.5, base_size * 0.042)

            for u in units:
                if u.render_ch == " ":
                    x += self.glyphs.get_unit_advance_px(u, sz) * space_scale * word_scale * float(self.rng.uniform(0.96, 1.05))
                    prev_unit = u
                    prev_tail_ch = " "
                    continue

                x += self.glyphs.get_kern_px(prev_unit, u, sz) * word_scale * squeeze_x
                tile_2x, ax_2x, ay_2x, adv_1x = self.glyphs.get_2x_glyph(u, sz, rng=self.rng)

                dx_from_start = x - line_origin_x
                line_drift_y = self._sample_wave_drift(dx_from_start, tilt_rad, wave_knots_x, wave_knots_y)
                grad_slant = float(np.interp(dx_from_start, wave_knots_x, slant_knots_y))
                grad_press = float(np.interp(dx_from_start, wave_knots_x, press_knots_y))

                jy = float(self.rng.uniform(-cy_j, cy_j))
                jx = float(self.rng.uniform(-cx_j, cx_j))
                ch_raw = u.orig_text
                if ch_raw == "/":
                    rot = float(self.rng.uniform(-3.8, 3.8))
                    st_amp = 0.06
                elif ch_raw == "&":
                    rot = float(self.rng.uniform(-2.8, 2.8))
                    st_amp = 0.055
                    jy += float(self.rng.uniform(-1.1, 1.1))
                elif ch_raw in (":", ".", ",", "-", "(", ")"):
                    rot = float(self.rng.uniform(-2.2, 2.2))
                    st_amp = 0.05
                else:
                    rot = float(self.rng.uniform(-c_rot, c_rot))
                    st_amp = 0.036 if ch_raw.lower() in ("r", "x", "f", "g", "w", "h", "t", "s") else c_stretch
                shear_x = grad_slant + word_slant + float(self.rng.uniform(-c_shear_d, c_shear_d))
                sx_warp = float(self.rng.uniform(1.0 - st_amp, 1.0 + st_amp)) * word_scale * squeeze_x
                sy_warp = float(self.rng.uniform(1.0 - st_amp, 1.0 + st_amp)) * word_scale
                cur_op = float(np.clip(cur_op + self.rng.uniform(-0.022, 0.022), op_min, op_max))

                flow_t = page.sample_flow_t(base_y + dy_shift)
                flow_press = 1.04 - 0.14 * flow_t
                col_rgb = self.inks.sample(pen_name, self.rng, flow_t=flow_t)
                page.stamp_patch(
                    tile_2x, ax_2x, ay_2x,
                    x + jx, base_y + dy_shift + line_drift_y + jy,
                    rot, cur_op, col_rgb,
                    rng=self.rng,
                    double_stroke=is_heavy,
                    shear_x=shear_x,
                    scale_x=sx_warp,
                    scale_y=sy_warp,
                    pressure_mult=word_press * grad_press * flow_press,
                )

                trk_jitter = float(self.rng.uniform(0.0, 0.45)) if (u.is_liga or u.orig_text in "()[]{}") else float(self.rng.uniform(-0.25, 0.40))
                x += adv_1x * word_scale * squeeze_x + trk_jitter
                prev_unit = u
                prev_tail_ch = u.orig_text[-1]

        if ul_start is not None:
            ul_spans.append((ul_start, x))
        return x, ul_spans

    def _draw_tokens_line(
        self,
        page: PageBuffer,
        tokens: List[InlineToken],
        x_start: float,
        base_y: float,
        base_size: int,
        tilt_deg: Optional[float] = None,
        force_underline: bool = False,
        force_pen: Optional[str] = None,
        force_heavy: bool = False,
        max_width: Optional[float] = None,
        slant_bias: float = 0.0,
        press_bias: float = 1.0,
    ) -> float:
        self._prepare_tokens(tokens)
        loosen = page.bottom_loosen_factor(base_y)
        line_tilt_cfg = float(self.phys["line_tilt_deg"])
        wave_amp_cfg = float(self.phys["line_wave_amp"])
        shear_max = float(self.phys["char_shear_line_max"])

        if page.ruled_snap_active:
            wave_amp_cfg *= 0.35
            line_tilt_cfg *= 0.35

        if tilt_deg is None:
            tilt_amp = line_tilt_cfg * (1.0 + 0.22 * loosen)
            tilt_deg = float(self.rng.uniform(-tilt_amp, tilt_amp))
        tilt_rad = math.radians(tilt_deg)

        wave_knots_x = np.linspace(-60.0, 1750.0, 11)
        walk = np.cumsum(self.rng.normal(0.0, 1.60 + 0.25 * loosen, len(wave_knots_x)))
        walk -= np.mean(walk)
        wave_knots_y = np.clip(walk, -wave_amp_cfg * (1.0 + 0.16 * loosen), wave_amp_cfg * (1.0 + 0.16 * loosen))

        slant_base = slant_bias + float(self.rng.uniform(-0.014, 0.014))
        slant_walk = np.cumsum(self.rng.normal(0.0, 0.007, len(wave_knots_x)))
        slant_knots_y = np.clip(slant_base + slant_walk - np.mean(slant_walk), -shear_max * 1.15, shear_max * 1.15)

        press_walk = np.cumsum(self.rng.normal(0.0, 0.032, len(wave_knots_x)))
        press_knots_y = np.clip(0.97 * press_bias + press_walk - np.mean(press_walk), 0.84, 1.07)

        space_scale = float(self.rng.uniform(0.95, 1.11 + 0.03 * loosen))
        if max_width is not None:
            natural_w = sum(self._measure_token(t, base_size, space_scale) for t in tokens)
            if natural_w > max_width:
                n_sp = sum(1 for t in tokens if t.kind == "space")
                if n_sp > 0:
                    sp_w = self.glyphs.get_unit_advance_px(GlyphUnit(" ", "v1", " "), base_size)
                    non_sp_w = natural_w - n_sp * sp_w * space_scale
                    needed_sp = (max_width - non_sp_w) / max(1e-6, n_sp * sp_w)
                    space_scale = max(0.76, min(1.11, needed_sp))

        x = x_start
        all_ul: List[Tuple[float, float]] = []
        ul_cont_start: Optional[float] = None
        word_ul_segments: List[Tuple[float, float]] = []

        for tok in tokens:
            if tok.kind == "space":
                if tok.underline and ul_cont_start is None:
                    ul_cont_start = x
                elif not tok.underline and ul_cont_start is not None:
                    all_ul.append((ul_cont_start, x))
                    ul_cont_start = None
                x += self.glyphs.get_unit_advance_px(GlyphUnit(" ", "v1", " "), base_size) * space_scale * float(self.rng.uniform(0.90, 1.15))
            elif tok.kind == "runs":
                if tok.underline and ul_cont_start is None:
                    ul_cont_start = x
                w_x0 = x
                x_next, uls = self._draw_runs(
                    page, tok.runs, x, base_y, base_size,
                    x_start, tilt_rad, wave_knots_x, wave_knots_y, slant_knots_y, press_knots_y,
                    space_scale=space_scale,
                    force_pen=force_pen, force_heavy=force_heavy,
                    word_scale=tok.word_scale, squeeze_x=tok.squeeze_x,
                    word_press_bias=press_bias,
                )
                if force_underline:
                    word_ul_segments.append((w_x0, x_next))
                if tok.underline:
                    x = x_next
                else:
                    if ul_cont_start is not None:
                        all_ul.append((ul_cont_start, x))
                        ul_cont_start = None
                    all_ul.extend(uls)
                x = x_next
            elif tok.kind == "fraction":
                if ul_cont_start is not None:
                    all_ul.append((ul_cont_start, x))
                    ul_cont_start = None
                w_num = self._measure_runs(tok.num_runs, base_size, word_scale=tok.word_scale)
                w_den = self._measure_runs(tok.den_runs, base_size, word_scale=tok.word_scale)
                bar_w = max(w_num, w_den) + base_size * 0.16
                frac_x0 = x + base_size * 0.04
                frac_x1 = frac_x0 + bar_w
                drift_mid = self._sample_wave_drift((frac_x0 + frac_x1) * 0.5 - x_start, tilt_rad, wave_knots_x, wave_knots_y)
                bar_y = base_y - base_size * 0.25 + drift_mid

                pen_use = force_pen if force_pen else tok.pen
                self._draw_runs(page, tok.num_runs, frac_x0 + (bar_w - w_num) * 0.5, base_y - base_size * 0.48, base_size, x_start, tilt_rad, wave_knots_x, wave_knots_y, slant_knots_y, press_knots_y, force_pen=pen_use, force_heavy=force_heavy, word_scale=tok.word_scale)
                self._draw_runs(page, tok.den_runs, frac_x0 + (bar_w - w_den) * 0.5, base_y + base_size * 0.34, base_size, x_start, tilt_rad, wave_knots_x, wave_knots_y, slant_knots_y, press_knots_y, force_pen=pen_use, force_heavy=force_heavy, word_scale=tok.word_scale)
                page.stamp_line((frac_x0, bar_y), (frac_x1, bar_y), 3.3, self.inks.sample(pen_use, self.rng), self.rng, wobble_amp=1.8, overshoot=2.4)
                x = frac_x1 + base_size * 0.06
            elif tok.kind == "summation":
                if ul_cont_start is not None:
                    all_ul.append((ul_cont_start, x))
                    ul_cont_start = None
                sym_sz = int(round(base_size * 1.16))
                sym_run = [TextRun(text="∑", scale=sym_sz / float(base_size), pen=tok.pen, heavy=tok.heavy, allow_ligas=False)]
                self._resolve_run_units(sym_run[0])
                sym_w = self._measure_runs(sym_run, base_size, word_scale=tok.word_scale)
                w_sup = self._measure_runs(tok.sup_runs, base_size, word_scale=tok.word_scale) if tok.sup_runs else 0.0
                w_sub = self._measure_runs(tok.sub_runs, base_size, word_scale=tok.word_scale) if tok.sub_runs else 0.0
                block_w = max(sym_w, w_sup, w_sub) + base_size * 0.14
                sx0 = x + base_size * 0.04
                pen_use = force_pen if force_pen else tok.pen
                self._draw_runs(page, sym_run, sx0 + (block_w - sym_w) * 0.5, base_y + base_size * 0.03, base_size, x_start, tilt_rad, wave_knots_x, wave_knots_y, slant_knots_y, press_knots_y, force_pen=pen_use, force_heavy=force_heavy, word_scale=tok.word_scale)
                if tok.sup_runs:
                    self._draw_runs(page, tok.sup_runs, sx0 + (block_w - w_sup) * 0.5, base_y - base_size * 0.78, base_size, x_start, tilt_rad, wave_knots_x, wave_knots_y, slant_knots_y, press_knots_y, force_pen=pen_use, force_heavy=force_heavy, word_scale=tok.word_scale)
                if tok.sub_runs:
                    self._draw_runs(page, tok.sub_runs, sx0 + (block_w - w_sub) * 0.5, base_y + base_size * 0.44, base_size, x_start, tilt_rad, wave_knots_x, wave_knots_y, slant_knots_y, press_knots_y, force_pen=pen_use, force_heavy=force_heavy, word_scale=tok.word_scale)
                x = sx0 + block_w + base_size * 0.04

        if ul_cont_start is not None:
            all_ul.append((ul_cont_start, x))

        if force_underline and x > x_start + 5:
            if len(word_ul_segments) >= 2 and (x - x_start) > 260:
                grouped: List[Tuple[float, float]] = [word_ul_segments[0]]
                for wx0, wx1 in word_ul_segments[1:]:
                    if float(self.rng.random()) < 0.42:
                        grouped.append((wx0, wx1))
                    else:
                        grouped[-1] = (grouped[-1][0], wx1)
                all_ul = grouped
            else:
                all_ul = [(x_start, x)]

        rule_pen = self.inks.resolve_pen("rule")
        for u0, u1 in all_ul:
            drift_s = math.radians(float(self.rng.uniform(-0.85, 0.85)))
            y_off = float(self.rng.uniform(10.5, 16.5))
            d0 = self._sample_wave_drift(u0 - x_start, tilt_rad, wave_knots_x, wave_knots_y)
            d1 = self._sample_wave_drift(u1 - x_start, tilt_rad, wave_knots_x, wave_knots_y)
            y_skew = float(np.clip((u1 - u0) * math.tan(drift_s), -9.0, 9.0))
            y0 = base_y + y_off + d0 + float(self.rng.uniform(-1.8, 1.8))
            y1 = base_y + y_off + d1 + y_skew + float(self.rng.uniform(-1.8, 1.8))
            page.stamp_line(
                (u0, y0), (u1, y1),
                float(self.rng.uniform(2.9, 3.6)),
                self.inks.sample(rule_pen, self.rng),
                self.rng,
                wobble_amp=float(self.rng.uniform(2.5, 3.6)),
                overshoot=float(self.rng.uniform(2.6, 4.8)),
                taper=True,
                dry_breaks=True,
            )
        return x

    def _ensure_space(self, needed_h: float) -> PageBuffer:
        page = self._cur_page()
        if page.cursor_y + needed_h > page.bottom:
            page = self._new_page()
        return page

    def _advance_line(self, page: PageBuffer, factor: float = 1.0) -> None:
        lp = float(self.typo["line_pitch"])
        if page.ruled_snap_active:
            nxt_min = page.cursor_y + max(lp * 0.55, (factor - 0.15) * lp)
            page.cursor_y = page.snap_cursor_to_ruled(nxt_min)
            return
        loosen = page.bottom_loosen_factor()
        lp_var = float(self.phys["line_pitch_var"])
        page.pitch_drift = float(np.clip(0.65 * page.pitch_drift + self.rng.normal(0.0, 0.022), -lp_var, lp_var))
        eff_factor = factor * (1.0 + page.pitch_drift + 0.032 * loosen)
        page.cursor_y += lp * eff_factor

    # --- Block Rendering ---

    def _render_heading(self, block: DocBlock) -> None:
        size = int(self.typo["h1_size"] if block.level == 1 else (self.typo["h2_size"] if block.level == 2 else self.typo["h3_size"]))
        lp = float(self.typo["line_pitch"])
        page = self._cur_page()
        if page.cursor_y > page.top + 80:
            page.cursor_y += float(self.typo["heading_top_gap"])
            page.cursor_y = page.snap_cursor_to_ruled(page.cursor_y)
        page = self._ensure_space(lp * 2.2)

        h_pen = self.inks.resolve_pen("heading")
        tokens = tokenize_rich_text(block.text, default_pen=h_pen, bold_pen=h_pen, default_heavy=True)
        lines = self._wrap_tokens(tokens, page.usable_w, size)
        for ln_toks in lines:
            page = self._ensure_space(lp)
            x0 = page.next_left_x(self.rng)
            self._draw_tokens_line(page, ln_toks, x0, page.cursor_y, size, force_underline=True, force_pen=h_pen, force_heavy=True, max_width=page.usable_w)
            self._advance_line(page, 1.08)
        page.cursor_y += float(self.typo["heading_bot_gap"])

    def _line_has_tall_math(self, ln_toks: List[InlineToken]) -> Tuple[bool, bool]:
        has_frac = any(t.kind == "fraction" for t in ln_toks)
        has_sum = any(t.kind == "summation" for t in ln_toks)
        has_sup_sum = any(t.kind == "summation" and t.sup_runs for t in ln_toks)
        has_sub_sum = any(t.kind == "summation" and t.sub_runs for t in ln_toks)
        return (has_frac or has_sup_sum), (has_frac or has_sub_sum or has_sum)

    def _render_para(self, block: DocBlock) -> None:
        is_q = bool(re.match(r"^\*{0,2}Q\d+[\.\):]", block.text.strip()))
        lp = float(self.typo["line_pitch"])
        page = self._cur_page()
        if is_q and page.cursor_y > page.top + 80:
            page.cursor_y += float(self.typo["q_top_gap"])
            page.cursor_y = page.snap_cursor_to_ruled(page.cursor_y)

        def_pen = self.inks.resolve_pen("question" if is_q else "body")
        bold_pen = self.inks.resolve_pen("bold_lead")
        body_sz = int(self.typo["body_size"])
        para_sz = int(round(body_sz * float(self.rng.uniform(0.968, 1.032))))
        para_slant = float(self.rng.uniform(-0.015, 0.015))
        para_press = float(self.rng.uniform(0.93, 1.05))
        tokens = tokenize_rich_text(block.text, default_pen=def_pen, bold_pen=bold_pen, underline_bold_colon=True, default_heavy=is_q)
        lines = self._wrap_tokens(tokens, page.usable_w, para_sz)
        for ln_toks in lines:
            tall_top, tall_bot = self._line_has_tall_math(ln_toks)
            if tall_top:
                page.cursor_y += 16
            page = self._ensure_space(lp * (0.9 if tall_bot else 0.4))
            x0 = page.next_left_x(self.rng)
            self._draw_tokens_line(page, ln_toks, x0, page.cursor_y, para_sz, max_width=page.usable_w, slant_bias=para_slant, press_bias=para_press)
            self._advance_line(page, 1.24 if tall_bot else 1.0)
        page.cursor_y += float(self.typo["q_bot_gap"] if is_q else self.typo["para_gap"])

    def _render_list_item(self, block: DocBlock) -> None:
        page = self._cur_page()
        lp = float(self.typo["line_pitch"])
        indent = float(self.typo["list_indent"]) + block.level * float(self.typo["nested_indent"])
        body_sz = int(self.typo["body_size"])
        item_sz = int(round(body_sz * float(self.rng.uniform(0.976, 1.024))))
        item_slant = float(self.rng.uniform(-0.014, 0.014))
        item_press = float(self.rng.uniform(0.93, 1.05))

        bul_pen = self.inks.resolve_pen("bullet")
        body_pen = self.inks.resolve_pen("body")
        bold_pen = self.inks.resolve_pen("bold_lead")

        prefix_tok = InlineToken(kind="runs", runs=[TextRun(text=block.prefix, pen=bul_pen, heavy=True)], pen=bul_pen, heavy=True)
        prefix_w = self._measure_token(prefix_tok, item_sz) + item_sz * 0.28
        wrap_w = page.usable_w - indent - prefix_w

        tokens = tokenize_rich_text(block.text, default_pen=body_pen, bold_pen=bold_pen, underline_bold_colon=True)
        lines = self._wrap_tokens(tokens, wrap_w, item_sz)
        for idx, ln_toks in enumerate(lines):
            tall_top, tall_bot = self._line_has_tall_math(ln_toks)
            if tall_top:
                page.cursor_y += 14
            page = self._ensure_space(lp * (0.85 if tall_bot else 0.4))
            x_prefix = page.next_left_x(self.rng, base_offset=indent)
            if idx == 0:
                self._draw_tokens_line(page, [prefix_tok], x_prefix, page.cursor_y, item_sz, slant_bias=item_slant, press_bias=item_press)
                self._draw_tokens_line(page, ln_toks, x_prefix + prefix_w, page.cursor_y, item_sz, max_width=wrap_w, slant_bias=item_slant, press_bias=item_press)
            else:
                hang_x = x_prefix + prefix_w * 0.84
                self._draw_tokens_line(page, ln_toks, hang_x, page.cursor_y, item_sz, max_width=wrap_w, slant_bias=item_slant, press_bias=item_press)
            self._advance_line(page, 1.22 if tall_bot else 0.98)
        page.cursor_y += 10

    def _render_equation(self, block: DocBlock) -> None:
        math_pen = self.inks.resolve_pen("body")
        body_sz = int(self.typo["body_size"])
        lp = float(self.typo["line_pitch"])
        tokens = self._prepare_tokens(_parse_math_expr(block.text, pen=math_pen, heavy=False), tight_scale=True)
        has_tall = any(t.kind in ("fraction", "summation") for t in tokens)
        needed = lp * (1.85 if has_tall else 1.15)
        page = self._ensure_space(needed)
        page.cursor_y += (30 if has_tall else 10)
        page.cursor_y = page.snap_cursor_to_ruled(page.cursor_y)
        total_w = sum(self._measure_token(t, body_sz) for t in tokens)
        x0 = page.left + min(150.0, max(60.0, (page.usable_w - total_w) * 0.25))
        self._draw_tokens_line(page, tokens, x0, page.cursor_y, body_sz, force_pen=math_pen)
        self._advance_line(page, 1.42 if has_tall else 1.05)
        page.cursor_y += 12

    def _render_table(self, block: DocBlock) -> None:
        rows = block.rows
        if not rows:
            return
        n_cols = max(len(r) for r in rows)
        rows = [r + [""] * (n_cols - len(r)) for r in rows]

        tbl_sz = int(self.typo["table_size"])
        lp = float(self.typo["line_pitch"])
        body_pen = self.inks.resolve_pen("body")
        border_pen = self.inks.resolve_pen("table_border")
        cell_pad_x, cell_pad_y, row_pitch = 24, 22, 74

        def layout_for_width(tbl_w: float):
            col_max_lens = [max(6, max(len(normalize_plain(r[c])) for r in rows)) for c in range(n_cols)]
            min_ws = []
            for c in range(n_cols):
                mw = tbl_w * 0.16
                for r in rows:
                    for tok in self._prepare_tokens(tokenize_rich_text(r[c], default_pen=body_pen, bold_pen=body_pen)):
                        if tok.kind != "space":
                            mw = max(mw, self._measure_token(tok, tbl_sz) + 2 * cell_pad_x + 14)
                min_ws.append(mw)
            if sum(min_ws) > tbl_w:
                s = tbl_w / sum(min_ws)
                min_ws = [w * s for w in min_ws]

            total_len = sum(col_max_lens)
            col_ws = [max(min_ws[c], tbl_w * (col_max_lens[c] / total_len)) for c in range(n_cols)]
            for _ in range(4):
                excess = sum(col_ws) - tbl_w
                if abs(excess) < 1.0:
                    break
                slack = [max(0.0, col_ws[c] - min_ws[c]) for c in range(n_cols)]
                tot_slack = sum(slack)
                if tot_slack <= 1e-3:
                    scale_fix = tbl_w / sum(col_ws)
                    col_ws = [w * scale_fix for w in col_ws]
                    break
                for c in range(n_cols):
                    col_ws[c] -= excess * (slack[c] / tot_slack)

            wrapped_rows = []
            row_heights = []
            for r_idx, row in enumerate(rows):
                w_cells = []
                max_lines = 1
                for c_idx, cell_text in enumerate(row):
                    toks = tokenize_rich_text(cell_text, default_pen=body_pen, bold_pen=body_pen, default_heavy=(r_idx == 0))
                    w_lines = self._wrap_tokens(toks, col_ws[c_idx] - 2 * cell_pad_x, tbl_sz)
                    w_cells.append(w_lines)
                    max_lines = max(max_lines, len(w_lines))
                wrapped_rows.append(w_cells)
                row_heights.append(max_lines * row_pitch + 2 * cell_pad_y)
            return col_ws, wrapped_rows, row_heights

        page = self._cur_page()
        col_ws, wrapped_rows, row_heights = layout_for_width(page.usable_w - 20)
        total_h = sum(row_heights) + 20
        new_page = self._ensure_space(total_h)
        if new_page is not page:
            page = new_page
            col_ws, wrapped_rows, row_heights = layout_for_width(page.usable_w - 20)
        x_left = page.left + 10
        y_top = page.cursor_y - 26

        x_edges = [x_left]
        for cw in col_ws:
            x_edges.append(x_edges[-1] + cw)
        y_lines = [y_top]
        for rh in row_heights:
            y_lines.append(y_lines[-1] + rh)

        h_rules = []
        for ry in y_lines:
            ang_rad = math.radians(float(self.rng.uniform(-0.48, 0.48)))
            half_skew = float(np.clip(0.5 * (x_edges[-1] - x_edges[0]) * math.tan(ang_rad), -6.5, 6.5))
            yl = ry - half_skew + float(self.rng.uniform(-1.5, 1.5))
            yr = ry + half_skew + float(self.rng.uniform(-1.5, 1.5))
            xl = x_edges[0] + float(self.rng.uniform(-4.5, 4.5))
            xr = x_edges[-1] + float(self.rng.uniform(-4.5, 4.5))
            h_rules.append((xl, yl, xr, yr))

        cur_y = y_top
        for r_idx, w_cells in enumerate(wrapped_rows):
            rh = row_heights[r_idx]
            xl_r, yl_r, xr_r, yr_r = h_rules[r_idx]
            for c_idx, w_lines in enumerate(w_cells):
                col_x = x_left + sum(col_ws[:c_idx])
                col_center = col_x + col_ws[c_idx] * 0.5
                frac = (col_center - xl_r) / max(1.0, xr_r - xl_r)
                rule_dy = (yl_r + frac * (yr_r - yl_r)) - y_lines[r_idx]
                c_dx = float(self.rng.uniform(-5.5, 5.5))
                c_dy = float(self.rng.uniform(-5.0, 5.0)) + rule_dy * 0.65
                c_tilt = float(self.rng.uniform(-0.48, 0.48))
                c_slant = float(self.rng.uniform(-0.012, 0.012))
                c_press = float(self.rng.uniform(0.92, 1.05))
                c_sz = int(round(tbl_sz * float(self.rng.uniform(0.975, 1.028))))
                max_cell_w = max(60.0, col_ws[c_idx] - 2 * cell_pad_x - abs(c_dx) * 0.6)
                for ln_i, ln_toks in enumerate(w_lines):
                    ln_dx = c_dx + float(self.rng.uniform(-3.0, 3.0))
                    cx0 = col_x + cell_pad_x + ln_dx
                    by = cur_y + cell_pad_y + 50 + ln_i * row_pitch + c_dy + float(self.rng.uniform(-1.8, 1.8))
                    self._draw_tokens_line(
                        page, ln_toks, cx0, by, c_sz,
                        tilt_deg=c_tilt, force_pen=body_pen, force_heavy=(r_idx == 0),
                        max_width=max_cell_w, slant_bias=c_slant, press_bias=c_press,
                    )
            cur_y += rh

        for r_idx, (xl, yl, xr, yr) in enumerate(h_rules):
            is_major = (r_idx in (0, 1, len(h_rules) - 1))
            thick = float(self.rng.uniform(3.0, 3.7)) if is_major else float(self.rng.uniform(2.2, 2.8))
            wob = float(self.rng.uniform(2.6, 3.5)) if is_major else float(self.rng.uniform(2.3, 3.2))
            ovr = float(self.rng.uniform(2.2, 4.8)) if is_major else float(self.rng.uniform(1.5, 3.8))
            op = float(self.rng.uniform(0.88, 0.94)) if is_major else float(self.rng.uniform(0.68, 0.80))
            page.stamp_line((xl, yl), (xr, yr), thick, self.inks.sample(border_pen, self.rng), self.rng, wobble_amp=wob, overshoot=ovr, opacity=op, taper=True, dry_breaks=True)

        tbl_h = max(1.0, y_lines[-1] - y_lines[0])
        for xe in x_edges[1:-1]:
            v_ang = math.radians(float(self.rng.uniform(-0.78, 0.78)))
            v_half_dx = float(np.clip(0.5 * tbl_h * math.tan(v_ang), -6.5, 6.5))
            frac_x = (xe - h_rules[0][0]) / max(1.0, h_rules[0][2] - h_rules[0][0])
            y_top_j = h_rules[0][1] + frac_x * (h_rules[0][3] - h_rules[0][1]) + float(self.rng.uniform(-4.5, 4.5))
            y_bot_j = h_rules[-1][1] + frac_x * (h_rules[-1][3] - h_rules[-1][1]) + float(self.rng.uniform(-4.5, 4.5))
            xt = xe - v_half_dx + float(self.rng.uniform(-2.5, 2.5))
            xb = xe + v_half_dx + float(self.rng.uniform(-2.5, 2.5))
            page.stamp_line((xt, y_top_j), (xb, y_bot_j), float(self.rng.uniform(2.9, 3.5)), self.inks.sample(border_pen, self.rng), self.rng, wobble_amp=float(self.rng.uniform(2.5, 3.4)), overshoot=float(self.rng.uniform(2.2, 4.8)), opacity=0.91, taper=True, dry_breaks=True)

        page.cursor_y = page.snap_cursor_to_ruled(y_lines[-1] + lp * 0.85)

    def _parse_inline_block_spec(self, desc: str) -> Optional[dict]:
        m = re.match(r"^(BLOCKS|FLOW|CYCLE)\s*:\s*(.+)$", desc.strip(), re.IGNORECASE)
        if not m:
            return None
        mode = m.group(1).lower()
        parts = [p.strip() for p in re.split(r"\s*->\s*", m.group(2).strip()) if p.strip()]
        nodes, edges = [], []
        pending_edge_label = ""
        for p in parts:
            if p.startswith("[") and p.endswith("]"):
                label_lines = [ln.strip() for ln in re.split(r"\s+/\s+|\\n", p[1:-1]) if ln.strip()]
                nid = f"n{len(nodes)}"
                nodes.append({"id": nid, "lines": label_lines})
                if len(nodes) == 1 and pending_edge_label:
                    edges.append({"from": "__IN__", "to": nid, "label": pending_edge_label})
                    pending_edge_label = ""
                elif len(nodes) >= 2:
                    edges.append({"from": nodes[-2]["id"], "to": nid, "label": pending_edge_label})
                    pending_edge_label = ""
            else:
                pending_edge_label = p
        if pending_edge_label and nodes:
            edges.append({"from": nodes[-1]["id"], "to": "__OUT__", "label": pending_edge_label})
        return {"mode": mode, "nodes": nodes, "edges": edges}

    def _render_hand_drawn_blocks(self, spec: dict, caption: str) -> None:
        nodes = spec.get("nodes", [])
        edges = spec.get("edges", [])
        mode = spec.get("mode", "blocks")
        if not nodes:
            return

        page = self._cur_page()
        n = len(nodes)
        box_sz = int(self.typo["diagram_box_size"])
        edge_sz = int(self.typo["diagram_edge_size"])
        lbl_pen = self.inks.resolve_pen("body")
        stroke_pen = self.inks.resolve_pen("diagram_stroke")
        box_pad_x, box_pad_y, line_h = 28, 22, 56

        edge_widths: Dict[Tuple[str, str], float] = {}
        edge_toks_map: Dict[Tuple[str, str], List[InlineToken]] = {}
        for ed in edges:
            lbl = ed.get("label", "")
            if lbl:
                is_math_lbl = any(c in lbl for c in "()[]=_^") or len(lbl.strip()) <= 3
                toks = self._prepare_tokens(tokenize_rich_text(lbl, default_pen=lbl_pen, bold_pen=lbl_pen, allow_ligas=not is_math_lbl), tight_scale=True)
                edge_toks_map[(ed["from"], ed["to"])] = toks
                edge_widths[(ed["from"], ed["to"])] = sum(self._measure_token(t, edge_sz) for t in toks)

        box_sizes = []
        for nd in nodes:
            lines = nd.get("lines", [nd.get("label", "")])
            line_toks = [
                self._prepare_tokens(
                    tokenize_rich_text(
                        ln,
                        default_pen=lbl_pen,
                        bold_pen=lbl_pen,
                        allow_ligas=not (any(c in ln for c in "()[]=_^") and len(ln.strip()) <= 8),
                    ),
                    tight_scale=True,
                )
                for ln in lines
            ]
            max_lw = max((sum(self._measure_token(t, box_sz) for t in toks) for toks in line_toks), default=80.0)
            bw = max(165.0, max_lw + 2 * box_pad_x)
            bh = max(110.0, len(lines) * line_h + 2 * box_pad_y)
            box_sizes.append((bw, bh, line_toks))

        if mode == "cycle" and n == 4:
            left_w = max(box_sizes[0][0], box_sizes[3][0])
            right_w = max(box_sizes[1][0], box_sizes[2][0])
            top_h = max(box_sizes[0][1], box_sizes[1][1])
            bot_h = max(box_sizes[2][1], box_sizes[3][1])
            v_gap = 112.0
            total_h = top_h + bot_h + v_gap + (125 if caption else 50)
            if page.cursor_y + total_h > page.bottom:
                page = self._new_page()
            h_gap = min(210.0, max(120.0, page.usable_w - left_w - right_w - 80.0))
            total_w = left_w + right_w + h_gap
            x0 = page.left + max(0.0, (page.usable_w - total_w) * 0.5)
            y0 = page.cursor_y - 6
            coords = [
                (x0, y0, x0 + left_w, y0 + top_h),
                (x0 + left_w + h_gap, y0, x0 + left_w + h_gap + right_w, y0 + top_h),
                (x0 + left_w + h_gap, y0 + top_h + v_gap, x0 + left_w + h_gap + right_w, y0 + top_h + v_gap + bot_h),
                (x0, y0 + top_h + v_gap, x0 + left_w, y0 + top_h + v_gap + bot_h),
            ]
            for idx, (bx0, by0, bx1, by1) in enumerate(coords):
                self._draw_hand_box_with_labels(page, bx0, by0, bx1, by1, box_sizes[idx][2], line_h, box_sz, lbl_pen, stroke_pen)

            ink_s = self.inks.sample(stroke_pen, self.rng)
            my_top, my_bot = (coords[0][1] + coords[0][3]) * 0.5, (coords[2][1] + coords[2][3]) * 0.5
            mx_right, mx_left = (coords[1][0] + coords[1][2]) * 0.5, (coords[0][0] + coords[0][2]) * 0.5
            page.stamp_arrow((coords[0][2] + 4, my_top), (coords[1][0] - 6, my_top), 3.2, ink_s, self.rng, head_len=18)
            page.stamp_arrow((mx_right, coords[1][3] + 4), (mx_right, coords[2][1] - 6), 3.2, ink_s, self.rng, head_len=18)
            page.stamp_arrow((coords[2][0] - 4, my_bot), (coords[3][2] + 6, my_bot), 3.2, ink_s, self.rng, head_len=18)
            page.stamp_arrow((mx_left, coords[3][1] - 4), (mx_left, coords[0][3] + 6), 3.2, ink_s, self.rng, head_len=18)
            page.cursor_y = y0 + top_h + v_gap + bot_h + 74
        elif mode == "flow" and n > 3:
            max_bw = min(page.usable_w * 0.62, max(b[0] for b in box_sizes))
            arrow_gap = 68.0
            total_h = sum(b[1] for b in box_sizes) + (n - 1) * arrow_gap + (110 if caption else 40)
            if page.cursor_y + total_h > page.bottom:
                page = self._new_page()

            cy = page.cursor_y - 10
            centers: Dict[str, Tuple[float, float, float, float]] = {}
            for idx, (bw, bh, line_toks) in enumerate(box_sizes):
                bw_use = max(bw, max_bw * 0.85)
                bx0 = page.left + (page.usable_w - bw_use) * 0.5 + float(self.rng.uniform(-4, 4))
                by0, bx1, by1 = cy, bx0 + bw_use, cy + bh
                centers[nodes[idx]["id"]] = (bx0, by0, bx1, by1)
                self._draw_hand_box_with_labels(page, bx0, by0, bx1, by1, line_toks, line_h, box_sz, lbl_pen, stroke_pen)
                cy = by1 + arrow_gap

            for ed in edges:
                f_id, t_id, lbl = ed["from"], ed["to"], ed.get("label", "")
                if f_id in centers and t_id in centers:
                    _, _, _, fy1 = centers[f_id]
                    _, ty0, _, _ = centers[t_id]
                    mx = (centers[f_id][0] + centers[f_id][2]) * 0.5
                    page.stamp_arrow((mx, fy1 + 2), (mx, ty0 - 4), 3.2, self.inks.sample(stroke_pen, self.rng), self.rng, head_len=18)
                    if lbl:
                        toks = edge_toks_map.get((f_id, t_id)) or self._prepare_tokens(tokenize_rich_text(lbl, default_pen=lbl_pen, bold_pen=lbl_pen), tight_scale=True)
                        self._draw_tokens_line(page, toks, mx + 16, (fy1 + ty0) * 0.5 + 14, edge_sz, force_pen=lbl_pen)
            page.cursor_y = cy - arrow_gap + 68
        else:
            has_in = any(e["from"] == "__IN__" for e in edges)
            has_out = any(e["to"] == "__OUT__" for e in edges)
            in_lbl_w = max((edge_widths.get((e["from"], e["to"]), 0.0) for e in edges if e["from"] == "__IN__"), default=0.0)
            out_lbl_w = max((edge_widths.get((e["from"], e["to"]), 0.0) for e in edges if e["to"] == "__OUT__"), default=0.0)
            mid_lbl_w = max((edge_widths.get((e["from"], e["to"]), 0.0) for e in edges if e["from"] != "__IN__" and e["to"] != "__OUT__"), default=0.0)

            in_len = max(124.0, in_lbl_w + 38.0) if has_in else 0.0
            out_len = max(124.0, out_lbl_w + 38.0) if has_out else 0.0
            gap_w = max(142.0, mid_lbl_w + 46.0)
            total_boxes_w = sum(b[0] for b in box_sizes)
            total_needed_w = in_len + out_len + total_boxes_w + max(0, n - 1) * gap_w

            if total_needed_w > page.usable_w - 16:
                excess = total_needed_w - (page.usable_w - 16)
                n_gaps = max(1, (n - 1) + (1 if has_in else 0) + (1 if has_out else 0))
                shrink = excess / n_gaps
                gap_w = max(mid_lbl_w + 28.0, gap_w - shrink)
                if has_in:
                    in_len = max(in_lbl_w + 24.0, in_len - shrink)
                if has_out:
                    out_len = max(out_lbl_w + 24.0, out_len - shrink)
                total_needed_w = in_len + out_len + total_boxes_w + max(0, n - 1) * gap_w

            max_bh = max(b[1] for b in box_sizes)
            needed_h = max_bh + (125 if caption else 50)
            if page.cursor_y + needed_h > page.bottom:
                page = self._new_page()

            x_cur = page.left + max(0.0, (page.usable_w - total_needed_w) * 0.5)
            y_mid = page.cursor_y + max_bh * 0.5 - 10
            boxes_rect: Dict[str, Tuple[float, float, float, float]] = {}
            if has_in:
                x_cur += in_len

            for idx, (bw, bh, line_toks) in enumerate(box_sizes):
                by0 = y_mid - bh * 0.5 + float(self.rng.uniform(-2.8, 2.8))
                by1, bx0, bx1 = by0 + bh, x_cur, x_cur + bw
                boxes_rect[nodes[idx]["id"]] = (bx0, by0, bx1, by1)
                self._draw_hand_box_with_labels(page, bx0, by0, bx1, by1, line_toks, line_h, box_sz, lbl_pen, stroke_pen)
                x_cur = bx1 + gap_w

            for ed in edges:
                f_id, t_id, lbl = ed["from"], ed["to"], ed.get("label", "")
                if f_id == "__IN__" and t_id in boxes_rect:
                    bx0, by0, _, by1 = boxes_rect[t_id]
                    ay = (by0 + by1) * 0.5 + float(self.rng.uniform(-2, 2))
                    ax0, ax1 = bx0 - in_len + 4, bx0 - 4
                    page.stamp_arrow((ax0, ay), (ax1, ay), 3.2, self.inks.sample(stroke_pen, self.rng), self.rng, head_len=18)
                    if lbl:
                        toks = edge_toks_map.get((f_id, t_id)) or self._prepare_tokens(tokenize_rich_text(lbl, default_pen=lbl_pen, bold_pen=lbl_pen), tight_scale=True)
                        lw = edge_widths.get((f_id, t_id)) or sum(self._measure_token(t, edge_sz) for t in toks)
                        self._draw_tokens_line(page, toks, (ax0 + ax1 - lw) * 0.5, ay - 24, edge_sz, force_pen=lbl_pen)
                elif t_id == "__OUT__" and f_id in boxes_rect:
                    _, by0, bx1, by1 = boxes_rect[f_id]
                    ay = (by0 + by1) * 0.5 + float(self.rng.uniform(-2, 2))
                    ax0, ax1 = bx1 + 2, bx1 + out_len - 4
                    page.stamp_arrow((ax0, ay), (ax1, ay), 3.2, self.inks.sample(stroke_pen, self.rng), self.rng, head_len=18)
                    if lbl:
                        toks = edge_toks_map.get((f_id, t_id)) or self._prepare_tokens(tokenize_rich_text(lbl, default_pen=lbl_pen, bold_pen=lbl_pen), tight_scale=True)
                        lw = edge_widths.get((f_id, t_id)) or sum(self._measure_token(t, edge_sz) for t in toks)
                        self._draw_tokens_line(page, toks, (ax0 + ax1 - lw) * 0.5, ay - 24, edge_sz, force_pen=lbl_pen)
                elif f_id in boxes_rect and t_id in boxes_rect:
                    _, fby0, fbx1, fby1 = boxes_rect[f_id]
                    tbx0, tby0, _, tby1 = boxes_rect[t_id]
                    ay0, ay1 = (fby0 + fby1) * 0.5, (tby0 + tby1) * 0.5
                    page.stamp_arrow((fbx1 + 2, ay0), (tbx0 - 4, ay1), 3.2, self.inks.sample(stroke_pen, self.rng), self.rng, head_len=18)
                    if lbl:
                        toks = edge_toks_map.get((f_id, t_id)) or self._prepare_tokens(tokenize_rich_text(lbl, default_pen=lbl_pen, bold_pen=lbl_pen), tight_scale=True)
                        lw = edge_widths.get((f_id, t_id)) or sum(self._measure_token(t, edge_sz) for t in toks)
                        self._draw_tokens_line(page, toks, (fbx1 + tbx0 - lw) * 0.5, (ay0 + ay1) * 0.5 - 24, edge_sz, force_pen=lbl_pen)

            page.cursor_y = y_mid + max_bh * 0.5 + 72

        if caption:
            self._render_caption(page, caption)
        page.cursor_y = page.snap_cursor_to_ruled(page.cursor_y)

    def _draw_hand_box_with_labels(
        self,
        page: PageBuffer,
        bx0: float,
        by0: float,
        bx1: float,
        by1: float,
        line_toks: List[List[InlineToken]],
        line_h: float,
        box_sz: int,
        lbl_pen: str,
        stroke_pen: str,
    ) -> None:
        c = [
            (bx0 + float(self.rng.uniform(-2.6, 2.6)), by0 + float(self.rng.uniform(-2.4, 2.4))),
            (bx1 + float(self.rng.uniform(-2.6, 2.6)), by0 + float(self.rng.uniform(-2.4, 2.4))),
            (bx1 + float(self.rng.uniform(-2.6, 2.6)), by1 + float(self.rng.uniform(-2.4, 2.4))),
            (bx0 + float(self.rng.uniform(-2.6, 2.6)), by1 + float(self.rng.uniform(-2.4, 2.4))),
        ]
        for k in range(4):
            page.stamp_line(c[k], c[(k + 1) % 4], 3.3, self.inks.sample(stroke_pen, self.rng), self.rng, wobble_amp=2.6, overshoot=3.8, opacity=0.92, taper=False)

        n_lines = len(line_toks)
        bw, bh = bx1 - bx0, by1 - by0
        block_h = (n_lines - 1) * line_h + box_sz * 0.58
        first_base_y = by0 + (bh - block_h) * 0.5 + box_sz * 0.58
        box_tilt = float(self.rng.uniform(-0.38, 0.38))

        for i, toks in enumerate(line_toks):
            lw = sum(self._measure_token(t, box_sz) for t in toks)
            self._draw_tokens_line(page, toks, bx0 + (bw - lw) * 0.5, first_base_y + i * line_h, box_sz, tilt_deg=box_tilt, force_pen=lbl_pen)

    def _render_caption(self, page: PageBuffer, cap_text: str) -> None:
        cap_sz = int(self.typo["caption_size"])
        lp = float(self.typo["line_pitch"])
        cap_pen = self.inks.resolve_pen("body")
        rule_pen = self.inks.resolve_pen("rule")
        cap_toks = tokenize_rich_text(cap_text, default_pen=cap_pen, bold_pen=cap_pen)
        cap_lines = self._wrap_tokens(cap_toks, page.usable_w - 40, cap_sz)
        for ln_idx, ln_toks in enumerate(cap_lines):
            page = self._ensure_space(lp * 0.5)
            ln_w = sum(self._measure_token(t, cap_sz) for t in ln_toks)
            cap_x = page.left + max(0.0, (page.usable_w - ln_w) * 0.5)
            self._draw_tokens_line(page, ln_toks, cap_x, page.cursor_y, cap_sz, force_pen=cap_pen)
            if ln_idx == 0 and ":" in cap_text:
                pre = cap_text.split(":", 1)[0] + ":"
                u_end = cap_x + self._measure_runs([TextRun(text=pre)], cap_sz) - 2
                page.stamp_line((cap_x, page.cursor_y + 12), (u_end, page.cursor_y + 12), 3.1, self.inks.sample(rule_pen, self.rng), self.rng, wobble_amp=2.2, overshoot=3.0, taper=True)
            self._advance_line(page, 1.05)
        page.cursor_y += 14

    def _find_diagram_file(self, desc: str, ext: str) -> Optional[str]:
        if os.path.isfile(desc) and desc.lower().endswith(ext):
            return desc
        candidate = os.path.join(self.diagrams_dir, f"diagram_{self._diagram_counter:02d}{ext}")
        return candidate if os.path.isfile(candidate) else None

    def _render_diagram(self, block: DocBlock) -> None:
        self._diagram_counter += 1
        inline_spec = self._parse_inline_block_spec(block.diagram_desc)
        if inline_spec:
            self._render_hand_drawn_blocks(inline_spec, block.caption)
            return

        json_path = self._find_diagram_file(block.diagram_desc, ".json")
        if json_path:
            with open(json_path, "r", encoding="utf-8") as f:
                spec = json.load(f)
            self._render_hand_drawn_blocks(spec, block.caption)
            return

        diag_path = self._find_diagram_file(block.diagram_desc, ".png")
        if not diag_path:
            raise FileNotFoundError(
                f"Diagram not found for [DIAGRAM: {block.diagram_desc}]. Use BLOCKS:/FLOW:/CYCLE: inline or supply diagram_{self._diagram_counter:02d}.json/.png."
            )

        raw = cv2.imread(diag_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise RuntimeError(f"Failed to read diagram image: {diag_path}")

        if raw.ndim == 3 and raw.shape[2] == 4:
            bgr, a_chan = raw[:, :, :3], raw[:, :, 3].astype(np.float32) / 255.0
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
            lum_ink = np.clip((238.0 - gray) / 135.0, 0.0, 1.0)
            ink_mask = np.minimum(a_chan, lum_ink) if np.mean(a_chan) > 0.9 else a_chan
        else:
            gray = cv2.cvtColor(raw, cv2.COLOR_BGR2GRAY).astype(np.float32)
            ink_mask = np.clip((236.0 - gray) / 130.0, 0.0, 1.0)
            ink_mask[gray > 238] = 0.0

        nz = np.where(ink_mask > 0.05)
        if len(nz[0]) > 0:
            y0, y1 = max(0, int(nz[0].min()) - 6), min(ink_mask.shape[0], int(nz[0].max()) + 7)
            x0, x1 = max(0, int(nz[1].min()) - 6), min(ink_mask.shape[1], int(nz[1].max()) + 7)
            ink_mask = ink_mask[y0:y1, x0:x1]

        page = self._cur_page()
        lp = float(self.typo["line_pitch"])
        max_diag_w = int(page.usable_w * 0.84)
        avail_h = page.bottom - page.cursor_y - (lp if block.caption else 20)
        dh, dw = ink_mask.shape
        scale = min(max_diag_w / max(dw, 1), 540.0 / max(dh, 1))
        if dh * scale > avail_h and avail_h < 420:
            page = self._new_page()
            scale = min(max_diag_w / max(dw, 1), 540.0 / max(dh, 1))

        new_w, new_h = max(10, int(round(dw * scale))), max(10, int(round(dh * scale)))
        resized_mask = np.clip(cv2.resize(ink_mask, (new_w, new_h), interpolation=cv2.INTER_AREA) * 1.18, 0.0, 0.95)
        dx = page.left + (page.usable_w - new_w) // 2
        dy = int(page.cursor_y - 20)
        x0, y0 = max(0, dx), max(0, dy)
        x1, y1 = min(page.w, dx + new_w), min(page.h, dy + new_h)
        sub_m = resized_mask[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
        cur_a = page.ink_alpha[y0:y1, x0:x1]
        page.ink_alpha[y0:y1, x0:x1] = 1.0 - (1.0 - cur_a) * (1.0 - sub_m)

        stroke_rgb = self.inks.sample(self.inks.resolve_pen("diagram_stroke"), self.rng)
        bgr_ink = np.array([stroke_rgb[2], stroke_rgb[1], stroke_rgb[0]], dtype=np.float32)
        w_m = np.maximum(sub_m, 1e-6)
        page.ink_color[y0:y1, x0:x1] = (
            page.ink_color[y0:y1, x0:x1] * cur_a[:, :, None] + bgr_ink[None, None, :] * w_m[:, :, None]
        ) / np.maximum(cur_a[:, :, None] + w_m[:, :, None], 1e-6)

        page.cursor_y = dy + new_h + 72
        if block.caption:
            self._render_caption(page, block.caption)
        page.cursor_y = page.snap_cursor_to_ruled(page.cursor_y)

    def _render_vcenter(self, block: DocBlock) -> None:
        page = self._cur_page()
        lp = float(self.typo["line_pitch"])
        h_pen = self.inks.resolve_pen("heading")
        body_pen = self.inks.resolve_pen("body")
        bold_pen = self.inks.resolve_pen("bold_lead")
        rule_pen = self.inks.resolve_pen("rule")
        items = []
        total_h = 0.0
        for raw_ln in block.lines:
            hm = re.match(r"^(#{1,3})\s+(.*)$", raw_ln)
            if hm:
                sz = 96 if len(hm.group(1)) == 1 else int(self.typo["h2_size"])
                toks = tokenize_rich_text(hm.group(2).strip(), default_pen=h_pen, bold_pen=h_pen, default_heavy=True)
                lines = self._wrap_tokens(toks, page.usable_w, sz)
                items.append(("heading", sz, lines))
                total_h += len(lines) * lp * 1.25 + 64
            else:
                sz = int(self.typo["body_size"])
                toks = tokenize_rich_text(raw_ln, default_pen=body_pen, bold_pen=bold_pen, underline_bold_colon=True)
                lines = self._wrap_tokens(toks, page.usable_w, sz)
                items.append(("line", sz, lines))
                total_h += len(lines) * lp * 1.05 + 14

        avail_h = page.bottom - page.top
        page.cursor_y = max(page.top + 80.0, page.top + (avail_h - total_h) * 0.44)

        for kind, sz, lines in items:
            if kind == "heading":
                for ln_toks in lines:
                    lw = sum(self._measure_token(t, sz) for t in ln_toks)
                    x0 = page.left + max(0.0, (page.usable_w - lw) * 0.5) + float(self.rng.uniform(-4, 4))
                    x1 = self._draw_tokens_line(page, ln_toks, x0, page.cursor_y, sz, force_underline=False, force_pen=h_pen, force_heavy=True)
                    y_u1 = page.cursor_y + 18 + float(self.rng.uniform(-1.5, 1.5))
                    page.stamp_line((x0 - 12, y_u1), (x1 + 12, y_u1), 3.6, self.inks.sample(rule_pen, self.rng), self.rng, wobble_amp=2.4, overshoot=4.0, taper=True)
                    accent_w = (x1 - x0) * 0.52
                    ax0 = (x0 + x1 - accent_w) * 0.5
                    page.stamp_line((ax0, y_u1 + 15), (ax0 + accent_w, y_u1 + 15), 2.8, self.inks.sample(rule_pen, self.rng), self.rng, wobble_amp=2.0, overshoot=3.0, taper=True)
                    page.cursor_y += lp * 1.25
                page.cursor_y += 58
            else:
                for ln_toks in lines:
                    lw = sum(self._measure_token(t, sz) for t in ln_toks)
                    x0 = page.left + max(0.0, (page.usable_w - lw) * 0.5) + float(self.rng.uniform(-3, 3))
                    self._draw_tokens_line(page, ln_toks, x0, page.cursor_y, sz)
                    page.cursor_y += lp * 1.05
                page.cursor_y += 14

    def _render_box(self, block: DocBlock) -> None:
        sz = int(self.typo["table_size"])
        pad_x, row_pitch = 38.0, 72.0
        body_pen = self.inks.resolve_pen("body")
        bold_pen = self.inks.resolve_pen("bold_lead")
        rule_pen = self.inks.resolve_pen("rule")

        page = self._cur_page()
        is_top_banner = (page.cursor_y <= page.top + 60) and ("detected_border" in page.info) and (page.info.get("mode") != "blank")
        max_inner_w = page.usable_w - 2.0 * pad_x - 20.0
        all_lines: List[List[InlineToken]] = []
        max_lw = 0.0
        for raw_ln in block.lines:
            toks = tokenize_rich_text(raw_ln, default_pen=body_pen, bold_pen=bold_pen, underline_bold_colon=False)
            wrapped = self._wrap_tokens(toks, max_inner_w, sz, allow_squeeze=False)
            for wl in wrapped:
                max_lw = max(max_lw, sum(self._measure_token(t, sz) for t in wl))
                all_lines.append(wl)
        if not all_lines:
            return

        if is_top_banner:
            db = page.info["detected_border"]
            lx_top, lx_bot = db["left_x_top_to_bottom"]
            rx_top, rx_bot = db["right_x_top_to_bottom"]
            ty_left, ty_right = db["top_y_left_to_right"]

            def interp_x(x_t: float, x_b: float, yv: float) -> float:
                return x_t + (x_b - x_t) * (yv / max(1.0, float(page.h)))

            first_base_y = max(ty_left, ty_right) + 45.0 + sz * 0.68
            y1_base = first_base_y + (len(all_lines) - 1) * row_pitch + 30.0
            p_left = (interp_x(lx_top, lx_bot, y1_base) + 2.0, y1_base + float(self.rng.uniform(-1.5, 1.5)))
            p_right = (interp_x(rx_top, rx_bot, y1_base) - 2.0, y1_base + float(self.rng.uniform(-1.5, 1.5)))
            page.stamp_line(p_left, p_right, 3.3, self.inks.sample(rule_pen, self.rng), self.rng, wobble_amp=2.0, overshoot=2.5, opacity=0.92, taper=False)

            for idx, ln_toks in enumerate(all_lines):
                tx = page.left + float(self.rng.uniform(-2.0, 2.0))
                self._draw_tokens_line(page, ln_toks, tx, first_base_y + idx * row_pitch, sz, tilt_deg=float(self.rng.uniform(-0.22, 0.22)))
            page.cursor_y = page.snap_cursor_to_ruled(max(p_left[1], p_right[1]) + 18.0)
            return

        pad_y = 22.0
        bw = min(float(page.usable_w), max_lw + 2.0 * pad_x + 48.0)
        bh = pad_y * 2.0 + (len(all_lines) - 1) * row_pitch + sz * 0.68
        page = self._ensure_space(bh + 32.0)

        bx0 = page.left + float(self.rng.uniform(-3.0, 3.0))
        by0 = page.cursor_y - 26.0
        bx1, by1 = bx0 + bw, by0 + bh
        c = [
            (bx0 + float(self.rng.uniform(-2.2, 2.2)), by0 + float(self.rng.uniform(-2.0, 2.0))),
            (bx1 + float(self.rng.uniform(-2.2, 2.2)), by0 + float(self.rng.uniform(-2.0, 2.0))),
            (bx1 + float(self.rng.uniform(-2.2, 2.2)), by1 + float(self.rng.uniform(-2.0, 2.0))),
            (bx0 + float(self.rng.uniform(-2.2, 2.2)), by1 + float(self.rng.uniform(-2.0, 2.0))),
        ]
        for k in range(4):
            page.stamp_line(c[k], c[(k + 1) % 4], 3.3, self.inks.sample(rule_pen, self.rng), self.rng, wobble_amp=2.2, overshoot=3.6, opacity=0.92, taper=False)

        first_base_y = by0 + pad_y + sz * 0.68
        for idx, ln_toks in enumerate(all_lines):
            self._draw_tokens_line(page, ln_toks, bx0 + pad_x + float(self.rng.uniform(-2.0, 2.0)), first_base_y + idx * row_pitch, sz, tilt_deg=float(self.rng.uniform(-0.22, 0.22)))
        page.cursor_y = page.snap_cursor_to_ruled(by1 + 14.0)

    # --- Public Pipeline & Optional PDF Size Target ---

    def _encode_pdf_bytes(self, final_pages: List[Tuple[PageBuffer, np.ndarray]], pdf_dpi: int, pdf_quality: int) -> bytes:
        jpeg_blobs: List[bytes] = []
        for p, final_bgr in final_pages:
            scale = pdf_dpi / float(p.info.get("dpi", 250))
            pdf_w = max(1, int(round(p.w * scale)))
            pdf_h = max(1, int(round(p.h * scale)))
            rgb = cv2.cvtColor(cv2.resize(final_bgr, (pdf_w, pdf_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            buf = io.BytesIO()
            Image.fromarray(rgb).save(buf, format="JPEG", quality=pdf_quality, dpi=(pdf_dpi, pdf_dpi), optimize=True)
            jpeg_blobs.append(buf.getvalue())
        return img2pdf.convert(jpeg_blobs)

    def render_markdown(
        self,
        md_text: str,
        out_dir: str = "output",
        prefix: str = "page_",
        pdf_path: Optional[str] = None,
        pdf_dpi: Optional[int] = None,
        pdf_quality: Optional[int] = None,
        target_max_mb: Optional[float] = None,
    ) -> Tuple[List[str], Optional[str], Dict[str, Any]]:
        os.makedirs(out_dir, exist_ok=True)
        blocks = parse_markdown_blocks(md_text)
        self._new_page()

        for block in blocks:
            if block.kind == "pagebreak":
                self._new_page()
            elif block.kind == "heading":
                self._render_heading(block)
            elif block.kind == "para":
                self._render_para(block)
            elif block.kind == "list_item":
                self._render_list_item(block)
            elif block.kind == "equation":
                self._render_equation(block)
            elif block.kind == "table":
                self._render_table(block)
            elif block.kind == "diagram":
                self._render_diagram(block)
            elif block.kind == "vcenter":
                self._render_vcenter(block)
            elif block.kind == "box":
                self._render_box(block)

        png_paths: List[str] = []
        final_pages: List[Tuple[PageBuffer, np.ndarray]] = []
        sheet_usage: List[str] = []

        for p in self.pages:
            final_bgr = p.composite_and_scan_filter(self.rng)
            out_png = os.path.join(out_dir, f"{prefix}{p.page_num:02d}.png")
            cv2.imwrite(out_png, final_bgr)
            png_paths.append(out_png)
            final_pages.append((p, final_bgr))
            sheet_usage.append(f"p{p.page_num}={p.sheet_key}")

        pdf_cfg = self.cfg["pdf"]
        eff_dpi = int(pdf_dpi if pdf_dpi is not None else pdf_cfg.get("dpi", 200))
        eff_qual = int(pdf_quality if pdf_quality is not None else pdf_cfg.get("jpeg_quality", 84))
        eff_max_mb = float(target_max_mb if target_max_mb is not None else pdf_cfg.get("target_max_mb", 0.0))

        pdf_bytes_len = 0
        if pdf_path and final_pages:
            pdf_bytes = self._encode_pdf_bytes(final_pages, eff_dpi, eff_qual)
            if eff_max_mb > 0.0:
                limit_bytes = int(eff_max_mb * 1024 * 1024)
                # Step down quality first, then DPI if needed, to stay under target_max_mb
                attempts = [
                    (eff_dpi, q) for q in range(eff_qual - 6, 49, -6)
                ] + [
                    (d, q) for d in (175, 150, 130) if d < eff_dpi for q in (76, 66, 56)
                ]
                for d_try, q_try in attempts:
                    if len(pdf_bytes) <= limit_bytes:
                        break
                    eff_dpi, eff_qual = d_try, q_try
                    pdf_bytes = self._encode_pdf_bytes(final_pages, eff_dpi, eff_qual)

            os.makedirs(os.path.dirname(pdf_path) or ".", exist_ok=True)
            with open(pdf_path, "wb") as f:
                f.write(pdf_bytes)
            pdf_bytes_len = len(pdf_bytes)

        meta = {
            "pages": len(png_paths),
            "sheets": sheet_usage,
            "pdf_dpi": eff_dpi,
            "pdf_quality": eff_qual,
            "pdf_mb": round(pdf_bytes_len / (1024.0 * 1024.0), 3) if pdf_bytes_len else 0.0,
        }
        return png_paths, pdf_path, meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Markdown to calibrated handwritten scanned PDF.")
    parser.add_argument("input_md", help="Path to Markdown input file.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml.")
    parser.add_argument("--out-dir", default=None, help="Directory for output PNGs.")
    parser.add_argument("--prefix", default="page_", help="Filename prefix for PNG pages.")
    parser.add_argument("--pdf", default="output/document.pdf", help="Output PDF path.")
    parser.add_argument("--diagrams-dir", default=None, help="Directory containing diagram specs/PNGs.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic physics.")
    parser.add_argument("--pdf-dpi", type=int, default=None, help="Override PDF DPI.")
    parser.add_argument("--pdf-quality", type=int, default=None, help="Override PDF JPEG quality (1-95).")
    parser.add_argument("--max-mb", type=float, default=None, help="Optional max PDF size target in MB.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.diagrams_dir:
        cfg["paths"]["diagrams_dir"] = args.diagrams_dir
    out_dir = args.out_dir or cfg["paths"].get("output_dir", "output")

    with open(args.input_md, "r", encoding="utf-8") as f:
        md_text = f.read()

    renderer = DocumentRenderer(cfg=cfg, seed=args.seed)
    pngs, pdf, meta = renderer.render_markdown(
        md_text,
        out_dir=out_dir,
        prefix=args.prefix,
        pdf_path=args.pdf,
        pdf_dpi=args.pdf_dpi,
        pdf_quality=args.pdf_quality,
        target_max_mb=args.max_mb,
    )
    print(f"Rendered {meta['pages']} page(s) ({', '.join(meta['sheets'])}):")
    for p in pngs:
        print(f"  PNG: {p}")
    if pdf:
        print(f"  PDF: {pdf} ({meta['pdf_mb']:.2f} MB @ {meta['pdf_dpi']} DPI, q={meta['pdf_quality']})")


if __name__ == "__main__":
    main()
