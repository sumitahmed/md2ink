"""Preflight CLI guardrail for the handwriting-to-scanned-PDF pipeline.

Validates Python dependencies and ensures the user has placed their own:
  1. Font file(s) (.ttf / .otf) in fonts/
  2. Blank paper sheet(s) (.pdf / image) in paper/
  3. Real handwriting scan(s) (.pdf / image) in references/
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import Dict, List, Tuple

REQUIRED_PACKAGES: List[Tuple[str, str]] = [
    ("PIL", "pillow"),
    ("cv2", "opencv-python"),
    ("numpy", "numpy"),
    ("fontTools", "fonttools"),
    ("pymupdf", "pymupdf"),
    ("img2pdf", "img2pdf"),
    ("yaml", "PyYAML"),
]

GENERATED_FONT_SUFFIXES = ("_v1", "_v2", "_v3", "_v4", "_v5", "_ligas", "_alt", "_raw")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp")
DOC_EXTS = (".pdf",) + IMAGE_EXTS


def load_paths_from_config(config_path: str) -> Dict[str, str]:
    defaults = {
        "fonts_dir": "fonts",
        "paper_dir": "paper",
        "references_dir": "references",
        "output_dir": "output",
        "config_path": config_path,
        "paper_calibration": "paper_calibration.json",
        "font_overrides": "font_overrides.json",
        "ligatures_json": "ligatures.json",
        "raw_font": "",
    }
    if not os.path.isfile(config_path):
        return defaults
    try:
        import yaml  # type: ignore

        with open(config_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        paths = cfg.get("paths", {}) or {}
        for k in ("fonts_dir", "paper_dir", "references_dir", "output_dir", "paper_calibration", "font_overrides", "ligatures_json", "raw_font"):
            if paths.get(k):
                defaults[k] = str(paths[k])
    except Exception:
        pass
    return defaults


def _is_generated_font(path: str) -> bool:
    stem = os.path.splitext(os.path.basename(path))[0]
    return any(stem.endswith(sfx) for sfx in GENERATED_FONT_SUFFIXES)


def find_raw_fonts(fonts_dir: str, configured_raw: str = "") -> List[str]:
    if configured_raw and os.path.isfile(configured_raw):
        return [configured_raw]
    if not os.path.isdir(fonts_dir):
        return []
    candidates = []
    for ext in ("*.ttf", "*.otf"):
        for p in sorted(glob.glob(os.path.join(fonts_dir, ext))):
            if not _is_generated_font(p):
                candidates.append(p)
    return candidates


def find_files(directory: str, exts: Tuple[str, ...], ignore_prefixes: Tuple[str, ...] = ("_raw",)) -> List[str]:
    if not os.path.isdir(directory):
        return []
    out: List[str] = []
    for name in sorted(os.listdir(directory)):
        if name.startswith(".") or name.startswith(ignore_prefixes):
            continue
        full = os.path.join(directory, name)
        if os.path.isfile(full) and name.lower().endswith(exts):
            out.append(full)
    return out


def check_packages() -> List[str]:
    missing = []
    for mod_name, pkg_name in REQUIRED_PACKAGES:
        try:
            __import__(mod_name)
        except ImportError:
            missing.append(pkg_name)
    return missing


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate environment and required user assets before running pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml (optional during initial check).")
    parser.add_argument(
        "--require-calibrated",
        action="store_true",
        help="Also verify config.yaml, paper_calibration.json, normalized fonts, and STYLE_SPEC.md exist.",
    )
    args = parser.parse_args()

    print("=== Handwriting Pipeline Preflight Check ===")
    errors: List[str] = []

    if sys.version_info < (3, 10):
        errors.append(f"Python 3.10+ required (found {sys.version.split()[0]}).")

    missing_pkgs = check_packages()
    if missing_pkgs:
        errors.append(
            "Missing Python packages: "
            + ", ".join(missing_pkgs)
            + "\n    Fix: pip install -r requirements.txt"
        )
    else:
        print("[OK] All required Python packages are installed.")

    paths = load_paths_from_config(args.config)
    fonts_dir = paths["fonts_dir"]
    paper_dir = paths["paper_dir"]
    refs_dir = paths["references_dir"]

    raw_fonts = find_raw_fonts(fonts_dir, paths.get("raw_font", ""))
    if not raw_fonts:
        errors.append(
            f"No source font (.ttf/.otf) found in '{fonts_dir}/'.\n"
            "    Fix: Create your handwriting font (e.g. via inktype.cc) and drop the .ttf file into fonts/."
        )
    else:
        print(f"[OK] Source font(s) in {fonts_dir}/: {', '.join(os.path.basename(p) for p in raw_fonts)}")

    paper_files = find_files(paper_dir, DOC_EXTS)
    if not paper_files:
        errors.append(
            f"No blank paper sheet(s) found in '{paper_dir}/'.\n"
            "    Fix: Scan or photograph 1-3 blank sheets of your paper (PDF or PNG/JPG) into paper/."
        )
    else:
        print(f"[OK] Blank paper asset(s) in {paper_dir}/: {', '.join(os.path.basename(p) for p in paper_files)}")

    ref_files = find_files(refs_dir, DOC_EXTS)
    if not ref_files:
        errors.append(
            f"No real handwriting reference scan(s) found in '{refs_dir}/'.\n"
            "    Fix: Place 1+ scanned PDFs or images of your real handwritten notes in references/."
        )
    else:
        print(f"[OK] Reference scan(s) in {refs_dir}/: {', '.join(os.path.basename(p) for p in ref_files)}")

    if args.require_calibrated:
        if not os.path.isfile(args.config):
            errors.append(f"Missing '{args.config}'. Copy config.example.yaml to config.yaml and calibrate it.")
        if not os.path.isfile(paths["paper_calibration"]):
            errors.append(f"Missing '{paths['paper_calibration']}'. Run: python scripts/calibrate_paper.py")
        v1_exists = any(
            os.path.basename(p).endswith("_v1.ttf")
            for p in glob.glob(os.path.join(fonts_dir, "*.ttf"))
        )
        if not v1_exists:
            errors.append("Missing normalized variant fonts (*_v1.ttf). Run: python scripts/normalize_fonts.py")
        if not os.path.isfile("STYLE_SPEC.md"):
            errors.append("Missing 'STYLE_SPEC.md'. Complete onboarding calibration from templates/STYLE_SPEC.template.md.")

    if errors:
        print("\n[FAILED] Preflight check did not pass:")
        for idx, err in enumerate(errors, 1):
            print(f"  {idx}. {err}")
        print("\nPipeline halted. Supply the missing items above and re-run scripts/check_setup.py.")
        return 1

    print("\n[READY] Preflight check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
