# md2ink

Agentic Markdown-to-handwritten camera-scan PDF engine.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Works with Coding Agents](https://img.shields.io/badge/Agents-Antigravity%20%7C%20Cursor%20%7C%20Claude%20Code%20%7C%20Codex-1f2937.svg)](AGENTS.md)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demo_math_diagram.png" alt="Rendered DSP equations, stacked Sigma limits, and block diagram" width="100%" />
      <br />
      <sub><b>Math &amp; Diagrams:</b> 2-pen ink, stacked <code>Σ</code> limits, subscripts, and hand-drawn block diagram</sub>
    </td>
    <td align="center" width="50%">
      <img src="assets/demo_cycle_table.png" alt="Rendered cycle diagram and hand-drawn table on scanned A4 paper" width="100%" />
      <br />
      <sub><b>Cycles &amp; Tables:</b> 4-node cycle, hand-ruled table borders, and varied glyph variants</sub>
    </td>
  </tr>
</table>

<p align="center">
  <img src="assets/demo_closeup.png" alt="Zoomed closeup of two-pen ballpoint ink, paper grain, and rough table lines" width="92%" />
  <br />
  <sub><b>Closeup:</b> Dark navy ballpoint body text, black pen headings/rules, per-stroke pressure variation, and unified scan post-processing on real paper grain.</sub>
</p>

---

## Why This Exists

- **100% deterministic Python text:** Every character, equation, table cell, and diagram label is placed deterministically from your own `.ttf` glyphs via `Pillow`, `OpenCV`, and `fontTools`. No image generation models hallucinating garbled text.
- **Multi-variant `calt`/`liga` unpacking + outline synthesis:** Extracts alternate glyph shapes and ligatures from your font, normalizes x-height/cap-height/ascenders, generates extra outline perturbations for repeated letters and punctuation (`&`, `/`, `:`, `.`, `,`, `-`, `(`, `)`), and exposes everything on a contact sheet for auditing.
- **Rough hand-drawn tables & diagrams:** Draws boxes, arrows, underlines, and table gridlines as subdivided, slightly bowed pen strokes with uneven corners, small overshoots, and dry-ink breaks rather than digital vectors.
- **Unified scan filter after compositing:** Multiply-composites ink onto real scanned paper sheets so strokes follow underlying creases and paper fiber, then runs a single illumination-leveling, luminance-preserving tone curve, optical blur, and sensor-grain pass across the full page.

---

## Quickstart

### 1. Clone and install dependencies

```bash
git clone https://github.com/sumitahmed/md2ink.git
cd md2ink

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Create your handwriting font (`fonts/`)

Use [inktype.cc](https://inktype.cc/) (or any TrueType font builder that exports `.ttf` with OpenType `calt`/`liga` tables):

1. Fill **2 to 3 English (`EN`) character sheets** so `GSUB` `calt` captures 2–3 natural variants per letter and digit.
2. Fill the **Ligatures** sheet for common pairs and triples (`the`, `th`, `ing`, `er`, `an`, etc.).
3. *(Optional)* Fill the **Math & Greek Symbols** sheet (`Δ`, `Ω`, `θ`, `λ`, `π`, `∑`, `∫`, `→`, `×`, `÷`, `±`) if you render STEM notes.
4. Export as `.ttf` and drop the file into `fonts/`.

### 3. Add blank paper (`paper/`) and real reference scans (`references/`)

- **`paper/`:** Scan or photograph **2–4 blank sheets** of the paper you actually write on (PDF or PNG/JPG). Supports `bordered_plain` (hand-drawn or printed 4-sided borders), `ruled` (horizontal lines auto-detected), or `blank`.
- **`references/`:** Drop **2–5 pages of real scanned handwritten notes** (PDF or images). Your agent uses these side-by-side to match ink RGB, font scale, line density, margins, and scan contrast.

Verify setup before running calibration:

```bash
python scripts/check_setup.py
```

### 4. Onboard with your AI coding agent

Open the repo in **Antigravity, Cursor, Claude Code, or Codex** and paste the **Setup / Calibration Prompt** below. It enforces `check_setup.py` -> font contact-sheet audit -> paper calibration -> a 1-page visual stress test before rendering full documents.

---

## Tricks & Workflows So Your Agent Doesn't Mess Up

- **Font capture trick:** Fill `inktype.cc` sheets using a **dark black fine-tip gel pen** even if you want blue ballpoint output. Dark ink vectorizes much cleaner, and `render_document.py` recolours strokes to navy blue (`#0E225C`) or black (`#1B1E23`) later. Keep enclosed loops (`a`, `e`, `o`, `g`) clearly open, and transfer sheet photos over USB or Google Drive (never WhatsApp compression).
- **Contact-sheet audit:** Always have the agent inspect `output/font_contact_sheet.png` first and exclude any cramped ligature (e.g., `ea`, `ion`, `and`) or misshapen variant inside `font_overrides.json` before rendering full pages.
- **The 0°/180° 6-sheet trick:** Scanning 3 blank sheets produces 6 distinct page backgrounds automatically via 180° rotation and mirrored border calibration—never reuse the exact same background on consecutive pages.
- **Never skip the 1-page stress test:** Run `templates/test_sample.md` (math + subscripts + table + diagram) and zoom in on `&`, `/`, `r`, parentheses, and table corners before rendering a multi-page document.
- **Fresh chat for production runs:** Once calibration is saved to `STYLE_SPEC.md`, `config.yaml`, `font_overrides.json`, and `paper_calibration.json`, start a **new agent chat** for each real document so calibration chatter does not clutter context.
- **Avoid fake "imperfections":** Never ask the agent to plant fake crossed-out typos—staged mistakes look more artificial than clean writing. Realism comes from smooth baseline wave, gradual wrist slant, ink pressure variation, and rotating glyph shapes.
- **Optional second-model QA:** Upload 2 rendered pages to a different vision model and ask *"what still looks rendered?"* to catch subtle visual tells quickly.

---

## Copy-Paste Prompts

### Setup / Calibration Prompt (Run Once)

```text
Read AGENTS.md, RULES.md, and .agent/skills/handwriting-pipeline/SKILL.md.

Run `python scripts/check_setup.py` first. If all assets in `fonts/`, `paper/`, and `references/` are present, run Phases 1-3:
1. Copy `config.example.yaml` to `config.yaml` and set `paper.mode` (`bordered_plain` | `ruled` | `blank`) and `inks.mode` (`two_pen` | `single_pen`) to match my `paper/` and `references/`.
2. Run `python scripts/normalize_fonts.py`, inspect `output/font_contact_sheet.png`, add any malformed variants or cramped ligatures to `font_overrides.json`, and re-run `normalize_fonts.py` until clean.
3. Run `python scripts/calibrate_paper.py`, inspect `output/paper_calib_*.png` and `references/`, tune `config.yaml`, and write `STYLE_SPEC.md` from `templates/STYLE_SPEC.template.md`.
4. Render `templates/test_sample.md` with `scripts/render_document.py`, compare `output/test_page_01.png` side-by-side against `references/`, iterate until clean, and stop to show me `output/test_page_01.png` for approval.
```

### Production Render Prompt (Reuse in a Fresh Chat)

```text
Read AGENTS.md, RULES.md, STYLE_SPEC.md, and config.yaml.
Run `python scripts/check_setup.py --require-calibrated` first.

Convert `notes/<input_file>` into clean, accurate Markdown (no AI filler, verified counts and formulas, Mode A hand-drawn diagrams where useful), targeting <N> pages max and under <M> MB PDF size.

Render via `python scripts/render_document.py`, visually inspect every generated `output/page_*.png` against `references/`, fix any border overflow or layout issue, and write the final PDF to `output/`.
```

---

## Project Layout & Config Overview

```text
md2ink/
├── AGENTS.md                        # Agent entrypoint (Antigravity, Cursor, Claude Code, Codex)
├── RULES.md                         # Permanent text, ink, diagram, and visual QA rules
├── .agent/skills/handwriting-pipeline/SKILL.md
├── config.example.yaml              # Template for local gitignored config.yaml
├── requirements.txt
├── assets/                          # Public README demo images
├── scripts/
│   ├── check_setup.py               # Preflight asset & dependency guardrail
│   ├── normalize_fonts.py           # Font normalizer + contact sheet generator
│   ├── calibrate_paper.py           # Border / ruled-line detector + 0°/180° pool builder
│   └── render_document.py           # Deterministic Markdown -> scanned PDF renderer
├── templates/
│   ├── STYLE_SPEC.template.md       # Template for local STYLE_SPEC.md
│   └── test_sample.md               # 1-page math, table, and diagram stress test
├── fonts/                           # Your raw & normalized .ttf files (gitignored)
├── paper/                           # Your blank sheet scans (gitignored)
├── references/                      # Your real handwritten scans (gitignored)
├── notes/                           # Source study notes (gitignored)
├── diagrams/                        # Optional Mode B sketches / JSON specs (gitignored)
└── output/                          # Contact sheets, rendered PNGs, and PDFs (gitignored)
```

Key `config.yaml` options:
- **`inks.mode`:** `two_pen` (dark navy ballpoint body/math/labels + black pen headings/rules/diagrams) or `single_pen` (uniform pen color across everything).
- **`paper.mode`:** `bordered_plain` (detects 4-sided borders), `ruled` (detects horizontal lines and snaps baselines via `ruled_line_snap`), or `blank` (uses `blank_margins_px`).
- **`pdf.target_max_mb` (or `--max-mb`):** Automatically steps down JPEG quality and DPI until the compiled PDF fits under your target MB limit.

---

## Responsible Use

`md2ink` is intended for personal study notes, lecture/lab digitization, accessibility workflows, and typography/scan synthesis research. Users are responsible for complying with their institution's academic integrity policies.

---

## Support

If `md2ink` saved you hours of work, you can support the project here:

[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-FFDD00?style=for-the-badge&logo=buy-me-a-coffee&logoColor=black)](https://buymeacoffee.com/sumitahmed)

[Buy Me a Coffee](https://buymeacoffee.com/sumitahmed)
