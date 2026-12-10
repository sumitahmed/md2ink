---
name: handwriting-pipeline
description: End-to-end 4-phase workflow to calibrate a user's handwriting font, blank paper, and reference scans, stress-test layout/math/diagrams on 1 page, and render multi-page scanned handwritten PDFs.
---

# md2ink Handwriting-to-Scanned-PDF Pipeline Skill

Workflow for `md2ink` (<https://github.com/sumitahmed/md2ink>). Follow these four phases in order. Never skip Phase 1–3 when onboarding a new font or paper set.

---

## Phase 1: Preflight & Font Contact-Sheet Audit

1. **Run preflight check:**
   ```bash
   python scripts/check_setup.py
   ```
   If it exits non-zero, stop and ask the user to add the missing files (`fonts/*.ttf`, `paper/*`, `references/*`).
2. **Initialize configuration:**
   - Copy `config.example.yaml` to `config.yaml` if `config.yaml` does not exist yet.
3. **Normalize raw font & generate contact sheet:**
   ```bash
   python scripts/normalize_fonts.py --config config.yaml
   ```
   This backs up the raw font to `fonts/raw/`, normalizes `v1..v5` variants and PUA ligatures into `fonts/` + `ligatures.json`, creates `font_overrides.json` (if missing), and renders **`output/font_contact_sheet.png`**.
4. **Visually inspect `output/font_contact_sheet.png`:**
   - Check Section 1 (`v1..v5` across `A-Z`, `a-z`, `0-9`, punctuation, math symbols):
     - Spot any malformed or ambiguous variant (e.g., an `'e'` that looks like `'c'`, a `'2'` that looks like `'L'`, a `'7'` that looks like `'F'`, a missing dot on `'?'` or `':'`).
     - Add bad variants to `font_overrides.json` under `variant_exclusions` (e.g., `{"7": ["v1", "v2"]}`), or repair a defective glyph from a clean variant via `copy_glyphs` / `replace_from_clean`, or nudge vertical alignment via `y_offsets`.
   - Check Section 2 (Active Ligatures inline inside sample words):
     - Spot any ligature that is cramped, missing an `i`-dot, or misread as another word.
     - Add those sequences to `excluded_ligatures` in `font_overrides.json` so they fall back to individual rotating letter variants.
5. **Re-run & verify:**
   - Re-run `python scripts/normalize_fonts.py --config config.yaml` and re-open `output/font_contact_sheet.png` until every active variant and ligature reads cleanly.

---

## Phase 2: Reference Scan & Paper Calibration

1. **Run paper calibration & reference extraction:**
   ```bash
   python scripts/calibrate_paper.py --config config.yaml
   ```
   This extracts any PDFs in `paper/` and `references/` into PNGs, cleans dust, detects borders/ruled lines according to `paper.mode` (`bordered_plain` | `ruled` | `blank`), builds the `0°`/`180°` sheet pool in `paper_calibration.json`, and saves `output/paper_calib_*.png`.
2. **Inspect `references/` and `output/paper_calib_*.png`:**
   - Inspect at least 2–3 pages in `references/` to measure the user's real habits:
     - **Pen mode:** Does the user write with 1 pen (`single_pen`) or 2 pens (`two_pen`, e.g., black headings/diagrams + blue body)?
     - **Ink RGB & darkness:** Tune `inks.*` in `config.yaml` to match the real scan ink tone.
     - **Writing size & density:** Tune `typography.body_size`, `line_pitch`, and `human_physics.*` in `config.yaml` so line count per page and slant/wave match `references/`.
     - **Paper luminance & contrast:** Tune `scan_filter.*` so rendered paper luminance matches `references/` (`~222–232` off-white, borders/lines clearly visible).
   - Inspect `output/paper_calib_*.png` to verify the green `safe_writing_box`, red detected borders (or orange ruled lines), and blue `P-N` anchor sit cleanly inside the sheet.
3. **Write `STYLE_SPEC.md`:**
   - Copy `templates/STYLE_SPEC.template.md` to `STYLE_SPEC.md` and fill in every calibrated measurement, active font/ligature summary, excluded overrides, and observed reference habits.

---

## Phase 3: 1-Page Math + Diagram Stress Test

1. **Render the 1-page calibration sample:**
   ```bash
   python scripts/render_document.py templates/test_sample.md --config config.yaml --prefix test_page_ --pdf output/test_page_01.pdf
   ```
2. **Side-by-side visual inspection:**
   - View `output/test_page_01.png` alongside a real scan from `references/`.
   - Check:
     - Ink colors match `config.yaml` (`two_pen` separation or `single_pen` consistency).
     - All 4 borders / ruled lines are preserved and zero text overflows `safe_writing_box`.
     - Inline math, fractions, stacked `Σ` limits, subscripts/superscripts, table borders, and the 3-block diagram look genuinely hand-drawn.
     - Zero missing-glyph boxes, zero overlapping characters, natural word spacing and baseline drift.
3. **Iterate & get approval:**
   - Adjust `config.yaml` or `font_overrides.json` (re-running `normalize_fonts.py` if overrides changed) and re-render until `output/test_page_01.png` passes cleanly.
   - Present `output/test_page_01.png` and `output/test_page_01.pdf` to the user and wait for approval before Phase 4.

---

## Phase 4: Production Multi-Page Rendering + QA

1. **Verify readiness:**
   ```bash
   python scripts/check_setup.py --require-calibrated
   ```
2. **Author clean Markdown from `notes/` (or user prompt):**
   - Follow [RULES.md](../../../RULES.md): natural prose, zero AI slop, zero staged typos.
   - Run the **Content-Accuracy Gate** (verify bullet counts, formulas, definitions, and page budget).
   - Use `[BOX] ... [/BOX]` for optional page-1 header metadata, `BLOCKS:` / `FLOW:` / `CYCLE:` for Mode A diagrams, and `[VCENTER] ... [/VCENTER]` for optional closing pages.
3. **Render final document:**
   ```bash
   python scripts/render_document.py path/to/document.md --config config.yaml --pdf output/final_document.pdf
   ```
   (Pass `--max-mb <limit>` if the user specifies a PDF file-size cap.)
4. **Inspect EVERY page PNG:**
   - Open every `output/page_XX.png` in sequence.
   - Verify no overflow past borders/margins, no awkward page splits, zero missing glyphs, and consistent Adobe Scan tone across all sheets in the rotation pool.
   - Re-render and re-check if any fix is needed, then report page count, sheet rotation used, and final PDF size in MB.
