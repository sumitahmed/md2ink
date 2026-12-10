# md2ink Permanent Pipeline Rules (`RULES.md`)

Strict operational rules for calibrating and running `md2ink` (<https://github.com/sumitahmed/md2ink>).

---

## 1. Zero AI Text Slop & Mandatory Content-Accuracy Gate
- **Natural human prose:** Write clear, concise, domain-accurate study notes or technical prose. **NEVER** include robotic filler phrases (*"in today's rapidly evolving landscape"*, *"delve into"*, *"tapestry"*, *"testament"*, *"paramount"*, etc.) or em-dash spam.
- **Zero staged typos:** **NEVER** inject intentional spelling mistakes, planted typos, or crossed-out strike-through words. Every word must be spelled accurately.
- **Pre-render proofread:** Before rendering any Markdown document:
  1. Verify stated counts (e.g., *"three factors"*) match the actual bullet/list items.
  2. Verify 100% accurate equations, limits, units, and definitions.
  3. Verify zero unexplained symbols or off-topic filler.

## 2. 100% Deterministic Python Text & Zero System-Font Fallbacks
- **ALL text**—headings, questions (`Q1.`/`Q2.`), body paragraphs, bullet lists, page numbers (`P-N`), equations, stacked `Σ` limits/fractions, tables, captions (`Fig: ...`), and diagram labels—**MUST be rendered deterministically in Python** via `scripts/render_document.py` using the user's normalized font pool (`fonts/*_v1..v5.ttf` + `fonts/*_ligas.ttf`).
- **NEVER** use image generation models to render text, headings, equations, or full pages.
- **ZERO system-font fallbacks:** **NEVER** call `ImageFont.load_default()` or load OS/system fonts anywhere in the pipeline. Any symbol absent from the user's `.ttf` (such as `∞`, `|`, `•`, `◦`, `≤`, `≥`, `≠`, `≈`, `√`, `←`, `↔`, `∝`, `≡`, `✓`) MUST be rendered procedurally as an organic hand-drawn pen stroke matching the active ink weight.

## 3. User-Specific Overrides Live Outside Scripts
- **NEVER** hardcode personal glyph exclusions, variant locks, or sheet hacks inside `scripts/*.py`.
- All font exclusions, defective glyph repairs, and ligature exclusions discovered during contact-sheet inspection MUST be stored in `font_overrides.json` and re-applied cleanly via `scripts/normalize_fonts.py`.
- All paper mode (`bordered_plain` | `ruled` | `blank`), pen mode (`two_pen` | `single_pen`), ink colors, typography sizes, drift physics, and scan-filter settings MUST live in `config.yaml` and be documented in `STYLE_SPEC.md`.

## 4. Hand-Drawn Diagrams, Tables & Ink Consistency
- **Mode A — Block Diagrams, Flowcharts, Cycles & Tables (Programmatic Hand-Drawn):** Render with subdivided wobbly pen strokes, subtle endpoint skew, uneven corners, `1–3 px` overshoots, and open-V arrowheads. Never draw ruler-straight digital rectangles or snap table cells to a rigid grid.
- **Mode B — Complex Sketches (Optional):** Only use external sketch generation for intricate non-box illustrations (circuits, anatomy, mechanical parts) on a plain white/transparent background with zero text; extract only ink strokes, recolor to the active drawing pen, Multiply-composite onto the sheet, and add all labels/captions via Python `.ttf` rendering.
- **Pen discipline:** Enforce `inks.mode` from `config.yaml`:
  - `two_pen`: Headings, questions, bold lead-in terms, underlines, table borders, and diagram lines/boxes/arrows use `heading_pen` (typically black); body text, math, diagram labels, `Fig:` captions, and `P-N` tags use `primary_pen` (typically dark navy ballpoint blue).
  - `single_pen`: All strokes and text use `primary_pen`.

## 5. Mandatory Visual QA Gate
Before delivering any calibrated test page or production PDF, **visually inspect EVERY generated `output/*.png` page side-by-side against `references/`**:
1. Confirm ink color, contrast, stroke thickness, and paper luminance (`~222–232`, never bleached white) match `references/`.
2. Confirm all borders/ruled lines remain crisp and zero text, URLs, tables, or diagrams overflow outside `safe_writing_box`.
3. Confirm zero `.notdef` boxes, zero collapsed ligatures, clean parentheses spacing, stacked `Σ` limits, and natural baseline drift.
4. If `--max-mb` / `pdf.target_max_mb` is set, verify the final compiled PDF size is strictly under the target.
