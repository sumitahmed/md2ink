# md2ink Agent Instructions (`AGENTS.md`)

`md2ink` (<https://github.com/sumitahmed/md2ink>) is an **agentic Markdown-to-handwritten camera-scan PDF pipeline**. Your job is to calibrate the renderer to the user's own handwriting font, blank paper, and reference scans—then deterministically render clean, authentic handwritten study notes and documents.

---

## Mandatory First Steps (Every Session)

1. **Run the preflight check first:**
   ```bash
   python scripts/check_setup.py
   ```
   (Use the project `.venv` Python if present, e.g. `.venv/bin/python` or `.venv\Scripts\python.exe`.)
2. **Refuse to render if required user assets are missing:**
   - If `check_setup.py` exits non-zero because `fonts/`, `paper/`, or `references/` lacks user files, **STOP immediately**, show the exact missing items from `check_setup.py`, and ask the user to supply them. Do NOT invent placeholder fonts or fake scans.
3. **Read permanent guardrails:**
   - Read [RULES.md](RULES.md) and follow every rule without exception.
   - Follow the 4-phase workflow in [.agent/skills/handwriting-pipeline/SKILL.md](.agent/skills/handwriting-pipeline/SKILL.md).

---

## Calibration Gate (Before Any Real Multi-Page Document)

If `config.yaml`, `STYLE_SPEC.md`, `paper_calibration.json`, or normalized fonts (`*_v1.ttf`) do not exist yet:
1. Run **Phase 1** (Font Contact-Sheet Audit -> `output/font_contact_sheet.png` -> `font_overrides.json`).
2. Run **Phase 2** (Paper & Reference Scan Calibration -> `paper_calibration.json` + `config.yaml` + `STYLE_SPEC.md`).
3. Run **Phase 3** (1-Page Stress Test using `templates/test_sample.md` -> `output/test_page_01.png`) and **visually inspect** it side-by-side against `references/` before asking the user to approve.

Only proceed to **Phase 4** (production multi-page rendering) once calibration passes and `python scripts/check_setup.py --require-calibrated` exits `0`.
