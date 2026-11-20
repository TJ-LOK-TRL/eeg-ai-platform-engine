# src/benchmark/report_generator.py
r"""
BenchmarkReportGenerator - generates formatted reports from benchmark results.

Reads predictions from the result cache (to compute any metric on demand)
or falls back to a summary CSV when cache is unavailable.

For the underlying data (no HTML/DOCX), use src.benchmark.results_analysis
directly - this module only adds the rendering layer on top of it.

Usage:
    # DOCX from cache directory (full metrics)
    python -m src.benchmark.report_generator \
        --type docx \
        --cache reports/benchmark/mi/.cache \
        --metric accuracy balanced_accuracy f1_macro kappa \
        --output reports/html/benchmark/mi_report.docx

    # HTML report
    python -m src.benchmark.report_generator \
        --type html \
        --cache reports/benchmark/mi/.cache \
        --metric accuracy f1_macro \
        --output reports/html/benchmark/mi_report.html

    # list available metrics
    python -m src.benchmark.report_generator --list-metrics

Supported metrics (require predictions in cache):
    accuracy           - standard accuracy
    balanced_accuracy  - balanced accuracy (accounts for class imbalance)
    f1_macro           - macro-averaged F1
    f1_weighted        - weighted F1
    kappa               - Cohen's kappa
    mcc                 - Matthews correlation coefficient

Chance level is computed automatically from n_classes in the cache predictions
and shown in each per-dataset table for context.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Dict, List

from src.benchmark.results_analysis import (
    METRIC_NAMES,
    DEFAULT_METRICS,
    CombinationMetrics,
    ReportData,
    chance_value as _chance_value,
    compute_subject_consistency as _compute_subject_consistency,
    load_from_cache,
    load_from_csv,
)


def _subject_consistency_html(data: ReportData) -> str:
    results = _compute_subject_consistency(data)
    if not results:
        return ''

    summary_rows = ''
    for r in results:
        spearman = r['mean_spearman']
        if spearman is not None:
            corr_str   = f'{spearman:.3f}'
            corr_color = '#1a7a1a' if spearman > 0.6 else ('#c55a11' if spearman > 0.3 else '#AA0000')
        else:
            corr_str, corr_color = 'N/A', '#888'
        bad_str = ', '.join(str(s) for s in r['consistently_bad']) or 'none'
        summary_rows += (
            f'<tr>'
            f'<td style="padding:5px 10px">{r["dataset"]}</td>'
            f'<td style="text-align:center;padding:5px 8px">{r["n_subjects"]}</td>'
            f'<td style="text-align:center;padding:5px 8px">{r["n_models"]}</td>'
            f'<td style="text-align:center;color:{corr_color};font-weight:600;padding:5px 8px">{corr_str}</td>'
            f'<td style="padding:5px 8px;color:#AA0000;font-size:.85em">{bad_str}</td>'
            f'</tr>\n'
        )

    detail_sections = ''
    for r in results:
        models = r['models']
        mat    = r['matrix']
        bad_set = set(r['consistently_bad'])

        hdr = '<th style="background:#2E75B6;color:#fff;padding:4px 8px">Subject</th>'
        hdr += ''.join(
            f'<th style="background:#2E75B6;color:#fff;padding:4px 8px">{m}</th>'
            for m in models
        )
        hdr += '<th style="background:#1F3864;color:#fff;padding:4px 8px">Mean</th>'

        rows = ''
        for sid in r['subjects']:
            is_bad = sid in bad_set
            row_bg = '#fff0f0' if is_bad else ''
            cells  = (f'<td style="background:{row_bg};font-weight:600;padding:4px 8px">'
                      f'{sid}{"*" if is_bad else ""}</td>')
            for m in models:
                v = mat[sid].get(m)
                if v is None:
                    cells += (f'<td style="background:{row_bg};text-align:center;'
                              f'color:#aaa;padding:4px 8px">-</td>')
                else:
                    red = max(0, min(220, int(220 * (1.0 - v))))
                    grn = max(0, min(160, int(160 * v)))
                    bg  = f'rgba({red},{grn},40,0.3)'
                    cells += (f'<td style="background:{bg};text-align:center;'
                              f'padding:4px 8px">{v*100:.0f}%</td>')
            mean_v   = r['mean_per_subject'].get(sid)
            mean_str = f'{mean_v*100:.0f}%' if mean_v is not None else '-'
            cells += (f'<td style="background:{row_bg};text-align:center;'
                      f'font-weight:600;padding:4px 8px">{mean_str}</td>')
            rows += f'<tr>{cells}</tr>\n'

        spearman    = r['mean_spearman']
        corr_note   = f' | mean Spearman ρ = {spearman:.3f}' if spearman is not None else ''
        threshold_p = int(r['threshold'] * 100)
        detail_sections += f'''
        <details style="margin-bottom:1.5rem">
          <summary style="cursor:pointer;font-weight:600;color:#2E75B6;padding:.5rem 0">
            {r["dataset"]} - {r["n_subjects"]} subjects, {r["n_models"]} models{corr_note}
          </summary>
          <div style="overflow-x:auto;margin-top:.5rem">
          <table style="border-collapse:collapse;font-size:.8rem">
            <thead><tr>{hdr}</tr></thead>
            <tbody>{rows}</tbody>
          </table>
          <p style="font-size:.78rem;color:#666;margin:.4rem 0">
            * = mean accuracy &le; {threshold_p}% (bottom 25% across all models).
            Colors: green = high accuracy, red = low accuracy.
          </p>
          </div>
        </details>'''

    return f'''
<section style="border-top:2px solid #2E75B6;padding-top:1.5rem;margin-top:2rem">
  <h2>Subject Consistency Analysis</h2>
  <p style="font-size:.85rem;color:#555;max-width:800px">
    Cross-model Spearman rank correlation (ρ) of per-subject accuracy.
    High ρ (&gt;0.6) means the same subjects underperform regardless of model,
    suggesting subject-specific issues (data quality, low engagement, atypical neurophysiology)
    rather than model sensitivity. * marks subjects consistently in the bottom 25%.
  </p>
  <table style="width:auto;min-width:600px;margin-bottom:1.5rem">
    <thead><tr>
      <th style="background:#1F3864;color:#fff;padding:6px 10px;text-align:left">Dataset</th>
      <th style="background:#1F3864;color:#fff;padding:6px 10px">Subjects</th>
      <th style="background:#1F3864;color:#fff;padding:6px 10px">Models</th>
      <th style="background:#1F3864;color:#fff;padding:6px 10px">Mean Spearman ρ</th>
      <th style="background:#1F3864;color:#fff;padding:6px 10px;text-align:left">Consistently Bad Subjects</th>
    </tr></thead>
    <tbody>{summary_rows}</tbody>
  </table>
  {detail_sections}
</section>'''


# ── DOCX renderer ──────────────────────────────────────────────────────────────

def render_docx(data: ReportData, output_path: Path, orientation: str = 'landscape') -> None:
    """Generate a Word document from ReportData using python-docx."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt, RGBColor, Cm
    from docx.enum.table import WD_ALIGN_VERTICAL

    doc = Document()

    section = doc.sections[0]
    if orientation == 'landscape':
        section.page_width  = Cm(29.7)
        section.page_height = Cm(21.0)
    else:
        section.page_width  = Cm(21.0)
        section.page_height = Cm(29.7)
    margin = Cm(1.5)
    section.top_margin    = margin
    section.bottom_margin = margin
    section.left_margin   = margin
    section.right_margin  = margin

    BLUE_DARK = RGBColor(0x1F, 0x38, 0x64)
    BLUE_MID  = RGBColor(0x2E, 0x75, 0xB6)
    GREY_ALT  = RGBColor(0xF4, 0xF6, 0xF9)
    GREY_CH   = RGBColor(0xE8, 0xF0, 0xFE)   # light blue-grey for chance row
    WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
    RED       = RGBColor(0xAA, 0x00, 0x00)
    ORANGE    = RGBColor(0xC5, 0x5A, 0x11)   # chance level text colour

    def set_cell_bg(cell, rgb: RGBColor) -> None:
        tc   = cell._tc
        tcPr = tc.get_or_add_tcPr()
        shd  = OxmlElement('w:shd')
        hex_c = f'{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}'
        shd.set(qn('w:val'),   'clear')
        shd.set(qn('w:color'), 'auto')
        shd.set(qn('w:fill'),  hex_c)
        tcPr.append(shd)

    def set_cell_borders(cell) -> None:
        tc      = cell._tc
        tcPr    = tc.get_or_add_tcPr()
        tcBords = OxmlElement('w:tcBorders')
        for side in ('top', 'left', 'bottom', 'right'):
            b = OxmlElement(f'w:{side}')
            b.set(qn('w:val'),   'single')
            b.set(qn('w:sz'),    '4')
            b.set(qn('w:space'), '0')
            b.set(qn('w:color'), 'CCCCCC')
            tcBords.append(b)
        tcPr.append(tcBords)

    def cell_text(cell, text, bold=False, color=None,
                  size_pt=9.0, center=False, bg=None) -> None:
        set_cell_borders(cell)
        if bg is not None:
            set_cell_bg(cell, bg)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        para = cell.paragraphs[0]
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER if center else WD_ALIGN_PARAGRAPH.LEFT
        para.paragraph_format.space_before = Pt(1)
        para.paragraph_format.space_after  = Pt(1)
        run = para.add_run(text)
        run.font.size = Pt(size_pt)
        run.font.bold = bold
        run.font.name = 'Arial'
        if color:
            run.font.color.rgb = color

    def add_heading(text, level=1) -> None:
        p   = doc.add_heading(text, level=level)
        run = p.runs[0] if p.runs else p.add_run(text)
        run.font.name      = 'Arial'
        run.font.color.rgb = BLUE_DARK if level == 1 else BLUE_MID
        run.font.size      = Pt(16 if level == 1 else 13)

    def add_body(text) -> None:
        p   = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after  = Pt(2)
        run = p.add_run(text)
        run.font.name      = 'Arial'
        run.font.size      = Pt(9)
        run.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

    def fmt(v, metric) -> str:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return '-'
        if metric in ('accuracy', 'balanced_accuracy', 'f1_macro', 'f1_weighted'):
            return f'{v * 100:.1f}%'
        return f'{v:.3f}'

    def fmt_cell(c: CombinationMetrics, metric: str) -> str:
        v        = c.get(metric)
        seed_std = c.get_std(metric)
        subj_std = c.get_subj_std(metric)
        txt = fmt(v, metric)
        if seed_std is not None:
            if c.n_seeds > 1:
                txt += f'  ±{fmt(seed_std, metric)} ({c.n_seeds} seeds)'
            else:
                txt += f'  ±0.0%' if metric in ('accuracy', 'balanced_accuracy', 'f1_macro', 'f1_weighted') else '  ±0.000'
        if subj_std is not None:
            txt += f'  [subj: ±{fmt(subj_std, metric)}]'
        return txt

    # ── title ──────────────────────────────────────────────────────────────────
    add_heading(f'Benchmark Report: {data.benchmark_name}')
    ok  = [c for c in data.combinations if not c.failed]
    err = [c for c in data.combinations if c.failed]
    add_body(
        f'Datasets: {len(data.datasets())}  |  Models: {len(data.models())}  |  '
        f'Combinations: {len(data.combinations)}  |  OK: {len(ok)}  |  Errors: {len(err)}'
    )
    add_body(f'Metrics: {", ".join(METRIC_NAMES.get(m, m) for m in data.metrics)}')

    primary = data.metrics[0]
    if ok:
        best = max(ok, key=lambda c: c.get(primary) or 0.0)
        v    = best.get(primary)
        if v is not None:
            add_body(
                f'Best ({METRIC_NAMES.get(primary, primary)}): '
                f'{best.model_name} on {best.dataset_name} - {fmt(v, primary)}'
            )

    # ── overview NxM ───────────────────────────────────────────────────────────
    doc.add_paragraph()
    add_heading('Overview', level=2)
    add_body(
        f'Primary metric: {METRIC_NAMES.get(primary, primary)}. '
        f'Best per dataset in bold. Models numbered in legend below.'
    )

    datasets = data.datasets()
    models   = data.models()
    n_cols   = 1 + len(models)
    tbl      = doc.add_table(rows=1 + len(datasets), cols=n_cols)
    tbl.style = 'Table Grid'

    cell_text(tbl.rows[0].cells[0], 'Dataset',
              bold=True, center=True, bg=BLUE_MID, color=WHITE, size_pt=8.5)
    for j, m in enumerate(models):
        cell_text(tbl.rows[0].cells[j + 1], f'({j+1})',
                  bold=True, center=True, bg=BLUE_MID, color=WHITE, size_pt=8.5)

    for i, ds in enumerate(datasets):
        ds_ok  = [c for c in data.by_dataset(ds) if not c.failed]
        best_v = max((c.get(primary) or 0.0) for c in ds_ok) if ds_ok else None
        row_bg = WHITE if i % 2 == 0 else GREY_ALT

        cell_text(tbl.rows[i + 1].cells[0], ds, bold=True, bg=row_bg, size_pt=8.5)
        for j, m in enumerate(models):
            c       = data.get(ds, m)
            val     = fmt(c.get(primary), primary) if c and not c.failed else ('ERR' if c else '-')
            is_best = (
                c and not c.failed and c.get(primary) is not None
                and best_v is not None
                and abs((c.get(primary) or 0) - best_v) < 1e-9
            )
            cell_text(
                tbl.rows[i + 1].cells[j + 1], val,
                bold=is_best, center=True, bg=row_bg,
                color=BLUE_MID if is_best else (RED if (c and c.failed) else None),
                size_pt=8.5,
            )

    # ── legend ─────────────────────────────────────────────────────────────────
    doc.add_paragraph()
    add_heading('Model legend', level=2)
    leg = doc.add_table(rows=len(models), cols=2)
    leg.style = 'Table Grid'
    for i, m in enumerate(models):
        bg = WHITE if i % 2 == 0 else GREY_ALT
        cell_text(leg.rows[i].cells[0], str(i + 1), bold=True, center=True, bg=bg, size_pt=8.5)
        cell_text(leg.rows[i].cells[1], m, bg=bg, size_pt=8.5)

    # ── per-dataset sections ───────────────────────────────────────────────────
    n_metrics = len(data.metrics)

    for ds in datasets:
        doc.add_page_break()
        add_heading(ds, level=2)

        n_cls    = data.n_classes_for(ds)
        ds_ok    = sorted(
            [c for c in data.by_dataset(ds) if not c.failed],
            key=lambda c: c.get(primary) or 0.0, reverse=True,
        )
        ds_errs  = [c for c in data.by_dataset(ds) if c.failed]

        # subtitle with chance level
        chance_str = f'  |  Chance: {1/n_cls*100:.1f}% ({n_cls} classes)' if n_cls > 0 else ''
        if ds_ok:
            eval_method = ds_ok[0].eval_method
            best_combo  = ds_ok[0]
            best_val    = best_combo.get(primary)
            add_body(
                f'Protocol: {eval_method}{chance_str}  |  '
                f'Best: {best_combo.model_name}'
                + (f' ({fmt(best_val, primary)})' if best_val is not None else '')
            )
        elif chance_str:
            add_body(chance_str.strip())

        doc.add_paragraph()

        # table: # | model | metric... | (chance row at bottom)
        n_rows  = 1 + len(ds_ok) + len(ds_errs) + (1 if n_cls > 0 else 0)
        tbl2    = doc.add_table(rows=n_rows, cols=2 + n_metrics)
        tbl2.style = 'Table Grid'

        # header
        cell_text(tbl2.rows[0].cells[0], '#',
                  bold=True, center=True, bg=BLUE_MID, color=WHITE, size_pt=8.5)
        cell_text(tbl2.rows[0].cells[1], 'Model',
                  bold=True, bg=BLUE_MID, color=WHITE, size_pt=8.5)
        for k, metric in enumerate(data.metrics):
            cell_text(tbl2.rows[0].cells[2 + k],
                      METRIC_NAMES.get(metric, metric),
                      bold=True, center=True, bg=BLUE_MID, color=WHITE, size_pt=8.5)

        # model rows
        for i, c in enumerate(ds_ok):
            is_best = (i == 0)
            row_bg  = WHITE if i % 2 == 0 else GREY_ALT
            cell_text(tbl2.rows[i + 1].cells[0], str(i + 1),
                      center=True, bg=row_bg, size_pt=8.5)
            cell_text(tbl2.rows[i + 1].cells[1], c.model_name,
                      bold=is_best, bg=row_bg, size_pt=8.5,
                      color=BLUE_MID if is_best else None)
            for k, metric in enumerate(data.metrics):
                txt = fmt_cell(c, metric)
                cell_text(tbl2.rows[i + 1].cells[2 + k], txt,
                          bold=is_best, center=True, bg=row_bg, size_pt=8.5,
                          color=BLUE_MID if is_best else None)

        # error rows
        for j, c in enumerate(ds_errs):
            row_i = 1 + len(ds_ok) + j
            cell_text(tbl2.rows[row_i].cells[0], '-', center=True, color=RED, size_pt=8.5)
            cell_text(tbl2.rows[row_i].cells[1], c.model_name, color=RED, size_pt=8.5)
            for k in range(n_metrics):
                cell_text(tbl2.rows[row_i].cells[2 + k], 'ERROR',
                          center=True, color=RED, size_pt=8.5)

        # chance level row
        if n_cls > 0:
            chance_row_i = 1 + len(ds_ok) + len(ds_errs)
            cell_text(tbl2.rows[chance_row_i].cells[0], '-',
                      center=True, bg=GREY_CH, color=ORANGE, size_pt=8.5)
            cell_text(tbl2.rows[chance_row_i].cells[1],
                      f'Chance level ({n_cls} classes)',
                      bold=False, bg=GREY_CH, color=ORANGE, size_pt=8.5)
            for k, metric in enumerate(data.metrics):
                ch = _chance_value(metric, n_cls)
                cell_text(tbl2.rows[chance_row_i].cells[2 + k],
                          fmt(ch, metric) if ch is not None else '-',
                          center=True, bg=GREY_CH, color=ORANGE, size_pt=8.5, bold=True)

    # ── subject consistency section ────────────────────────────────────────────
    sc_results = _compute_subject_consistency(data)
    if sc_results:
        doc.add_paragraph()
        add_heading('Subject Consistency Analysis', level=1)
        doc.add_paragraph(
            'Cross-model Spearman rank correlation (rho) of per-subject accuracy. '
            'High rho (>0.6) indicates the same subjects underperform regardless of model. '
            '* = subjects consistently in the bottom 25% across all models.'
        ).style = doc.styles['Normal']

        # summary table
        hdr_cols = ['Dataset', 'Subjects', 'Models', 'Mean Spearman rho', 'Consistently Bad Subjects']
        sc_tbl = doc.add_table(rows=1 + len(sc_results), cols=len(hdr_cols))
        sc_tbl.style = 'Table Grid'
        for k, label in enumerate(hdr_cols):
            cell_text(sc_tbl.rows[0].cells[k], label, bold=True, bg=BLUE_DARK, color=WHITE, size_pt=8.5)
        for i, r in enumerate(sc_results):
            bg = WHITE if i % 2 == 0 else GREY_ALT
            spearman = r['mean_spearman']
            corr_str = f'{spearman:.3f}' if spearman is not None else 'N/A'
            bad_str  = ', '.join(str(s) for s in r['consistently_bad']) or 'none'
            cell_text(sc_tbl.rows[i + 1].cells[0], r['dataset'],       bg=bg, size_pt=8.5)
            cell_text(sc_tbl.rows[i + 1].cells[1], str(r['n_subjects']), center=True, bg=bg, size_pt=8.5)
            cell_text(sc_tbl.rows[i + 1].cells[2], str(r['n_models']),   center=True, bg=bg, size_pt=8.5)
            cell_text(sc_tbl.rows[i + 1].cells[3], corr_str,             center=True, bg=bg, size_pt=8.5)
            cell_text(sc_tbl.rows[i + 1].cells[4], bad_str,              bg=bg, size_pt=8.5)

        # per-dataset detail tables
        for r in sc_results:
            doc.add_paragraph()
            add_heading(f'{r["dataset"]}', level=2)
            spearman  = r['mean_spearman']
            corr_note = f'Mean Spearman rho = {spearman:.3f}' if spearman is not None else ''
            if corr_note:
                doc.add_paragraph(corr_note).style = doc.styles['Normal']

            models   = r['models']
            subjects = r['subjects']
            mat      = r['matrix']
            bad_set  = set(r['consistently_bad'])
            n_cols   = 2 + len(models)

            dt = doc.add_table(rows=1 + len(subjects), cols=n_cols)
            dt.style = 'Table Grid'
            cell_text(dt.rows[0].cells[0], 'Subject', bold=True, bg=BLUE_MID, color=WHITE, size_pt=8.0)
            for k, m in enumerate(models):
                cell_text(dt.rows[0].cells[1 + k], m, bold=True, center=True,
                          bg=BLUE_MID, color=WHITE, size_pt=8.0)
            cell_text(dt.rows[0].cells[n_cols - 1], 'Mean', bold=True, center=True,
                      bg=BLUE_DARK, color=WHITE, size_pt=8.0)

            for i, sid in enumerate(subjects):
                bg      = '#FFE0E0' if sid in bad_set else (WHITE if i % 2 == 0 else GREY_ALT)
                label   = f'{sid}*' if sid in bad_set else str(sid)
                cell_text(dt.rows[i + 1].cells[0], label, bold=(sid in bad_set),
                          bg=bg, size_pt=8.0)
                for k, m in enumerate(models):
                    v   = mat[sid].get(m)
                    txt = f'{v*100:.0f}%' if v is not None else '-'
                    cell_text(dt.rows[i + 1].cells[1 + k], txt, center=True, bg=bg, size_pt=8.0)
                mean_v   = r['mean_per_subject'].get(sid)
                mean_str = f'{mean_v*100:.0f}%' if mean_v is not None else '-'
                cell_text(dt.rows[i + 1].cells[n_cols - 1], mean_str, bold=True,
                          center=True, bg=bg, size_pt=8.0)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))


# ── HTML renderer ──────────────────────────────────────────────────────────────

def render_html(data: ReportData, output_path: Path) -> None:
    """Generate a self-contained HTML report from ReportData."""

    def fmt(v, metric) -> str:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return '-'
        if metric in ('accuracy', 'balanced_accuracy', 'f1_macro', 'f1_weighted'):
            return f'{v * 100:.1f}%'
        return f'{v:.3f}'

    def fmt_cell_html(c: CombinationMetrics, metric: str, show_chance: bool = False) -> str:
        v        = c.get(metric)
        seed_std = c.get_std(metric)
        subj_std = c.get_subj_std(metric)
        ch       = c.get_chance(metric)
        txt = fmt(v, metric)
        if seed_std is not None:
            zero = '0.0%' if metric in ('accuracy', 'balanced_accuracy', 'f1_macro', 'f1_weighted') else '0.000'
            seed_str = fmt(seed_std, metric) if c.n_seeds > 1 else zero
            seed_label = f' ({c.n_seeds} seeds)' if c.n_seeds > 1 else ''
            txt += (f' <span style="color:#888;font-size:.85em">'
                    f'&#177;{seed_str}{seed_label}</span>')
        if subj_std is not None:
            txt += (f' <span style="color:#aaa;font-size:.78em">'
                    f'[subj: &#177;{fmt(subj_std, metric)}]</span>')
        if show_chance and v is not None and ch is not None and metric == metric:
            delta = v - ch
            delta_color = '#1a7a1a' if delta > 0 else '#aa0000'
            sign = '+' if delta >= 0 else ''
            txt += (f' <span style="color:{delta_color};font-size:.75em">'
                    f'({sign}{fmt(delta, metric)})</span>')
        return txt

    datasets = data.datasets()
    models   = data.models()
    primary  = data.metrics[0]

    # ── average rank table (Demsar 2006) ──────────────────────────────────────
    from collections import defaultdict
    _model_ranks:  dict = defaultdict(list)
    _model_scores: dict = defaultdict(list)
    for ds in datasets:
        ds_ok_ranked = sorted(
            [c for c in data.by_dataset(ds) if not c.failed and c.get(primary) is not None],
            key=lambda c: c.get(primary) or 0.0, reverse=True,
        )
        for rank, c in enumerate(ds_ok_ranked, start=1):
            _model_ranks[c.model_name].append(rank)
            _model_scores[c.model_name].append(c.get(primary))

    _ranking = []
    for m in models:
        ranks  = _model_ranks.get(m, [])
        scores = _model_scores.get(m, [])
        avg_rank   = sum(ranks)  / len(ranks)  if ranks  else float('inf')
        mean_score = sum(scores) / len(scores) if scores else None
        wins  = sum(1 for r in ranks if r == 1)
        top3  = sum(1 for r in ranks if r <= 3)
        _ranking.append((m, avg_rank, mean_score, wins, top3, len(ranks)))
    _ranking.sort(key=lambda x: x[1])

    ranking_rows = ''
    for pos, (m, avg_rank, mean_score, wins, top3, n_ds) in enumerate(_ranking, start=1):
        bg     = '#ffffff' if pos % 2 == 0 else '#f4f6f9'
        medal  = {1: '&#127947;', 2: '&#129352;', 3: '&#129353;'}.get(pos, '')
        color  = '#1F3864' if pos == 1 else ('#2E75B6' if pos <= 3 else 'inherit')
        fw     = '700' if pos <= 3 else '400'
        score_str = fmt(mean_score, primary) if mean_score is not None else '-'
        ranking_rows += (
            f'<tr>'
            f'<td style="background:{bg};text-align:center;font-weight:{fw};color:{color};padding:6px 8px">'
            f'{pos} {medal}</td>'
            f'<td style="background:{bg};font-weight:{fw};color:{color};padding:6px 12px">{m}</td>'
            f'<td style="background:{bg};text-align:center;font-weight:{fw};color:{color};padding:6px 8px">'
            f'{avg_rank:.2f}</td>'
            f'<td style="background:{bg};text-align:center;padding:6px 8px">{score_str}</td>'
            f'<td style="background:{bg};text-align:center;padding:6px 8px">'
            f'{"*" * wins if wins else "-"} ({wins})</td>'
            f'<td style="background:{bg};text-align:center;padding:6px 8px">{top3} / {n_ds}</td>'
            f'</tr>\n'
        )

    # ── overview NxM grid ─────────────────────────────────────────────────────
    overview_rows = ''
    for i, ds in enumerate(datasets):
        ds_ok  = [c for c in data.by_dataset(ds) if not c.failed]
        best_v = max((c.get(primary) or 0.0) for c in ds_ok) if ds_ok else None
        n_cls  = data.n_classes_for(ds)
        bg     = '#ffffff' if i % 2 == 0 else '#f4f6f9'
        ds_label = ds + (f' <span style="color:#888;font-size:.8em">({n_cls}cl)</span>'
                         if n_cls > 0 else '')
        cells  = f'<td style="background:{bg};font-weight:600;padding:6px 10px">{ds_label}</td>'
        for m in models:
            c       = data.get(ds, m)
            val     = fmt(c.get(primary), primary) if c and not c.failed else ('ERR' if c else '-')
            is_best = (
                c and not c.failed and c.get(primary) is not None
                and best_v is not None
                and abs((c.get(primary) or 0) - best_v) < 1e-9
            )
            color = '#2E75B6' if is_best else ('#AA0000' if (c and c.failed) else 'inherit')
            fw    = '700' if is_best else '400'
            cells += (f'<td style="background:{bg};text-align:center;color:{color};'
                      f'font-weight:{fw};padding:6px 8px">{val}</td>')
        overview_rows += f'<tr>{cells}</tr>\n'

    model_legend = ''.join(
        f'<tr><td style="text-align:center;font-weight:600;padding:4px 10px">{i+1}</td>'
        f'<td style="padding:4px 10px">{m}</td></tr>\n'
        for i, m in enumerate(models)
    )

    ds_sections = ''
    for ds in datasets:
        ds_ok   = sorted(
            [c for c in data.by_dataset(ds) if not c.failed],
            key=lambda c: c.get(primary) or 0.0, reverse=True,
        )
        ds_errs = [c for c in data.by_dataset(ds) if c.failed]
        eval_m  = ds_ok[0].eval_method if ds_ok else ''
        n_cls   = data.n_classes_for(ds)
        chance  = 1.0 / n_cls if n_cls > 0 else None

        chance_badge = ''
        if chance is not None:
            chance_badge = (
                f' <span style="background:#e8f0fe;color:#c55a11;padding:2px 8px;'
                f'border-radius:4px;font-size:.8em;font-weight:600">'
                f'Chance: {chance*100:.1f}% ({n_cls} classes)</span>'
            )

        metric_headers = ''.join(
            f'<th style="background:#2E75B6;color:#fff;padding:6px 10px">'
            f'{METRIC_NAMES.get(m, m)}</th>'
            for m in data.metrics
        )

        rows_html = ''
        for i, c in enumerate(ds_ok):
            is_best = (i == 0)
            bg      = '#ffffff' if i % 2 == 0 else '#f4f6f9'
            color   = '#2E75B6' if is_best else 'inherit'
            fw      = '700' if is_best else '400'
            metric_cells = ''
            for metric in data.metrics:
                txt = fmt_cell_html(c, metric, show_chance=(metric == primary))
                metric_cells += (f'<td style="background:{bg};text-align:center;'
                                 f'color:{color};font-weight:{fw};padding:6px 8px">{txt}</td>')
            rows_html += (
                f'<tr>'
                f'<td style="background:{bg};text-align:center;color:#888;padding:6px 8px">{i+1}</td>'
                f'<td style="background:{bg};color:{color};font-weight:{fw};padding:6px 10px">'
                f'{c.model_name}</td>'
                f'{metric_cells}'
                f'</tr>\n'
            )

        for c in ds_errs:
            rows_html += (
                f'<tr>'
                f'<td style="color:#AA0000;text-align:center;padding:6px 8px">x</td>'
                f'<td style="color:#AA0000;padding:6px 10px">{c.model_name}</td>'
                f'<td colspan="{len(data.metrics)}" style="color:#AA0000;text-align:center;'
                f'padding:6px 8px">ERROR: {c.error[:80]}</td>'
                f'</tr>\n'
            )

        if chance is not None:
            chance_cells = ''.join(
                f'<td style="background:#e8f0fe;text-align:center;color:#c55a11;'
                f'font-weight:600;padding:6px 8px">'
                f'{fmt(_chance_value(metric, n_cls), metric)}</td>'
                for metric in data.metrics
            )
            rows_html += (
                f'<tr>'
                f'<td style="background:#e8f0fe;text-align:center;color:#c55a11;padding:6px 8px">-</td>'
                f'<td style="background:#e8f0fe;color:#c55a11;padding:6px 10px">'
                f'Chance level ({n_cls} classes)</td>'
                f'{chance_cells}'
                f'</tr>\n'
            )

        ds_sections += f'''
        <section style="margin-bottom:2.5rem">
          <h2 style="color:#2E75B6;font-size:1.1rem;margin-bottom:.25rem">{ds}{chance_badge}</h2>
          <p style="color:#666;font-size:.85rem;margin:0 0 .75rem">{eval_m}</p>
          <table style="width:100%;border-collapse:collapse;font-size:.875rem">
            <thead><tr>
              <th style="background:#2E75B6;color:#fff;padding:6px 8px;width:40px">#</th>
              <th style="background:#2E75B6;color:#fff;padding:6px 10px;text-align:left">Model</th>
              {metric_headers}
            </tr></thead>
            <tbody>{rows_html}</tbody>
          </table>
        </section>'''

    ok           = [c for c in data.combinations if not c.failed]
    best_overall = max(ok, key=lambda c: c.get(primary) or 0.0) if ok else None
    best_line    = ''
    if best_overall:
        v = best_overall.get(primary)
        best_line = (
            f'Best single result ({METRIC_NAMES.get(primary, primary)}): '
            f'<strong>{best_overall.model_name}</strong> on '
            f'<strong>{best_overall.dataset_name}</strong>: {fmt(v, primary)}'
        )

    metric_header_cells = ''.join(
        f'<th style="background:#2E75B6;color:#fff;padding:6px 8px">({i+1})</th>'
        for i in range(len(models))
    )

    html = f'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Benchmark Report: {data.benchmark_name}</title>
<style>
  body{{font-family:Arial,Helvetica,sans-serif;margin:2rem auto;color:#222;max-width:1400px;line-height:1.5}}
  h1{{color:#1F3864;font-size:1.5rem;border-bottom:2px solid #2E75B6;padding-bottom:.4rem}}
  h2{{color:#2E75B6;font-size:1.05rem;margin-top:2rem;margin-bottom:.4rem}}
  table{{border-collapse:collapse;width:100%;font-size:.875rem;margin-bottom:.5rem}}
  th,td{{border:1px solid #ddd;padding:5px 8px}}
  th{{text-align:center;white-space:nowrap}}
  .meta{{color:#555;font-size:.875rem;margin:.2rem 0}}
  .legend td{{padding:4px 10px;border:1px solid #eee}}
  .rank-note{{font-size:.8rem;color:#666;margin-top:.25rem}}
  section{{border-top:1px solid #eee;padding-top:1.2rem}}
</style>
</head>
<body>
<h1>Benchmark Report: {data.benchmark_name}</h1>
<p class="meta">Datasets: {len(datasets)} | Models: {len(models)} | Combinations: {len(data.combinations)} | OK: {len(ok)}</p>
<p class="meta">{best_line}</p>
<p class="meta">Metrics: {", ".join(METRIC_NAMES.get(m, m) for m in data.metrics)}</p>

<h2>Model Ranking (average rank across datasets)</h2>
<p class="rank-note">Average rank: lower is better. A model ranked 1st on every dataset has avg rank 1.0.
Useful for identifying models that generalise well even if they never win individually.</p>
<table style="width:auto;min-width:560px">
  <thead><tr>
    <th style="background:#1F3864;color:#fff;padding:6px 10px">Pos.</th>
    <th style="background:#1F3864;color:#fff;padding:6px 14px;text-align:left">Model</th>
    <th style="background:#1F3864;color:#fff;padding:6px 10px">Avg Rank</th>
    <th style="background:#1F3864;color:#fff;padding:6px 10px">Mean {METRIC_NAMES.get(primary, primary)}</th>
    <th style="background:#1F3864;color:#fff;padding:6px 10px">Wins (#1)</th>
    <th style="background:#1F3864;color:#fff;padding:6px 10px">Top-3 / Datasets</th>
  </tr></thead>
  <tbody>{ranking_rows}</tbody>
</table>

<h2>Overview grid - {METRIC_NAMES.get(primary, primary)}</h2>
<p style="font-size:.85rem;color:#555">(Ncl) = number of classes. Bold = best per dataset.</p>
<div style="overflow-x:auto">
<table>
  <thead><tr>
    <th style="background:#2E75B6;color:#fff;text-align:left;padding:6px 10px">Dataset</th>
    {metric_header_cells}
  </tr></thead>
  <tbody>{overview_rows}</tbody>
</table>
</div>
<h2>Model legend</h2>
<table class="legend" style="width:auto">
  <tbody>{model_legend}</tbody>
</table>
{ds_sections}
{_subject_consistency_html(data)}
</body>
</html>'''

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding='utf-8')


# ── CLI ────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description='Generate benchmark reports (docx or html) from cache or CSV.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        '--type', choices=['docx', 'html'], default='docx',
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--cache', type=Path)
    source.add_argument('--csv',   type=Path)
    parser.add_argument(
        '--metric', nargs='+', default=DEFAULT_METRICS,
        choices=list(METRIC_NAMES), metavar='METRIC',
    )
    parser.add_argument('--output',      '-o', type=Path, default=None)
    parser.add_argument('--title',             type=str,  default=None)
    parser.add_argument('--orientation',       choices=['landscape', 'portrait'], default='landscape')
    parser.add_argument('--paradigm',          default='motor_imagery')
    parser.add_argument('--list-metrics',      action='store_true')

    args = parser.parse_args()

    if args.list_metrics:
        print('Available metrics:')
        for key, label in METRIC_NAMES.items():
            note = '' if key == 'accuracy' else ' (requires --cache)'
            print(f'  {key:<20} {label}{note}')
        return

    if args.cache:
        print(f'Loading from cache: {args.cache}')
        report_data = load_from_cache(args.cache, args.metric, args.paradigm)
        source_stem = args.cache.parent.name
        source_path = args.cache
    else:
        print(f'Loading from CSV: {args.csv}')
        report_data = load_from_csv(args.csv, args.metric)
        source_stem = args.csv.stem.removeprefix('summary_')
        source_path = args.csv

    if args.title:
        report_data.benchmark_name = args.title

    print(
        f'  {len(report_data.combinations)} combinations | '
        f'{len(report_data.datasets())} datasets | '
        f'{len(report_data.models())} models'
    )

    ext    = '.docx' if args.type == 'docx' else '.html'
    output = args.output or source_path.parent / f'report_{source_stem}{ext}'

    print(f'Generating {args.type.upper()}: {output}')

    if args.type == 'docx':
        render_docx(report_data, output, orientation=args.orientation)
    else:
        render_html(report_data, output)

    print(f'Done -> {output}')


if __name__ == '__main__':
    main()
