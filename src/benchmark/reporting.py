# src/benchmark/reporting.py
"""
BenchmarkReporter — gera tabelas e relatórios a partir de BenchmarkResult.

Produz:
  - {output_dir}/summary_{benchmark_name}.csv        ← visão geral NxM
  - {output_dir}/by_dataset/{dataset}.csv            ← modelos ordenados por accuracy
  - {output_dir}/by_dataset/{dataset}.md             ← relatório markdown por dataset
  - {output_dir}/by_model/{model}.csv                ← datasets ordenados por accuracy
  - {output_dir}/by_model/{model}.md                 ← relatório markdown por modelo
  - {output_dir}/per_subject/{dataset}_{model}.csv   ← resultados por sujeito
"""

from __future__ import annotations
import csv
from datetime import datetime
from pathlib import Path
from typing import List, Optional

from src.benchmark.results import BenchmarkResult, CombinationResult


class BenchmarkReporter:
    """
    Gera todos os ficheiros de output a partir de um BenchmarkResult.

    Uso:
        reporter = BenchmarkReporter(output_dir='reports/benchmark')
        reporter.save_all(result)
    """

    def __init__(self, output_dir: str = 'reports/benchmark') -> None:
        self.output_dir = Path(output_dir)

    def save_all(self, result: BenchmarkResult) -> None:
        """Gera todos os ficheiros de output."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'by_dataset').mkdir(exist_ok=True)
        (self.output_dir / 'by_model').mkdir(exist_ok=True)
        (self.output_dir / 'per_subject').mkdir(exist_ok=True)

        self._save_summary_csv(result)
        self._save_by_dataset(result)
        self._save_by_model(result)
        self._save_per_subject(result)
        self._save_overview_md(result)

        print(f'\n📁 Relatórios guardados em: {self.output_dir}/')

    # ── summary NxM ────────────────────────────────────────────────────────

    def _save_summary_csv(self, result: BenchmarkResult) -> None:
        path = self.output_dir / f'summary_{result.benchmark_name}.csv'
        rows = [c.to_row() for c in result.combinations]
        _write_csv(path, rows)
        print(f'  ✓ {path}')

    # ── por dataset ─────────────────────────────────────────────────────────

    def _save_by_dataset(self, result: BenchmarkResult) -> None:
        for ds_name in result.datasets():
            combos = result.by_dataset(ds_name)
            safe = _safe_name(ds_name)

            # CSV
            csv_path = self.output_dir / 'by_dataset' / f'{safe}.csv'
            rows = sorted(
                [c.to_row() for c in combos],
                key=lambda r: float(r['accuracy_mean']) if r['accuracy_mean'] == r['accuracy_mean'] else -1,
                reverse=True,
            )
            _write_csv(csv_path, rows)

            # Markdown
            md_path = self.output_dir / 'by_dataset' / f'{safe}.md'
            md_path.write_text(self._dataset_md(ds_name, combos, result.benchmark_name))
            print(f'  ✓ {md_path}')

    def _dataset_md(
        self, ds_name: str, combos: List[CombinationResult], benchmark_name: str
    ) -> str:
        ok = sorted([c for c in combos if not c.failed], key=lambda c: -c.accuracy_mean)
        err = [c for c in combos if c.failed]

        lines = [
            f'# {ds_name}',
            f'',
            f'**Benchmark:** {benchmark_name}  ',
            f'**Gerado em:** {datetime.now().strftime("%Y-%m-%d %H:%M")}  ',
            f'**Protocolo:** {combos[0].eval_method if combos else "—"}  ',
            f'',
            '## Resultados por Modelo',
            '',
            '| Rank | Modelo | Accuracy | Std |',
            '|------|--------|----------|-----|',
        ]
        for rank, c in enumerate(ok, 1):
            lines.append(f'| {rank} | {c.model_name} | {c.accuracy_mean:.4f} | ±{c.accuracy_std:.4f} |')
        for c in err:
            lines.append(f'| — | {c.model_name} | ERROR | {c.error} |')

        if ok:
            best = ok[0]
            lines += [
                '',
                f'**Melhor modelo:** {best.model_name} com {best.accuracy_mean:.3f} ± {best.accuracy_std:.3f}',
            ]

        # per-subject do melhor modelo
        if ok and ok[0].per_subject:
            best = ok[0]
            lines += [
                '',
                f'## Resultados por Sujeito — {best.model_name}',
                '',
                '| Sujeito | Accuracy |',
                '|---------|----------|',
            ]
            for subj, acc in sorted(best.per_subject.items()):
                lines.append(f'| {subj} | {acc:.4f} |')

        return '\n'.join(lines) + '\n'

    # ── por modelo ──────────────────────────────────────────────────────────

    def _save_by_model(self, result: BenchmarkResult) -> None:
        for model_name in result.models():
            combos = result.by_model(model_name)
            safe = _safe_name(model_name)

            # CSV
            csv_path = self.output_dir / 'by_model' / f'{safe}.csv'
            rows = sorted(
                [c.to_row() for c in combos],
                key=lambda r: float(r['accuracy_mean']) if r['accuracy_mean'] == r['accuracy_mean'] else -1,
                reverse=True,
            )
            _write_csv(csv_path, rows)

            # Markdown
            md_path = self.output_dir / 'by_model' / f'{safe}.md'
            md_path.write_text(self._model_md(model_name, combos, result.benchmark_name))
            print(f'  ✓ {md_path}')

    def _model_md(
        self, model_name: str, combos: List[CombinationResult], benchmark_name: str
    ) -> str:
        ok = sorted([c for c in combos if not c.failed], key=lambda c: -c.accuracy_mean)
        err = [c for c in combos if c.failed]

        lines = [
            f'# {model_name}',
            f'',
            f'**Benchmark:** {benchmark_name}  ',
            f'**Gerado em:** {datetime.now().strftime("%Y-%m-%d %H:%M")}  ',
            f'',
            '## Performance por Dataset',
            '',
            '| Rank | Dataset | Accuracy | Std | Protocolo |',
            '|------|---------|----------|-----|-----------|',
        ]
        for rank, c in enumerate(ok, 1):
            lines.append(
                f'| {rank} | {c.dataset_name} | {c.accuracy_mean:.4f} | ±{c.accuracy_std:.4f} | {c.eval_method} |'
            )
        for c in err:
            lines.append(f'| — | {c.dataset_name} | ERROR | — | {c.error} |')

        if ok:
            avg = sum(c.accuracy_mean for c in ok) / len(ok)
            lines += [
                '',
                f'**Accuracy média cross-dataset:** {avg:.3f}',
            ]

        return '\n'.join(lines) + '\n'

    # ── per-subject ─────────────────────────────────────────────────────────

    def _save_per_subject(self, result: BenchmarkResult) -> None:
        for combo in result.combinations:
            if combo.failed or not combo.per_subject:
                continue
            ds_safe = _safe_name(combo.dataset_name)
            m_safe = _safe_name(combo.model_name)
            path = self.output_dir / 'per_subject' / f'{ds_safe}_{m_safe}.csv'
            rows = [
                {'subject': subj, 'accuracy': acc}
                for subj, acc in sorted(combo.per_subject.items())
            ]
            _write_csv(path, rows)

    # ── overview markdown ────────────────────────────────────────────────────

    def _save_overview_md(self, result: BenchmarkResult) -> None:
        """Tabela NxM geral em markdown — linhas=datasets, colunas=modelos."""
        path = self.output_dir / f'overview_{result.benchmark_name}.md'
        table = result.accuracy_table()
        models = result.models()

        lines = [
            f'# Benchmark: {result.benchmark_name}',
            f'',
            f'**Gerado em:** {datetime.now().strftime("%Y-%m-%d %H:%M")}',
            f'',
            '## Tabela Geral (accuracy mean ± std)',
            '',
        ]

        # cabeçalho
        header = '| Dataset | ' + ' | '.join(models) + ' |'
        sep =    '|---------|' + '|'.join(['------'] * len(models)) + '|'
        lines += [header, sep]

        for ds in result.datasets():
            cells = [table[ds].get(m, '—') for m in models]
            lines.append('| ' + ds + ' | ' + ' | '.join(cells) + ' |')

        # notas de rodapé
        ok = [c for c in result.combinations if not c.failed]
        err = [c for c in result.combinations if c.failed]
        lines += [
            '',
            f'**Total combinações:** {len(result.combinations)} | **OK:** {len(ok)} | **Erros:** {len(err)}',
        ]

        if err:
            lines += ['', '### Combinações com Erro', '']
            for c in err:
                lines.append(f'- **{c.model_name}** × **{c.dataset_name}**: {c.error}')

        path.write_text('\n'.join(lines) + '\n')
        print(f'  ✓ {path}')


# ── helpers ────────────────────────────────────────────────────────────────────

def _safe_name(name: str) -> str:
    """Converte nome de classe para nome de ficheiro seguro."""
    return name.lower().replace(' ', '_').replace('+', '_').replace('/', '_')


def _write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)