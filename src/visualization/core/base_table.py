from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class BaseTable(ABC):
    'Base class for tables that can render as Word-native or matplotlib PNG.'

    title: str = ''

    @abstractmethod
    def to_dataframe(self) -> pd.DataFrame:
        'Return table data as a DataFrame.'
        ...

    def to_docx_table(self, doc: 'Document') -> 'Document':
        'Add this table to an existing python-docx Document and return it.'
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.oxml.ns import qn
        from docx.oxml import OxmlElement
        from docx.shared import Pt, RGBColor

        df = self.to_dataframe()

        if self.title:
            doc.add_heading(self.title, level=2)

        t = doc.add_table(rows=1 + len(df), cols=len(df.columns))
        t.style = 'Table Grid'

        # header row
        header_row = t.rows[0]
        for j, col in enumerate(df.columns):
            cell = header_row.cells[j]
            cell.text = str(col)
            run = cell.paragraphs[0].runs[0]
            run.bold = True
            run.font.size = Pt(10)
            # dark background on header
            tc = cell._tc
            tcPr = tc.get_or_add_tcPr()
            shd = OxmlElement('w:shd')
            shd.set(qn('w:val'), 'clear')
            shd.set(qn('w:color'), 'auto')
            shd.set(qn('w:fill'), '343A40')
            tcPr.append(shd)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

        # data rows
        method_fills = {
            'PSJ': 'D4EDDA',
            'glorot_uniform': 'FFF3CD',
            'he': 'F8D7DA',
        }
        for i, (_, row) in enumerate(df.iterrows()):
            tr = t.rows[i + 1]
            method_val = str(row.iloc[0]) if len(row) > 0 else ''
            fill = method_fills.get(method_val, 'FFFFFF')
            for j, val in enumerate(row):
                cell = tr.cells[j]
                cell.text = str(val)
                cell.paragraphs[0].runs[0].font.size = Pt(9)
                tc = cell._tc
                tcPr = tc.get_or_add_tcPr()
                shd = OxmlElement('w:shd')
                shd.set(qn('w:val'), 'clear')
                shd.set(qn('w:color'), 'auto')
                shd.set(qn('w:fill'), fill)
                tcPr.append(shd)

        return doc

    def to_png(self, path: str, figsize: Optional[tuple[float, float]] = None) -> None:
        'Render table as a PNG image using matplotlib.'
        df = self.to_dataframe()

        method_colors = {
            'PSJ': '#d4edda',
            'glorot_uniform': '#fff3cd',
            'he': '#f8d7da',
        }

        fig_h = figsize[1] if figsize else max(1.5, 0.45 * (len(df) + 1))
        fig_w = figsize[0] if figsize else max(8.0, 1.6 * len(df.columns))
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))
        ax.axis('off')

        row_colors = []
        for _, row in df.iterrows():
            method_val = str(row.iloc[0]) if len(row) > 0 else ''
            color = method_colors.get(method_val, '#ffffff')
            row_colors.append([color] * len(df.columns))

        tbl = ax.table(
            cellText=df.values.tolist(),
            colLabels=df.columns.tolist(),
            cellLoc='center',
            loc='center',
            cellColours=row_colors,
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.auto_set_column_width(col=list(range(len(df.columns))))

        for j in range(len(df.columns)):
            tbl[(0, j)].set_facecolor('#343a40')
            tbl[(0, j)].get_text().set_color('white')
            tbl[(0, j)].get_text().set_fontweight('bold')

        if self.title:
            ax.set_title(self.title, fontsize=10, fontweight='bold', pad=4, loc='left')

        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()