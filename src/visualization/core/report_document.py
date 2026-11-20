from __future__ import annotations

from src.visualization.core.base_table import BaseTable


class ReportDocument:
    'Builds a .docx report by composing BaseTable objects and raw headings.'

    def __init__(self, title: str = '') -> None:
        from docx import Document
        self._doc = Document()
        if title:
            self._doc.add_heading(title, level=1)

    def add_table(self, table: 'BaseTable') -> 'ReportDocument':
        'Append a BaseTable as a Word-native table.'
        table.to_docx_table(self._doc)
        self._doc.add_paragraph('')
        return self

    def add_heading(self, text: str, level: int = 2) -> 'ReportDocument':
        'Append a heading paragraph.'
        self._doc.add_heading(text, level=level)
        return self

    def add_paragraph(self, text: str = '') -> 'ReportDocument':
        'Append a plain paragraph.'
        self._doc.add_paragraph(text)
        return self

    def save(self, path: str) -> None:
        'Save the document to disk.'
        self._doc.save(path)
        print(f'Saved: {path}')