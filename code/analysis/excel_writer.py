"""Writes tables to Excel files (without other packages) in the layout of the files of this repository."""
import json
import os
import re
import zipfile
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

# numbers of the cell formats in STYLES; LEFT and BOTTOM are added for a line left of a group of columns and below the headings
TEXT, HEAD, WHOLE, FOUR, TWO, LEFT_TEXT, BOLD = range(7)
LEFT, BOTTOM = 8, 16
FORMATS = ((0, 0, 'center'), (0, 1, 'center'), (1, 0, 'center'), (164, 0, 'center'), (2, 0, 'center'), (0, 0, 'left'), (0, 1, 'left'),
           (0, 0, 'center'))
XML = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
MAIN = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
DOC = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
PACKAGE = 'http://schemas.openxmlformats.org/package/2006'
LINE = 'style="medium"><color auto="1"/>'
STYLES = (f'{XML}<styleSheet xmlns="{MAIN}"><numFmts count="1"><numFmt numFmtId="164" formatCode="0.0000"/></numFmts>'
          '<fonts count="2"><font><sz val="11"/><name val="Times New Roman"/><family val="1"/></font>'
          '<font><b/><sz val="11"/><name val="Times New Roman"/><family val="1"/></font></fonts>'
          '<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills><borders count="4">'
          + ''.join(f'<border>{a}<right/><top/>{b}<diagonal/></border>' for b in ('<bottom/>', f'<bottom {LINE}</bottom>')
                    for a in ('<left/>', f'<left {LINE}</left>'))
          + '</borders><cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs><cellXfs count="32">'
          + ''.join(f'<xf numFmtId="{f}" fontId="{b}" fillId="0" borderId="{e}" xfId="0" applyNumberFormat="1" applyFont="1" applyBorder="1" applyAlignment="1">'
                    f'<alignment horizontal="{h}" vertical="center"/></xf>' for e in range(4) for f, b, h in FORMATS)
          + '</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')


# ---------------------------------------------------------------- file
def letters(j):
    """Name of column j (0 = A)."""
    s = ''
    j += 1
    while j:
        j, r = divmod(j - 1, 26)
        s = chr(65 + r) + s
    return s


def cell(ref, v, style):
    if v is None or (isinstance(v, (float, np.floating)) and not np.isfinite(v)):
        return ''
    if isinstance(v, (bool, np.bool_)):
        v = 'yes' if v else 'no'
    if isinstance(v, str):
        return f'<c r="{ref}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{escape(v)}</t></is></c>' if v else f'<c r="{ref}" s="{style}"/>'
    if isinstance(v, tuple):                     # formula and its value
        return f'<c r="{ref}" s="{style}"><f>{escape(v[0])}</f><v>{float(v[1])!r}</v></c>'
    return f'<c r="{ref}" s="{style}"><v>{v.item() if isinstance(v, np.generic) else v!r}</v></c>'


def sheet_xml(rows, widths, freeze=(0, 0), table=None, merges=()):
    """rows: heading rows of (value, format); table: DataFrame below them and the formats of its columns."""
    df, styles = table or (pd.DataFrame(), [])
    n, k = len(rows) + len(df), max([len(r) for r in rows] + [df.shape[1]])
    r, c = freeze
    split = (f'xSplit="{c}" ' if c else '') + (f'ySplit="{r}" ' if r else '')
    pane = f'<pane {split}topLeftCell="{letters(c)}{r + 1}" activePane="{"bottomRight" if c else "bottomLeft"}" state="frozen"/>' if split else ''
    out = [f'{XML}<worksheet xmlns="{MAIN}"><dimension ref="A1:{letters(k - 1)}{n}"/><sheetViews><sheetView workbookViewId="0">{pane}</sheetView></sheetViews><cols>'
           + ''.join(f'<col min="{j + 1}" max="{j + 1}" width="{w}" customWidth="1"/>' for j, w in enumerate(widths))
           + '</cols><sheetData>']
    for i, row in enumerate(rows, 1):
        out.append(f'<row r="{i}">' + ''.join(cell(f'{letters(j)}{i}', *x) for j, x in enumerate(row) if x) + '</row>')
    names, first = [letters(j) for j in range(df.shape[1])], len(rows) + 1
    columns = [df.iloc[:, j].tolist() for j in range(df.shape[1])]
    if len(df) and all(t.kind in 'if' for t in df.dtypes) and np.isfinite(df.to_numpy(float)).all():          # only numbers: faster
        pattern = '<row r="%d">' + ''.join(f'<c r="{a}%d" s="{t}"><v>%s</v></c>' for a, t in zip(names, styles)) + '</row>'
        numbers = range(first, first + len(df))
        out += [pattern % v for v in zip(numbers, *[x for values in columns for x in (numbers, values)])]
    else:
        out += [f'<row r="{i}">' + ''.join(cell(f'{a}{i}', v, t) for a, v, t in zip(names, values, styles)) + '</row>'
                for i, values in enumerate(zip(*columns), first)]
    out.append('</sheetData>')
    if merges:
        out.append(f'<mergeCells count="{len(merges)}">' + ''.join(f'<mergeCell ref="{m}"/>' for m in merges) + '</mergeCells>')
    return ''.join(out) + '</worksheet>'


def contents(name, sheets):
    """First sheet: subject of the file, its sheets and the meaning of the names. The texts are in contents.json."""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'contents.json'), encoding='utf-8') as f:
        texts = json.load(f)
    if name.startswith('All Solutions/'):
        method, mode, production = name.split('/')[1].split(' - ')
        info = texts['All Solutions']
        method = re.sub(r' (\d+)$', r' (\1%)', method)
        title, note = f'{info["title"]} {method}, {mode.lower()} shipping, production strategy {production}', None
        there = [(s, 'delivery strategy {1}, routing strategy {2}, crossover operator {3}'.format(*s.split('-'))) for s in sheets]
    else:
        info = texts[name]
        title, there = info['title'], [(s, info['sheets'][s]) for s in sheets]
        note = texts['note'] + ('; ' + texts['star'] if any(x.endswith('*') for _, x in there) else '')
    # third item of a name: explained only if it is a heading in the file or a part of the title
    headings = {x[0] for s in sheets.values() for r in s['rows'] for x in r if x}
    names = [(a, b) for a, b, column in info['names'] if column is None or column in headings or column in title]
    rows = [[(title, BOLD)], *([[(note, LEFT_TEXT)]] if note else []), []]
    for a, b, table in (('Sheet', 'Content', there), ('Name', 'Meaning', names)):
        rows += [[(a, BOLD + BOTTOM), (b, BOLD + BOTTOM)]] + [[(x, LEFT_TEXT), (y, LEFT_TEXT)] for x, y in table] + [[]]
    return dict(rows=rows[:-1], widths=[36, 110])


def write_book(folder, name, sheets, level=9):
    """sheets: {name of the sheet: arguments of sheet_xml}"""
    sheets = {'Contents': contents(name, sheets), **sheets}
    path = os.path.join(folder, name + '.xlsx')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = range(1, len(sheets) + 1)
    kind = 'application/vnd.openxmlformats-officedocument.spreadsheetml'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=level) as z:
        z.writestr('[Content_Types].xml',
                   f'{XML}<Types xmlns="{PACKAGE}/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                   f'<Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="{kind}.sheet.main+xml"/>'
                   f'<Override PartName="/xl/styles.xml" ContentType="{kind}.styles+xml"/>'
                   + ''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="{kind}.worksheet+xml"/>' for i in n)
                   + '</Types>')
        z.writestr('_rels/.rels', f'{XML}<Relationships xmlns="{PACKAGE}/relationships"><Relationship Id="rId1" Type="{DOC}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr('xl/workbook.xml', f'{XML}<workbook xmlns="{MAIN}" xmlns:r="{DOC}"><sheets>'
                   + ''.join(f'<sheet name="{escape(s)}" sheetId="{i}" r:id="rId{i}"/>' for i, s in zip(n, sheets))
                   + '</sheets><calcPr calcId="191029"/></workbook>')
        z.writestr('xl/_rels/workbook.xml.rels', f'{XML}<Relationships xmlns="{PACKAGE}/relationships">'
                   + ''.join(f'<Relationship Id="rId{i}" Type="{DOC}/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in n)
                   + f'<Relationship Id="rId{len(sheets) + 1}" Type="{DOC}/styles" Target="styles.xml"/></Relationships>')
        z.writestr('xl/styles.xml', STYLES)
        for i, s in zip(n, sheets.values()):
            z.writestr(f'xl/worksheets/sheet{i}.xml', sheet_xml(**s))
    return os.path.normpath(path)


# ---------------------------------------------------------------- layouts
def style_of(v):
    """Whole numbers, 4 decimals (small values) or 2 decimals (large values)."""
    if v.dtype.kind not in 'if':
        return TEXT
    x = v.dropna()
    if (x == x.round()).all():
        return WHOLE
    return FOUR if x.abs().max() < 100 else TWO


def plain(df):
    """Table with one heading row."""
    df = df.reset_index(drop=True)
    styles = [FOUR if re.match(r'p($| \()', c) else style_of(df[c]) for c in df]
    widths = [min(60, max([len(c) + 2, 9] + [len(x) + 2 for x in df[c].dropna().unique() if isinstance(x, str)])) for c in df]
    return dict(rows=[[(c, HEAD + BOTTOM) for c in df]], widths=widths, freeze=(1, 0), table=(df, styles))


def wide(left, groups):
    """Groups of columns side by side. left: DataFrame of the factors; groups: [(heading, [(second heading, {column: values})])]."""
    second = any(b for _, parts in groups for b, _ in parts)
    L = j = left.shape[1]
    columns, heads, merges, edges = [left[c] for c in left], [[None] * L, [None] * L, list(left)], [], set()
    widths = [max(9, len(c) + 2, 0 if left[c].dtype.kind in 'if' else 14) for c in left]
    for title, parts in groups:
        first, k = j, sum(len(block) for _, block in parts)
        edges.add(j)
        for b, block in parts:
            if b and len(block) > 1:
                merges.append(f'{letters(j)}2:{letters(j + len(block) - 1)}2')
            for i, (c, v) in enumerate(block.items()):
                columns.append(pd.Series(np.asarray(v), index=left.index))
                for head, x in zip(heads, (title if j == first else None, b if i == 0 else None, c)):
                    head.append(x or None)
                widths.append(max(10.5, len(c) + 2, (len(title) + 3) / k if title else 0))
                j += 1
        if title and k > 1:
            merges.append(f'{letters(first)}1:{letters(j - 1)}1')
    if not second:
        del heads[1]
    n = len(heads)
    rows = [[(x or '', (HEAD if x else TEXT) + LEFT * (k in edges) + BOTTOM * (i == n - 1)) if x or k in edges or i == n - 1 else None
             for k, x in enumerate(head)]
            for i, head in enumerate(heads)]
    table = pd.concat(columns, axis=1)
    return dict(rows=rows, widths=widths, freeze=(n, L), merges=merges,
                table=(table, [style_of(table.iloc[:, k]) + LEFT * (k in edges) for k in range(j)]))


def box_plots(left, blocks):
    """Values of box plots: blocks side by side with an empty column between them, means below. blocks: [(heading, measure, {algorithm: values})]"""
    n, L = len(left), left.shape[1]
    empty = [None] * L
    rows = [[*empty], [*empty], [(c, HEAD) for c in left]] + [[(x, WHOLE) for x in r] for r in left.values.tolist()] + [[*empty], [*empty]]
    widths = [9] * L
    for b, (title, measure, block) in enumerate(blocks):
        if b:
            for r in rows:
                r.append(None)
            widths.append(9)
        for i, (a, v) in enumerate(block.items()):
            c, style = letters(len(rows[0])), style_of(pd.Series(v))
            mean = (f'AVERAGE({c}4:{c}{n + 3})', v.mean())
            column = [None if i else (title, BOLD), (a, HEAD), (measure, HEAD)] + [(x, style) for x in v.tolist()] + [None, (mean, FOUR)]
            for r, x in zip(rows, column):
                r.append(x)
            widths.append(1.25 * len(a) + 3)
    return dict(rows=rows, widths=widths, freeze=(3, L))
