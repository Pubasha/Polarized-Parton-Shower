"""Replace Figure 6 text without reconstructing or modifying its numerical paths.

The accepted fine-binned collaborator PDF is the source. All text blocks are
removed. Every non-text PDF drawing instruction is retained, with one common
scale and translation for manuscript-width placement. A LaTeX text layer then
supplies Latin Modern labels at their intended final printed sizes.
"""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import pdfplumber
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import ContentStream, NameObject, RectangleObject

root = Path(__file__).resolve().parent
source = root / 'provenance/isr_closure_original.pdf'
build = root / 'provenance/isr_typography_build'
build.mkdir(exist_ok=True)
out = root / 'figures/isr_closure_draft.pdf'
width = 430.206 / 72.27 * 72
scale = width / 864
bottom_pad = 6.0
height = 525.6 * scale + bottom_pad
reader = PdfReader(source)
page = reader.pages[0]
assert tuple(map(float, page.mediabox)) == (0., 0., 864., 525.6)
operations = page.get_contents().operations
kept = []
inside = False
removed_blocks = 0
for operands, operator in operations:
    if operator == b'BT':
        assert not inside
        inside = True
        removed_blocks += 1
    elif operator == b'ET':
        assert inside
        inside = False
    elif not inside:
        kept.append((operands, operator))
assert not inside and removed_blocks > 20
assert not any(op in (b'Tj', b'TJ', b"'", b'"') for _, op in kept)
stream = ContentStream(None, reader)
stream.operations = kept
page[NameObject('/Contents')] = stream
original_vector_hash = hashlib.sha256(stream.get_data()).hexdigest()
page['/Resources'].pop('/Font', None)
page.add_transformation(Transformation().scale(scale).translate(0, bottom_pad))
page.mediabox = RectangleObject((0, 0, width, height))
writer = PdfWriter()
writer.add_page(page)
base = build / 'graphics_base.pdf'
with base.open('wb') as f:
    writer.write(f)
with pdfplumber.open(base) as check:
    assert not check.pages[0].chars

# Coordinates refer to the original drawing. Font sizes are final LaTeX pt.
nodes = []
labels = []
def label(text, x, y, size=9, anchor='center', angle=0, final=False):
    if not final:
        x, y = x * scale, y * scale + bottom_pad
    nodes.append(
        rf'\node[anchor={anchor},rotate={angle},inner sep=0pt,outer sep=0pt] '
        rf'at ({x:.6f}bp,{y:.6f}bp) '
        rf'{{\fontsize{{{size}}}{{{size*1.2}}}\selectfont {text}}};')
    labels.append(dict(text=text, x_bp=x, y_bp=y, size_pt=size, anchor=anchor))

# Major y ticks sit at the original grid-line coordinates.
for y, power in ((353.170, -2), (429.551, -1), (505.931, 0)):
    label(rf'$10^{{{power}}}$', 69.35, y, anchor='east')
for y, power in zip((73.277, 108.519, 143.762, 179.004, 214.247, 249.489),
                    (-4, -3, -2, -1, 0, 1)):
    label(rf'$10^{{{power}}}$', 69.35, y, anchor='east')
for y, value in zip((304.194, 352.559, 400.923, 449.288, 497.652),
                    ('0.0', '0.1', '0.2', '0.3', '0.4')):
    label(rf'${value}$', 500.98, y, anchor='east')
for y, value in zip((63.592, 93.056, 122.521, 151.985, 181.450, 210.914, 240.379),
                    ('0.00', '0.02', '0.04', '0.06', '0.08', '0.10', '0.12')):
    label(rf'${value}$', 500.98, y, anchor='east')
for offset in (0., 431.12):
    for x, power in zip((73.44, 191.30, 309.16), (-3, -2, -1)):
        label(rf'$10^{{{power}}}$', (x+offset)*scale,
              47.304*scale+bottom_pad-3, anchor='north', final=True)
    label('$x$', (244.52+offset)*scale, 5.8, size=10, final=True)

# Axis titles are moved outward to leave room for the larger tick labels.
for text, x, y in ((r'$x\,f_u(x,Q)$', 8., 405.2795),
                   (r'$x\,f_g(x,Q)$', 8., 157.1125),
                   (r'$x\,\Delta f_u(x,Q)$', 221.5, 405.2795),
                   (r'$x\,\Delta f_g(x,Q)$', 221.5, 157.1125)):
    label(text, x, y*scale+bottom_pad, size=10, angle=90, final=True)
for text, x, y in ((r'$u$', 90.55, 424.65),
                   (r'$g$', 90.55, 176.48),
                   (r'$\Delta u$', 521.67, 489.71),
                   (r'$\Delta g$', 521.67, 241.54)):
    label(text, x, y, size=10, anchor='west')
for q, x, y in (('1.0', 125.24, 335.57), ('3', 125.24, 315.77),
                ('10', 273.19, 335.57), ('30', 273.19, 315.77)):
    label(rf'$Q={q}\,\mathrm{{GeV}}$', x, y, size=8.5, anchor='west')
label('DGLAP reference', 125.24, 87.41, size=8.5, anchor='west')
label('Backward ISR histories', 125.24, 67.61, size=8.5, anchor='west')

tex = '\n'.join([
    r'\documentclass{article}',
    rf'\usepackage[paperwidth={width:.8f}bp,paperheight={height:.8f}bp,margin=0pt]{{geometry}}',
    r'\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}\usepackage{tikz}',
    r'\pagestyle{empty}', r'\begin{document}', r'\null',
    r'\begin{tikzpicture}[remember picture,overlay]',
    r'\begin{scope}[shift={(current page.south west)}]',
    *nodes, r'\end{scope}', r'\end{tikzpicture}', r'\end{document}', ''])
(build / 'labels.tex').write_text(tex)
latex = shutil.which('pdflatex') or '/Library/TeX/texbin/pdflatex'
for _ in range(2):
    with (build / 'compile.log').open('w') as f:
        subprocess.run([latex, '-interaction=nonstopmode', '-halt-on-error', 'labels.tex'],
                       cwd=build, stdout=f, stderr=subprocess.STDOUT, check=True)
assert 'Overfull' not in (build / 'labels.log').read_text()
with pdfplumber.open(build / 'labels.pdf') as p:
    assert all(0 <= c['x0'] <= c['x1'] <= width and 0 <= c['top'] <= c['bottom'] <= height
               for c in p.pages[0].chars)
    used_fonts = sorted({c['fontname'].split('+')[-1] for c in p.pages[0].chars})
    assert all(name.startswith('LM') for name in used_fonts)
graphics = PdfReader(base).pages[0]
graphics.merge_page(PdfReader(build / 'labels.pdf').pages[0])
final = PdfWriter()
final.add_page(graphics)
with out.open('wb') as f:
    final.write(f)

# Removing text is the only operation that alters the original instruction list.
assert [item for item in operations if item[1] in (b'm', b'l', b'c', b'v', b'y', b're', b'Do')]
assert [item for item in operations if item[1] in (b'm', b'l', b'c', b'v', b'y', b're', b'Do')] == [
    item for item in kept if item[1] in (b'm', b'l', b'c', b'v', b'y', b're', b'Do')]
record = dict(source_pdf_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              original_nontext_instructions_sha256=original_vector_hash,
              all_original_drawing_paths_preserved=True,
              text_blocks_replaced=removed_blocks, uniform_scale=scale,
              bottom_translation_bp=bottom_pad, final_width_bp=width,
              final_height_bp=height, font_family='Latin Modern', used_fonts=used_fonts,
              tick_size_pt=9, axis_label_size_pt=10, legend_size_pt=8.5,
              text_bounds_check_passed=True, labels=labels)
(root / 'provenance/isr_typography_verification.json').write_text(json.dumps(record, indent=2)+'\n')
poppler = shutil.which('pdftoppm') or '/opt/homebrew/bin/pdftoppm'
subprocess.run([poppler, '-singlefile', '-scale-to', '1500', '-png', str(out),
                str(out.with_suffix(''))], check=True)
print(out)
