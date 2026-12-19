"""Match Figure 10 to the exact Born and shower colors in Figures 8 and 9."""
from pathlib import Path
import hashlib
import json
from pypdf import PdfReader, PdfWriter
from pypdf.generic import ContentStream, FloatObject, NameObject

root = Path(__file__).resolve().parent
source = root / 'provenance/dijet_asymmetry_original.pdf'
destination = root / 'figures/dijet_asymmetry.pdf'
reader = PdfReader(source)
page = reader.pages[0]
before = page.get_contents().operations
# These RGB values are read directly from the accepted Figures 8 and 9 PDFs.
mapping = {(0.12156, 0.46666, 0.70588): (0., 0.44705, 0.69803),
           (1., 0.49803, 0.0549): (0.83529, 0.36862, 0.)}
after = []
replacements = 0
for operands, operator in before:
    key = tuple(map(float, operands)) if operator in (b'RG', b'rg') else None
    if key in mapping:
        operands = [FloatObject(value) for value in mapping[key]]
        replacements += 1
    after.append((operands, operator))
assert replacements == 29
assert [(v, op) for v, op in before if op not in (b'RG', b'rg')] == [
       (v, op) for v, op in after if op not in (b'RG', b'rg')]
stream = ContentStream(None, reader)
stream.operations = after
page[NameObject('/Contents')] = stream
writer = PdfWriter()
writer.add_page(page)
with destination.open('wb') as f:
    writer.write(f)
record = dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
              color_instructions_changed=replacements,
              all_noncolor_instructions_unchanged=True,
              born_rgb=mapping[(0.12156, 0.46666, 0.70588)],
              shower_rgb=mapping[(1., 0.49803, 0.0549)],
              reference='Exact stroke and fill values in accepted Figures 8 and 9')
(root / 'provenance/dijet_palette_verification.json').write_text(json.dumps(record, indent=2)+'\n')
print(destination)
