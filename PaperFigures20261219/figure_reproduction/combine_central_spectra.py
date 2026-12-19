"""Combine the saved central-rapidity panels without altering plot contents.

Run with Python, pypdf, Pillow and Poppler installed. The original PDFs are
the numerical artwork inputs. No simulation or statistical analysis is run.
"""
from pathlib import Path
import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile

from PIL import Image, ImageChops
from pypdf import PdfReader, PdfWriter, Transformation
from pypdf.generic import RectangleObject


def combine(destination):
    folder = Path(__file__).resolve().parent
    sources = [folder / ('jet_spectra_' + name + '.pdf')
               for name in ('polarized', 'unpolarized')]
    left, right, height, gap = 14, 236, 252, 8
    width = right - left
    writer = PdfWriter()
    page = writer.add_blank_page(width=2 * width + gap, height=height)
    for column, source in enumerate(sources):
        original = PdfReader(source).pages[0]
        assert abs(float(original.mediabox.height) - height) < 0.01
        original.cropbox = RectangleObject((left, 0, right, height))
        original.trimbox = RectangleObject((left, 0, right, height))
        page.merge_transformed_page(original, Transformation().translate(
            tx=column * (width + gap) - left, ty=0), expand=False)
    writer.add_metadata({'/Title': 'Central polarized and unpolarized inclusive-jet spectra',
                         '/Subject': 'Unmodified vector panels from the saved manuscript figures'})
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('wb') as stream:
        writer.write(stream)

    renderer = shutil.which('pdftoppm') or '/opt/homebrew/bin/pdftoppm'
    with tempfile.TemporaryDirectory(prefix='central_spectra_') as temporary:
        temporary = Path(temporary)
        images = []
        for i, pdf in enumerate([*sources, destination]):
            prefix = temporary / str(i)
            subprocess.run([renderer, '-r', '144', '-png', '-singlefile',
                            str(pdf), str(prefix)], check=True)
            images.append(Image.open(prefix.with_suffix('.png')).convert('RGB'))
        checks = []
        for column in range(2):
            expected = images[column].crop((2 * left, 0, 2 * right, 2 * height))
            x = 2 * column * (width + gap)
            actual = images[2].crop((x, 0, x + 2 * width, 2 * height))
            identical = ImageChops.difference(expected, actual).getbbox() is None
            assert identical, 'Vector-panel raster verification failed'
            checks.append(identical)
    report = {
        'method': 'Exact vector clipping and translation of the two central panels',
        'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        'crop_box_points': [left, 0, right, height],
        'panel_rasters_pixel_identical_at_144_dpi': checks,
        'numerical_values_errors_binning_and_ranges_unchanged': True,
        'new_simulation_or_analysis': False,
        'output_sha256': hashlib.sha256(destination.read_bytes()).hexdigest(),
    }
    (folder / 'central_spectra_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent.parent
                        / 'Jet Asymmetry/jet_spectra_central.pdf')
    combine(parser.parse_args().output)
