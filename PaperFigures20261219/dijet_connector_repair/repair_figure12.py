"""Remove only the artificial baseline connectors in the saved vector figure.

This repairs the original artwork rather than rerunning a simulation or
recomputing a statistical estimator. It is the vector equivalent of drawing
the nine Matplotlib stair curves with baseline=None.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from pypdf import PdfReader, PdfWriter


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "original_figure12.pdf"
OUTPUT = ROOT / "dijet_asymmetry.pdf"
SUMMARY = ROOT / "dijet_summary.npz"
EXPECTED_INPUT = "6ecffb6b546b8d8f7f23d2e1d1c3e3d6a177a25d85a4c1635a945626d1b6566d"
EXPECTED_SUMMARY = "952272becd8a0d8dfcc668aca669c25e871e1ea912e4537892e7b41a17d02fdc"
BLUE = [0.12156, 0.46666, 0.70588]
ORANGE = [1.0, 0.49803, 0.0549]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stair_paths(operations):
    """Identify long, unfilled blue or orange staircase strokes only."""
    color = None
    path = []
    found = []
    for index, (operands, operator) in enumerate(operations):
        if operator == b"RG":
            color = list(map(float, operands))
        if operator == b"m":
            path = [(index, list(map(float, operands)), operator)]
        elif operator == b"l":
            path.append((index, list(map(float, operands)), operator))
        elif operator in (b"c", b"v", b"y", b"re", b"h"):
            path = []
        elif operator in (b"S", b"s", b"f", b"f*", b"B", b"B*", b"b", b"b*", b"n"):
            if operator == b"S" and color in (BLUE, ORANGE) and len(path) >= 12:
                found.append((color, path))
            path = []
    return found


def affine_residual(data, coordinate):
    """Check that the actual vector vertices represent the saved numbers."""
    design = np.column_stack((np.asarray(data, float), np.ones(len(data))))
    fit, *_ = np.linalg.lstsq(design, coordinate, rcond=None)
    residual = float(np.max(np.abs(design @ fit - coordinate)))
    assert fit[0] > 0, fit
    assert residual < .002, residual
    return residual


def main():
    assert sha(INPUT) == EXPECTED_INPUT, "Unexpected original artwork"
    assert sha(SUMMARY) == EXPECTED_SUMMARY, "Numerical input changed"
    with np.load(SUMMARY, allow_pickle=False) as archive:
        data = {key: archive[key].copy() for key in archive.files}

    reader = PdfReader(INPUT)
    assert len(reader.pages) == 1
    original_text = reader.pages[0].extract_text()
    writer = PdfWriter(clone_from=reader)
    page = writer.pages[0]
    stream = page.get_contents()
    original = list(stream.operations)
    paths = stair_paths(original)
    assert len(paths) == 9, len(paths)
    specification = [(t, key) for t in range(3) for key in ("lo_all", "ps_all")]
    specification += [(t, "ratio") for t in range(3)]

    modified = {}
    removed = set()
    audits = []
    for (color, path), (topology, key) in zip(paths, specification):
        bins = 7 if topology < 2 else 6
        assert len(path) == 2 * bins + 2
        vertices = np.asarray([entry[1] for entry in path])
        assert vertices[0, 0] == vertices[1, 0]
        assert vertices[-1, 0] == vertices[-2, 0]
        assert vertices[0, 1] == vertices[-1, 1]
        assert color == (BLUE if key == "lo_all" else ORANGE)
        # Every interior pair is the unchanged horizontal segment of a bin.
        for index in range(bins):
            left, right = vertices[1 + 2 * index:3 + 2 * index]
            assert left[1] == right[1] and left[0] < right[0]
        xpoints = np.r_[vertices[1:-1:2, 0], vertices[-2, 0]]
        ypoints = vertices[1:-1:2, 1]
        x_error = affine_residual(data["mass_edges"][:bins + 1], xpoints)
        y_error = affine_residual(data[key][topology, :bins], ypoints)

        # Start at the first physical horizontal segment instead of baseline.
        first, second, last = path[0][0], path[1][0], path[-1][0]
        modified[first] = (original[second][0], b"m")
        removed.update((second, last))
        audits.append({
            "topology": topology,
            "series": key,
            "bins": bins,
            "removed_segments": 2,
            "maximum_mass_coordinate_residual_pdf_points": x_error,
            "maximum_value_coordinate_residual_pdf_points": y_error,
            "physical_vertices_unchanged": True,
        })

    expected = [modified.get(i, entry) for i, entry in enumerate(original) if i not in removed]
    stream.operations = expected
    page.replace_contents(stream)
    with OUTPUT.open("wb") as handle:
        writer.write(handle)

    # Read the actual output again. All other content operations, including
    # every uncertainty polygon and experimental point, must be identical.
    result = PdfReader(OUTPUT)
    actual = result.pages[0].get_contents().operations
    assert actual == expected
    fixed = stair_paths(actual)
    assert len(fixed) == 9
    for (_, before), (_, after) in zip(paths, fixed):
        assert [p[1] for p in before[1:-1]] == [p[1] for p in after]
    assert result.pages[0].mediabox == reader.pages[0].mediabox
    assert result.pages[0].extract_text() == original_text
    assert sha(SUMMARY) == EXPECTED_SUMMARY

    report = {
        "original_pdf_sha256": EXPECTED_INPUT,
        "numerical_summary_sha256": EXPECTED_SUMMARY,
        "output_pdf_sha256": sha(OUTPUT),
        "change": "Remove only two artificial baseline connector segments from each of nine staircase curves",
        "method": "Deterministic correction of saved PDF vector artwork, equivalent to baseline=None",
        "changed_path_start_operations": len(modified),
        "removed_line_operations": len(removed),
        "all_other_content_operations_identical": True,
        "uncertainty_bands_unchanged": True,
        "experimental_points_and_errors_unchanged": True,
        "all_physical_step_vertices_unchanged": True,
        "page_size_and_text_unchanged": True,
        "numerical_input_unchanged": True,
        "simulation_or_analysis_rerun": False,
        "curves": audits,
    }
    (ROOT / "reproduction_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
