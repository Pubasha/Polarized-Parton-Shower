#!/usr/bin/env python3
"""Check Figure 3 saved means and complete colored line/band geometry."""
from pathlib import Path
import json

import numpy as np
from pypdf import PdfReader
from pypdf.generic import ContentStream

HERE = Path(__file__).resolve().parent
RADII = (0.8, 0.6, 0.2)
PANELS = (("u", "sigma"), ("g", "sigma"), ("u", "gluon"), ("g", "gluon"))


def complete_colored_paths(path):
    """Include short error-bar strokes and curved point markers with transforms."""
    reader = PdfReader(path)
    state = {"stroke": None, "fill": None, "ctm": np.eye(3)}
    stack, commands, points, result = [], [], [], []
    for args, op in ContentStream(reader.pages[0].get_contents(), reader).operations:
        if op == b"q":
            stack.append(state.copy())
        elif op == b"Q":
            state = stack.pop()
        elif op == b"cm":
            a, b, c, d, e, f = map(float, args)
            state["ctm"] = state["ctm"] @ np.array([[a, c, e], [b, d, f], [0, 0, 1]])
        elif op in (b"RG", b"rg"):
            state["stroke" if op == b"RG" else "fill"] = tuple(map(float, args))
        elif op in (b"G", b"g"):
            state["stroke" if op == b"G" else "fill"] = (float(args[0]),) * 3
        elif op in (b"m", b"l", b"c", b"v", b"y"):
            commands.append(op.decode())
            raw = np.array(args, dtype=float).reshape(-1, 2)
            for x, y in raw:
                points.append((state["ctm"] @ [x, y, 1])[:2])
        elif op == b"h":
            commands.append("h")
        elif op in (b"S", b"s", b"B", b"B*", b"b", b"b*", b"f", b"f*"):
            color = state["fill"] if op in (b"f", b"f*") else state["stroke"]
            if points and color is not None and max(color) - min(color) > 0.1:
                result.append({"kind": op.decode(), "color": color,
                               "commands": commands.copy(), "xy": np.array(points)})
            commands, points = [], []
        elif op == b"n":
            commands, points = [], []
    return result


def paths_from_pdf(path):
    reader = PdfReader(path)
    state = {"color": None, "dash": None, "width": None}
    stack, points, result = [], [], []
    for args, op in ContentStream(reader.pages[0].get_contents(), reader).operations:
        if op == b"q":
            stack.append(state.copy())
        elif op == b"Q":
            state = stack.pop()
        elif op == b"RG":
            state["color"] = tuple(float(x) for x in args)
        elif op == b"w":
            state["width"] = float(args[0])
        elif op == b"d":
            state["dash"] = [float(x) for x in args[0]]
        elif op == b"m":
            points = [tuple(float(x) for x in args)]
        elif op == b"l":
            points.append(tuple(float(x) for x in args))
        elif op in (b"S", b"f", b"f*"):
            color = state["color"]
            if len(points) > 10 and color is not None and max(color) - min(color) > 0.1:
                result.append({"kind": op.decode(), "state": state.copy(), "xy": np.array(points)})
            points = []
    return result


def symlog(y):
    y = np.asarray(y)
    return np.where(abs(y) <= 0.025, y * 0.8 / 0.9,
                    np.sign(y) * 0.025 * (0.8 / 0.9 + np.log10(abs(y) / 0.025)))


def main():
    original = paths_from_pdf(HERE / "original_figure3.pdf")
    regenerated = paths_from_pdf(HERE / "fsr_helicity_polarized.pdf")
    stairs = [p for p in original if p["kind"] == "S" and not p["state"]["dash"]]
    assert len(stairs) == 12
    checks = []
    with np.load(HERE / "fsr_plot_inputs.npz") as data:
        for panel, (initial, component) in enumerate(PANELS):
            transformed_y, pdf_y = [], []
            for radial, radius in enumerate(RADII):
                key = f"{initial}_{component}_R{radius:.1f}"
                values = data[key + "_mean"]
                xy = stairs[3 * panel + radial]["xy"]
                assert len(xy) == 2 * len(values) + 2
                transformed_y.extend(symlog(values) if component == "sigma" else np.log10(values))
                pdf_y.extend(xy[1:-1:2, 1])
            fit = np.polyfit(transformed_y, pdf_y, 1)
            residual = np.max(abs(np.polyval(fit, transformed_y) - pdf_y))
            assert residual < 0.002, (initial, component, residual)
            checks.append({"initial": initial, "component": component,
                           "maximum_original_mean_path_residual_pt": float(residual),
                           "conclusion": "All three original marginal series match archived values"})
    assert len(original) == len(regenerated)
    differences = []
    for old, new in zip(original, regenerated):
        assert old["kind"] == new["kind"]
        assert old["state"]["color"] == new["state"]["color"]
        assert old["xy"].shape == new["xy"].shape
        difference = float(np.max(abs(old["xy"] - new["xy"])))
        differences.append(difference)
    assert max(differences) < 0.01
    complete_original = complete_colored_paths(HERE / "original_figure3.pdf")
    complete_new = complete_colored_paths(HERE / "fsr_helicity_polarized.pdf")
    assert len(complete_original) == len(complete_new)
    complete_differences = []
    for old, new in zip(complete_original, complete_new):
        assert old["kind"] == new["kind"]
        assert old["color"] == new["color"]
        assert old["commands"] == new["commands"]
        assert old["xy"].shape == new["xy"].shape
        complete_differences.append(float(np.max(abs(old["xy"] - new["xy"]))))
    assert max(complete_differences) < 0.01
    result = {"original_pdf_checks": checks, "number_of_colored_paths": len(original),
              "maximum_regenerated_vs_original_path_difference_pt": max(differences),
              "all_path_differences_pt": differences,
              "all_colored_graphics_including_weighted_points_and_error_bars": {
                  "path_count": len(complete_original),
                  "maximum_path_difference_pt": max(complete_differences),
                  "all_paint_types_colors_and_path_commands_identical": True,
              },
              "note": "Paths include marginal central values, uncertainty polygons, analytic curves, weighted markers and error bars. PDF coordinates are rounded during PGF output. All numerical arrays remain unchanged."}
    (HERE / "original_pdf_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
