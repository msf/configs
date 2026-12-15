"""Text charts for monospace chat output. Import the functions or run for a demo.

Every function returns a list of lines; print them inside a code fence.
Standard library only.
"""
import math

EIGHTH_BLOCKS = " ▏▎▍▌▋▊▉█"
SPARK_LEVELS = "▁▂▃▄▅▆▇█"
SHADES = " ░▒▓█"
# Braille cell: 2 dot columns × 4 dot rows; bit for (row, column).
BRAILLE_BITS = ((0x01, 0x08), (0x02, 0x10), (0x04, 0x20), (0x40, 0x80))


def hbar(rows, width=40, unit=""):
    """Horizontal bars with 1/8-cell resolution. rows: [(label, value >= 0)]."""
    peak = max(value for _, value in rows) or 1
    label_width = max(len(label) for label, _ in rows)
    lines = []
    for label, value in rows:
        cells = value / peak * width
        full, eighths = int(cells), int((cells - int(cells)) * 8)
        bar = "█" * full + (EIGHTH_BLOCKS[eighths] if eighths else "")
        lines.append(f"{label:>{label_width}} │{bar:<{width}} {value:g}{unit}")
    return lines


def spark(values):
    """One-line sparkline scaled to its own min..max; print the range beside it."""
    low, high = min(values), max(values)
    span = (high - low) or 1
    return "".join(SPARK_LEVELS[int((v - low) / span * 7.999)] for v in values)


def braille(values, width=60, height=12):
    """Line plot on a braille dot grid (width*2 × height*4 dots), y-axis labelled."""
    assert len(values) >= 2, "a line plot needs at least two points"
    dots_x, dots_y = width * 2, height * 4
    low, high = min(values), max(values)
    span = (high - low) or 1  # flat series: plot on the bottom row
    grid = [[0] * width for _ in range(height)]
    points = [(round(i / (len(values) - 1) * (dots_x - 1)),
               round((v - low) / span * (dots_y - 1))) for i, v in enumerate(values)]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for step in range(steps + 1):
            x = round(x0 + (x1 - x0) * step / steps)
            y = dots_y - 1 - round(y0 + (y1 - y0) * step / steps)
            grid[y // 4][x // 2] |= BRAILLE_BITS[y % 4][x % 2]
    lines = []
    for row_index, row in enumerate(grid):
        labelled = row_index in (0, height // 2, height - 1)
        axis = f"{high - (high - low) * row_index / (height - 1):8.1f}" if labelled else " " * 8
        lines.append(f"{axis} ┤" + "".join(chr(0x2800 + cell) for cell in row))
    lines.append(" " * 9 + "└" + "─" * width)
    return lines


def heatmap(matrix, row_labels, column_labels, log=True):
    """Shaded grid with the value printed in every cell. Use log for long tails."""
    scale = math.log if log else float
    if log:
        assert all(v > 0 for row in matrix for v in row), "log scale needs values > 0"
    scaled = [[scale(v) for v in row] for row in matrix]
    low = min(map(min, scaled))
    span = (max(map(max, scaled)) - low) or 1
    label_width = max(len(str(label)) for label in row_labels)
    value_width = max(len(f"{v:g}") for row in matrix for v in row)
    cell_width = value_width + 4  # " ░░ " before each value
    lines = [" " * label_width + "".join(f"{c:>{cell_width}}" for c in column_labels)]
    for label, row, scaled_row in zip(row_labels, matrix, scaled):
        cells = "".join(
            f" {SHADES[int((s - low) / span * 4.999)] * 2} {v:>{value_width}g}"
            for v, s in zip(row, scaled_row))
        lines.append(f"{label:>{label_width}}{cells}")
    return lines


if __name__ == "__main__":
    print("\n".join(hbar([("podman", 100), ("vm", 61.5), ("vm-old", 38)], unit="%")))
    wave = [20 + 6 * math.sin(i / 4) for i in range(48)]
    print(f"p99.9 {spark(wave)}  {min(wave):.0f}–{max(wave):.0f}ms")
    print("\n".join(braille([4000 + 1500 * math.sin(i / 9) for i in range(120)], height=8)))
    print("\n".join(heatmap([[1, 2, 6, 11], [3, 5, 14, 25], [6, 9, 26, 48]],
                            ["4k", "64k", "256k"], [1, 4, 64, 256])))
