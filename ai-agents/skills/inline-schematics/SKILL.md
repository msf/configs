---
name: inline-schematics
description: >-
  Draw technical diagrams and show them directly in the chat. Use when someone asks
  “can you draw me a picture?”, “how do these pieces fit together?”, “show me where
  the write goes”, “what would those look like side by side?”, or says “I'm still
  not picturing it”. Also use for explicit requests for a schematic, flowchart,
  architecture diagram, or Kitty graphics. Also use to chart or plot data in the
  chat (bars, sparklines, line plots, heatmaps), as text or as an image. Honor
  requests for Mermaid, ASCII, or text only.
---

# Inline schematics

**Decide what the picture needs to explain.** For “where does the write fail?”, follow one write and highlight the component that returns the error. For “what changes between these two designs?”, draw the paths side by side and line up the parts they share. Check each connection against the source. If one path is only a proposal, label it “proposed”.

**Make it readable at chat width.** Start with a canvas about 1080 px wide, a dark navy background and light labels at 24–30 px. Use one accent color for the part you're explaining. Label arrows when their meaning could be unclear: “sends the write” and “returns EIO” tell different stories. If the text won’t fit, split the picture rather than shrinking the labels.

**Render locally.** Copy `assets/example.py` to a fresh temporary directory. Adapt the layout and labels, then run `uv run --quiet --with pillow python example.py diagram.png` there. Keep the image out of the working tree unless the reader asks to save it with the project. Don't upload the diagram to a rendering service.

**Show the picture in the chat.** Read the finished PNG with the image viewer. In Pi, reading the PNG file displays it inline. Check that every label fits and each arrow points to the right component. If you fix anything, read the new image. Answer the reader's question in a sentence below it. If the chat can't display images, give the absolute path and a `kitten icat` command instead. Don't send terminal escape codes through captured shell output.

## Charting data

Chart real numbers. If you use sample data, label it as sample data in the title.

**Text charts** are instant, copyable, and need no image. Use `assets/textcharts.py` (standard library only; run it for a demo, or import it). Paste its output into a code fence: outside a monospace block the columns break.

- `hbar`: comparisons. Bars have 1/8-cell resolution, with the value beside each bar. This is the best text chart.
- `spark`: trends in one line. Each line is scaled to its own min–max, so print that range next to it.
- `braille`: the shape of a time series (dips, steps, periodicity). Noisy data turns into scribble, and you can't read exact values.
- `heatmap`: small grids such as block size × queue depth. Use the log scale for long-tailed values and keep the printed numbers: there are only five shade levels.

Vertical histograms take many rows for little information; use `hbar` instead.

**Image charts** are for dense series, CDFs and percentiles (mark p99.9), log axes, or values the reader must measure. Copy `assets/chartstyle.py` next to the temporary plotting script. Call `chartstyle.use()` before creating axes for a dark PNG, or `chartstyle.use("light")` for white. Keep the theme’s high-contrast text for ticks, labels and legends. Use one color when all bars belong to one series.

Give each system one of the seven GNOME-inspired colors. Keep the mapping across panels, even when sorting or filtering. For two versions of five systems, use five colors, not ten:

```python
import matplotlib.pyplot as plt
import chartstyle

pairs = chartstyle.use()
fig, ax = plt.subplots()
for i, (name, current, previous) in enumerate(systems):
    primary, faded = pairs[i]
    ax.plot(x, current, color=primary, label=name)
    ax.plot(x, previous, color=faded, linestyle="--")
ax.legend(title="Current: solid   Previous: dashed")
fig.savefig("chart.png", bbox_inches="tight")
```

Label the systems at the line ends or in a legend. Explain solid vs dashed once. For paired bars, use the same pairs side by side and hatch the second bar. Split more than seven systems into panels rather than cycling back to blue. For heatmaps, use a sequential scale instead.

Run `uv run --quiet --with matplotlib python chart.py`, then show the PNG as described above. Save each revision under a new filename so the reader can compare versions.
