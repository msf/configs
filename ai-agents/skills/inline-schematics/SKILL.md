---
name: inline-schematics
description: >-
  Draw technical diagrams and show them directly in the chat. Use when someone asks
  “can you draw me a picture?”, “how do these pieces fit together?”, “show me where
  the write goes”, “what would those look like side by side?”, or says “I'm still
  not picturing it”. Also use for explicit requests for a schematic, flowchart,
  architecture diagram, or Kitty graphics. Honor requests for Mermaid, ASCII, or
  text only.
---

# Inline schematics

**Decide what the picture needs to explain.** For “where does the write fail?”, follow one write and highlight the component that returns the error. For “what changes between these two designs?”, draw the paths side by side and line up the parts they share. Check each connection against the source. If one path is only a proposal, label it “proposed”.

**Make it readable at chat width.** Start with a canvas about 1080 px wide, a dark navy background and light labels at 24–30 px. Use one accent color for the part you're explaining. Label arrows when their meaning could be unclear: “sends the write” and “returns EIO” tell different stories. If the text won’t fit, split the picture rather than shrinking the labels.

**Render locally.** Copy `assets/example.py` to a fresh temporary directory. Adapt the layout and labels, then run `uv run --quiet --with pillow python example.py diagram.png` there. Keep the image out of the working tree unless the reader asks to save it with the project. Don't upload the diagram to a rendering service.

**Show the picture in the chat.** Read the finished PNG with the image viewer. In Pi, reading the PNG file displays it inline. Check that every label fits and each arrow points to the right component. If you fix anything, read the new image. Answer the reader's question in a sentence below it. If the chat can't display images, give the absolute path and a `kitten icat` command instead. Don't send terminal escape codes through captured shell output.
