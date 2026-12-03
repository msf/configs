"""Copy and adapt this two-input layout. Pass the output PNG path as argv[1]."""
import sys
from PIL import Image, ImageDraw, ImageFont

canvas = Image.new("RGB", (1080, 488), "#101925")
draw = ImageDraw.Draw(canvas)


def font(size, bold=False):
    for family in ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
                   "Arial Bold.ttf" if bold else "Arial.ttf"):
        try:
            return ImageFont.truetype(family, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def card(x, y, width, heading, detail, fill):
    draw.rounded_rectangle((x, y, x + width, y + 88), 12, fill=fill)
    draw.text((x + 20, y + 12), heading, font=font(26, True), fill="#ffffff")
    draw.text((x + 20, y + 51), detail, font=font(23), fill="#e0e9f4")


def arrow_down(x, top, tip):
    color = "#9db1c9"
    draw.line((x, top, x, tip - 8), fill=color, width=3)
    draw.polygon([(x - 7, tip - 11), (x + 7, tip - 11), (x, tip)], fill=color)


draw.text((36, 18), "Who puts the diagram in the chat?", font=font(40, True), fill="white")
card(36, 92, 485, "New schematic", "Draw boxes, labels and arrows locally.", "#184250")
card(559, 92, 485, "Existing image", "Use the PNG the reader supplied.", "#293347")
arrow_down(278, 180, 228)
arrow_down(801, 180, 228)
card(36, 228, 1008, "Image reader", "Open the PNG as an image attachment, not a text file.", "#75402f")
arrow_down(540, 316, 362)
card(36, 362, 1008, "Conversation", "The picture appears inline, next to the explanation.", "#233950")
canvas.save(sys.argv[1], format="PNG")
