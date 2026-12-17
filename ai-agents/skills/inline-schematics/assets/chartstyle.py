"""GNOME-inspired colors for Matplotlib charts. Call use() before creating axes."""

import matplotlib as mpl
from matplotlib.colors import to_hex, to_rgb

# GNOME HIG: https://developer.gnome.org/hig/reference/palette.html
# Adapted with Adwaita red and teal:
# https://gnome.pages.gitlab.gnome.org/libadwaita/doc/main/css-variables.html#accent-colors
# Blue, gold/orange, green, purple, red, teal, gray. Use a softer gold on
# dark and Orange 4 on white: even Yellow 5 is only 2.16:1 on white.
DARK = ("#5cabff", "#facc2c", "#57e389", "#dc8add", "#f66151", "#38b5bb", "#deddda")
# Green 5 at 95% intensity and the midpoint of Purple 2 and 3.
LIGHT = ("#3584e4", "#e66100", "#249a64", "#a951bc", "#e62d42", "#2190a4", "#77767b")


def use(theme="dark"):
    """Set Matplotlib defaults and return seven (primary, comparison) color pairs."""
    if theme == "dark":
        colors, background, fade = DARK, "#16181c", 0.20
        ink, grid = "#f6f7fa", "#34373d"
    elif theme == "light":
        # A smaller fade keeps the brighter comparison lines above 3:1 on white.
        colors, background, fade = LIGHT, "#ffffff", 0.10
        ink, grid = "#16181c", "#e8e8e8"
    else:
        raise ValueError("theme must be 'dark' or 'light'")

    mpl.rcParams.update(
        {
            "figure.facecolor": background,
            "axes.facecolor": background,
            "savefig.facecolor": background,
            "axes.prop_cycle": mpl.cycler(color=colors),
            "font.size": 13,
            "text.color": ink,
            "axes.labelcolor": ink,
            "axes.edgecolor": grid,
            "xtick.color": ink,
            "ytick.color": ink,
            "grid.color": grid,
            "legend.frameon": False,
            "lines.linewidth": 2.2,
        }
    )

    # Preblend so crossings and grid lines don't change the comparison color.
    def faded(color):
        channels = zip(to_rgb(color), to_rgb(background))
        return to_hex([(1 - fade) * ink + fade * paper for ink, paper in channels])

    return tuple((color, faded(color)) for color in colors)
