"""Draw the rescue-pass decision diagram in METHODOLOGY.md (Figure 3), in the style of Figure 1.

Writes rescue_decision.svg and rescue_decision_dark.svg next to this script. The counts are copied from
METHODOLOGY.md (section 3.2). Figure 2 stays a mermaid diagram in the doc.
Run from anywhere: python3 -I docs/figures/draw_diagrams.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent

# Same tokens as Figure 1 (docs/validation/scripts/plot_core_share_by_route.py); "accent" marks admission.
THEMES = {
    "light": dict(surface="#ffffff", ink="#191919", ink2="#666666", box="#f4f4f4", line="#c2c2c2",
                  arrow="#8a8a8a", accent="#257de0", accent_fill="#e6f0fc"),
    "dark": dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", box="#262626", line="#474747",
                 arrow="#7a7a7a", accent="#338ced", accent_fill="#16283d"),
}
BOX_H = 0.62


class Canvas:
    def __init__(self, theme, width, height):
        self.t = THEMES[theme]
        plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "path"})
        self.fig = plt.figure(figsize=(width, height), facecolor=self.t["surface"])
        self.ax = self.fig.add_axes([0, 0, 1, 1], facecolor=self.t["surface"])
        self.ax.set_xlim(0, width)
        self.ax.set_ylim(0, height)
        self.ax.set_axis_off()
        self.boxes = {}

    def box(self, key, x, y, w, text, kind="plain", h=BOX_H):
        """A rounded box centred on (x, y). kind: plain, accent (admitted, corpus) or muted (excluded)."""
        t = self.t
        face, edge, colour, weight = t["box"], t["line"], t["ink"], "normal"
        if kind == "accent":
            face, edge, weight = t["accent_fill"], t["accent"], "bold"
        elif kind == "muted":
            face, colour = t["surface"], t["ink2"]
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.09",
                                         facecolor=face, edgecolor=edge, linewidth=1.1, zorder=2))
        self.ax.text(x, y, text, ha="center", va="center", fontsize=9.5, color=colour, fontweight=weight,
                     linespacing=1.35, zorder=3)
        self.boxes[key] = (x, y, w, h)

    def anchor(self, key, side):
        x, y, w, h = self.boxes[key]
        return {"top": (x, y + h / 2), "bottom": (x, y - h / 2), "left": (x - w / 2, y), "right": (x + w / 2, y)}[side]

    def arrow(self, a, a_side, b, b_side, label=None, label_at=0.5, dx=0.0, dy=0.0, ha="center"):
        p, q = self.anchor(a, a_side), self.anchor(b, b_side)
        self.ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=5,head_width=3", mutation_scale=1,
                                          color=self.t["arrow"], linewidth=1.1, shrinkA=0, shrinkB=1.5, zorder=1))
        if label:
            lx, ly = p[0] + (q[0] - p[0]) * label_at + dx, p[1] + (q[1] - p[1]) * label_at + dy
            self.ax.text(lx, ly, label, ha=ha, va="center", fontsize=8.5, color=self.t["ink2"], linespacing=1.3,
                         zorder=4, bbox=dict(facecolor=self.t["surface"], edgecolor="none", pad=1.5))

    def route(self, points, label=None, segment=-1, dx=0.0, dy=0.0, ha="center"):
        """Right-angled connector through the given points, arrowhead on the last segment. The label sits on the
        middle of the chosen segment, on a surface-coloured patch so the line does not run through the text."""
        t = self.t
        xs, ys = zip(*points)
        if len(points) > 2:
            self.ax.plot(xs[:-1], ys[:-1], color=t["arrow"], linewidth=1.1, solid_capstyle="butt", zorder=1)
        self.ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>,head_length=5,head_width=3",
                                          mutation_scale=1, color=t["arrow"], linewidth=1.1, shrinkA=0, shrinkB=1.5,
                                          zorder=1))
        if label:
            (x1, y1), (x2, y2) = points[segment - 1] if segment != -1 else points[-2], points[segment]
            self.ax.text((x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy, label, ha=ha, va="center", fontsize=8.5,
                         color=t["ink2"], linespacing=1.3, zorder=4,
                         bbox=dict(facecolor=t["surface"], edgecolor="none", pad=1.5))

    def save(self, path):
        self.fig.savefig(path, facecolor=self.t["surface"])
        plt.close(self.fig)


def split(c, parent, children):
    """Connect a parent to children below it through a horizontal bus, one label per child branch."""
    px, py = c.anchor(parent, "bottom")
    bus = py - 0.2
    for child, label in children:
        cx, cy = c.anchor(child, "top")
        c.route([(px, py), (px, bus), (cx, bus), (cx, cy)] if cx != px else [(px, py), (cx, cy)], label,
                segment=-1, dy=-0.02)


def rescue_decision(theme, path):
    c = Canvas(theme, 8.6, 4.9)
    r1, r2, r3, r4 = 4.45, 3.1, 1.75, 0.4
    c.box("pool", 4.3, r1, 3.4, "Pool: 70,191 excluded papers with an abstract")
    c.box("adm1", 1.4, r2, 1.7, "Admitted\n2,071", kind="accent")
    c.box("band", 4.3, r2, 1.9, "Uncertain band\n13,698")
    c.box("drop", 7.2, r2, 1.7, "Dropped\n54,422", kind="muted")
    c.box("lab", 2.85, r3, 1.9, "Labelled by Eikos\n6,597")
    c.box("nolab", 5.75, r3, 1.9, "Excluded, no label\n7,101", kind="muted")
    c.box("adm2", 1.4, r4, 1.7, "Admitted\n1,819", kind="accent")
    c.box("out2", 4.3, r4, 1.7, "Excluded\n4,778", kind="muted")
    split(c, "pool", [("adm1", "classifier ≥ 0.71"), ("band", "0.04 to 0.71"), ("drop", "classifier < 0.04")])
    split(c, "band", [("lab", None), ("nolab", None)])
    split(c, "lab", [("adm2", "Eikos ≥ 0.50"), ("out2", "Eikos < 0.50")])
    c.save(path)


def main():
    for theme, suffix in (("light", ""), ("dark", "_dark")):
        rescue_decision(theme, OUT / f"rescue_decision{suffix}.svg")
    print("wrote rescue_decision.svg, rescue_decision_dark.svg")


if __name__ == "__main__":
    main()
