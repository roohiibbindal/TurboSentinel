"""A small declarative diagram engine for TurboSentinel's architecture docs.

One specification (nodes, groups, edges) renders to three outputs:

* high-resolution PNG (matplotlib, 3600 px wide)   -> README / slides
* SVG (vector, editable in Figma / Inkscape)        -> design tools
* .drawio (mxGraph XML, editable in diagrams.net)   -> living documentation

Icons are vector glyphs drawn in code so every diagram shares one visual
language without depending on third-party logo files.

Coordinates are canvas pixels with the origin at the top-left (as in draw.io).
"""
from __future__ import annotations

import base64
import io
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

# ----------------------------------------------------------------- palette
CATEGORIES: dict[str, tuple[str, str]] = {   # name -> (accent, label)
    "data": ("#0f9d8a", "Data"),
    "database": ("#2b8a3e", "Database"),
    "ml": ("#1f6feb", "Machine learning"),
    "dl": ("#7c3aed", "Deep learning"),
    "backend": ("#3949ab", "Backend / API"),
    "frontend": ("#e8590c", "Frontend"),
    "mlops": ("#c2255c", "MLOps / CI-CD"),
    "monitoring": ("#d9480f", "Monitoring"),
    "external": ("#495057", "External / user"),
}
INK, MUTED, LINE, CANVAS = "#14213d", "#5c677d", "#c5cedb", "#fbfcfe"
FONT = "DejaVu Sans"
PX_TO_PT = 0.72  # canvas px -> matplotlib points at 100 px/inch


def tint(hex_color: str, amount: float) -> str:
    """Blend a colour toward white (amount=0 -> colour, 1 -> white)."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    r, g, b = (round(c + (255 - c) * amount) for c in (r, g, b))
    return f"#{r:02x}{g:02x}{b:02x}"


# ----------------------------------------------------------------- model
@dataclass
class Node:
    id: str
    x: float
    y: float
    title: str
    sub: str = ""
    cat: str = "ml"
    icon: str = "gear"
    w: float = 220
    h: float = 66
    badge: str = ""          # small corner label, e.g. "x2", "port 8000"

    @property
    def cx(self) -> float:
        return self.x + self.w / 2

    @property
    def cy(self) -> float:
        return self.y + self.h / 2

    def port(self, side: str) -> tuple[float, float]:
        s, _, frac = side.partition(":")
        f = float(frac) if frac else 0.5
        return {"r": (self.x + self.w, self.y + self.h * f), "l": (self.x, self.y + self.h * f),
                "t": (self.x + self.w * f, self.y), "b": (self.x + self.w * f, self.y + self.h)}[s]


@dataclass
class Group:
    id: str
    x: float
    y: float
    w: float
    h: float
    label: str
    cat: str = "external"
    dashed: bool = False
    label_right: bool = False


@dataclass
class Edge:
    src: str
    dst: str
    label: str = ""
    s: str = "r"             # source side (r/l/t/b[:fraction])
    d: str = "l"             # target side
    via: list[tuple[float, float]] = field(default_factory=list)
    dashed: bool = False
    color: str | None = None
    step: str = ""           # numbered badge for sequence-style flows
    label_pos: float = 0.5   # position along the longest segment


@dataclass
class Diagram:
    name: str
    title: str
    subtitle: str
    width: float = 1800
    height: float = 1000
    nodes: list[Node] = field(default_factory=list)
    groups: list[Group] = field(default_factory=list)
    edges: list[Edge] = field(default_factory=list)
    notes: list[tuple[float, float, str]] = field(default_factory=list)

    def node(self, nid: str) -> Node:
        for n in self.nodes:
            if n.id == nid:
                return n
        raise KeyError(nid)


# ----------------------------------------------------------------- routing
def route(e: Edge, a: Node, b: Node) -> list[tuple[float, float]]:
    p1, p2 = a.port(e.s), b.port(e.d)
    if e.via:
        return [p1, *e.via, p2]
    s, d = e.s[0], e.d[0]
    (x1, y1), (x2, y2) = p1, p2
    if s in "rl" and d in "rl":
        if abs(y1 - y2) < 1:
            return [p1, p2]
        mx = (x1 + x2) / 2
        return [p1, (mx, y1), (mx, y2), p2]
    if s in "tb" and d in "tb":
        if abs(x1 - x2) < 1:
            return [p1, p2]
        my = (y1 + y2) / 2
        return [p1, (x1, my), (x2, my), p2]
    if s in "rl" and d in "tb":
        return [p1, (x2, y1), p2]
    return [p1, (x1, y2), p2]


# ----------------------------------------------------------------- glyphs
def _poly(ax, pts, color, cx, cy, r, fill=True, lw=1.6, z=6):
    xy = [(cx + px * r, cy + py * r) for px, py in pts]
    ax.add_patch(Polygon(xy, closed=True, fc=color if fill else "none", ec=color, lw=lw, zorder=z,
                         joinstyle="round"))


def _line(ax, pts, color, cx, cy, r, lw=1.8, z=6):
    ax.plot([cx + p[0] * r for p in pts], [cy + p[1] * r for p in pts], color=color, lw=lw, zorder=z,
            solid_capstyle="round", solid_joinstyle="round")


def draw_glyph(ax, kind: str, cx: float, cy: float, r: float, c: str) -> None:
    """Draw a monochrome icon centred at (cx, cy) within radius r (y axis points down)."""
    z = 6
    if kind == "db":
        ax.add_patch(Rectangle((cx - .55 * r, cy - .45 * r), 1.1 * r, .9 * r, fc=c, ec="none", zorder=z))
        ax.add_patch(Ellipse((cx, cy + .45 * r), 1.1 * r, .42 * r, fc=c, ec="none", zorder=z))
        ax.add_patch(Ellipse((cx, cy - .45 * r), 1.1 * r, .42 * r, fc=tint(c, .45), ec=c, lw=1.4, zorder=z + 1))
        for dy in (-.05, .25):
            ax.add_patch(matplotlib.patches.Arc((cx, cy + dy * r), 1.1 * r, .42 * r, theta1=0, theta2=180,
                                                color="white", lw=1.2, zorder=z + 1))
    elif kind == "table":
        ax.add_patch(Rectangle((cx - .6 * r, cy - .5 * r), 1.2 * r, r, fc="white", ec=c, lw=1.6, zorder=z))
        ax.add_patch(Rectangle((cx - .6 * r, cy - .5 * r), 1.2 * r, .3 * r, fc=c, ec=c, lw=1.6, zorder=z))
        for dy in (.15, .5 - .15):
            _line(ax, [(-.6, dy), (.6, dy)], c, cx, cy, r, 1.0)
        _line(ax, [(0, -.2), (0, .5)], c, cx, cy, r, 1.0)
    elif kind == "gear":
        pts = []
        for i in range(16):
            ang = i * math.pi / 8
            rr = .62 if i % 2 == 0 else .45
            pts.append((rr * math.cos(ang), rr * math.sin(ang)))
        _poly(ax, pts, c, cx, cy, r)
        ax.add_patch(Circle((cx, cy), .2 * r, fc="white", ec="none", zorder=z + 1))
    elif kind == "nn":
        cols = [(-.55, [-.3, .3]), (0, [-.45, 0, .45]), (.55, [-.2, .2])]
        for (x0, ys0), (x1, ys1) in zip(cols, cols[1:], strict=False):
            for a in ys0:
                for b in ys1:
                    _line(ax, [(x0, a), (x1, b)], tint(c, .3), cx, cy, r, .9)
        for x0, ys in cols:
            for yv in ys:
                ax.add_patch(Circle((cx + x0 * r, cy + yv * r), .13 * r, fc=c, ec="white", lw=.8, zorder=z + 1))
    elif kind == "tree":
        _line(ax, [(0, -.45), (-.4, .05)], c, cx, cy, r)
        _line(ax, [(0, -.45), (.4, .05)], c, cx, cy, r)
        _line(ax, [(-.4, .05), (-.6, .5)], c, cx, cy, r)
        _line(ax, [(-.4, .05), (-.15, .5)], c, cx, cy, r)
        for px, py in [(0, -.45), (-.4, .05), (.4, .05), (-.6, .5), (-.15, .5)]:
            ax.add_patch(Circle((cx + px * r, cy + py * r), .14 * r, fc=c, ec="white", lw=.8, zorder=z + 1))
    elif kind == "api":
        _line(ax, [(-.25, -.4), (-.6, 0), (-.25, .4)], c, cx, cy, r, 2.2)
        _line(ax, [(.25, -.4), (.6, 0), (.25, .4)], c, cx, cy, r, 2.2)
        _line(ax, [(.12, -.5), (-.12, .5)], c, cx, cy, r, 2.0)
    elif kind == "browser":
        ax.add_patch(FancyBboxPatch((cx - .65 * r, cy - .5 * r), 1.3 * r, r, boxstyle="round,pad=0,rounding_size=2",
                                    fc="white", ec=c, lw=1.6, zorder=z))
        ax.add_patch(Rectangle((cx - .65 * r, cy - .5 * r), 1.3 * r, .25 * r, fc=c, ec="none", zorder=z))
        for i, h in enumerate((.25, .45, .35)):
            ax.add_patch(Rectangle((cx + (-.4 + .3 * i) * r, cy + (.4 - h) * r), .18 * r, h * r, fc=tint(c, .2),
                                   ec="none", zorder=z + 1))
    elif kind == "chart":
        for i, h in enumerate((.45, .75, .6, 1.0)):
            ax.add_patch(Rectangle((cx + (-.6 + .32 * i) * r, cy + (.5 - h) * r), .22 * r, h * r, fc=c,
                                   ec="none", zorder=z))
    elif kind == "container":
        for i in range(3):
            for j in range(2):
                ax.add_patch(Rectangle((cx + (-.55 + .38 * i) * r, cy + (-.35 + .38 * j) * r), .3 * r, .3 * r,
                                       fc=c if (i + j) % 2 == 0 else tint(c, .35), ec="white", lw=.6, zorder=z))
        _line(ax, [(-.7, .45), (.7, .45)], c, cx, cy, r, 1.6)
    elif kind == "branch":
        _line(ax, [(-.3, -.5), (-.3, .5)], c, cx, cy, r)
        _line(ax, [(-.3, .15), (.35, -.15), (.35, -.4)], c, cx, cy, r)
        for px, py in [(-.3, -.5), (-.3, .5), (.35, -.4)]:
            ax.add_patch(Circle((cx + px * r, cy + py * r), .14 * r, fc="white", ec=c, lw=1.6, zorder=z + 1))
    elif kind == "pulse":
        _line(ax, [(-.7, .05), (-.35, .05), (-.2, -.45), (0, .45), (.15, -.15), (.3, .05), (.7, .05)], c, cx, cy, r, 2)
    elif kind == "shield":
        _poly(ax, [(0, -.6), (.5, -.4), (.45, .15), (0, .6), (-.45, .15), (-.5, -.4)], c, cx, cy, r)
        _line(ax, [(-.2, 0), (-.03, .18), (.25, -.18)], "white", cx, cy, r, 1.8)
    elif kind == "key":
        ax.add_patch(Circle((cx - .3 * r, cy), .25 * r, fc="none", ec=c, lw=2, zorder=z))
        _line(ax, [(-.05, 0), (.6, 0)], c, cx, cy, r, 2)
        _line(ax, [(.45, 0), (.45, .25)], c, cx, cy, r, 2)
        _line(ax, [(.28, 0), (.28, .2)], c, cx, cy, r, 2)
    elif kind == "file":
        _poly(ax, [(-.45, -.55), (.2, -.55), (.45, -.3), (.45, .55), (-.45, .55)], c, cx, cy, r, fill=False)
        for dy in (-.1, .1, .3):
            _line(ax, [(-.25, dy), (.25, dy)], c, cx, cy, r, 1.2)
    elif kind == "cloud":
        for px, py, rr in [(-.3, .1, .3), (.05, -.1, .38), (.38, .12, .28)]:
            ax.add_patch(Circle((cx + px * r, cy + py * r), rr * r, fc=c, ec="none", zorder=z))
        ax.add_patch(Rectangle((cx - .3 * r, cy + .05 * r), .68 * r, .35 * r, fc=c, ec="none", zorder=z))
        _line(ax, [(0, -.05), (0, .3)], "white", cx, cy, r, 1.6)
        _line(ax, [(-.12, .17), (0, .3), (.12, .17)], "white", cx, cy, r, 1.6)
    elif kind == "user":
        ax.add_patch(Circle((cx, cy - .25 * r), .24 * r, fc=c, ec="none", zorder=z))
        ax.add_patch(Ellipse((cx, cy + .42 * r), .9 * r, .6 * r, fc=c, ec="none", zorder=z))
    elif kind == "clock":
        ax.add_patch(Circle((cx, cy), .55 * r, fc="none", ec=c, lw=1.8, zorder=z))
        _line(ax, [(0, 0), (0, -.35)], c, cx, cy, r, 1.8)
        _line(ax, [(0, 0), (.25, .12)], c, cx, cy, r, 1.8)
    elif kind == "check":
        _line(ax, [(-.45, 0), (-.12, .35), (.5, -.35)], c, cx, cy, r, 2.6)
    elif kind == "filter":
        _poly(ax, [(-.6, -.5), (.6, -.5), (.12, .05), (.12, .5), (-.12, .38), (-.12, .05)], c, cx, cy, r)
    elif kind == "tag":
        _poly(ax, [(-.55, -.5), (.05, -.5), (.6, .05), (.05, .6), (-.55, 0)], c, cx, cy, r)
        ax.add_patch(Circle((cx - .25 * r, cy - .2 * r), .1 * r, fc="white", ec="none", zorder=z + 1))
    elif kind == "bell":
        _poly(ax, [(-.45, .3), (-.35, -.15), (-.15, -.42), (.15, -.42), (.35, -.15), (.45, .3)], c, cx, cy, r)
        ax.add_patch(Circle((cx, cy + .42 * r), .1 * r, fc=c, ec="none", zorder=z))
    elif kind == "cube":
        top = [(0, -.55), (.5, -.3), (0, -.05), (-.5, -.3)]
        _poly(ax, top, tint(c, .35), cx, cy, r)
        _poly(ax, [(-.5, -.3), (0, -.05), (0, .55), (-.5, .3)], c, cx, cy, r)
        _poly(ax, [(.5, -.3), (0, -.05), (0, .55), (.5, .3)], tint(c, .15), cx, cy, r)
    elif kind == "layers":
        for i, dy in enumerate((.3, 0, -.3)):
            _poly(ax, [(0, dy - .25), (.55, dy), (0, dy + .25), (-.55, dy)], tint(c, .3 * (2 - i) / 2), cx, cy, r)
    elif kind == "beaker":
        _poly(ax, [(-.2, -.55), (.2, -.55), (.2, -.15), (.5, .5), (-.5, .5), (-.2, -.15)], c, cx, cy, r, fill=False)
        _poly(ax, [(-.37, .2), (.37, .2), (.5, .5), (-.5, .5)], c, cx, cy, r)
    elif kind == "bolt":
        _poly(ax, [(.1, -.6), (-.35, .08), (-.02, .08), (-.12, .6), (.35, -.08), (.02, -.08)], c, cx, cy, r)
    elif kind == "search":
        ax.add_patch(Circle((cx - .1 * r, cy - .1 * r), .35 * r, fc="none", ec=c, lw=2, zorder=z))
        _line(ax, [(.15, .15), (.5, .5)], c, cx, cy, r, 2.6)
    elif kind == "refresh":
        ax.add_patch(matplotlib.patches.Arc((cx, cy), 1.0 * r, 1.0 * r, theta1=40, theta2=330, color=c, lw=2.2,
                                            zorder=z))
        _poly(ax, [(.5, -.45), (.48, -.05), (.12, -.2)], c, cx, cy, r)
    elif kind == "wave":
        xs = [i / 20 * 1.3 - .65 for i in range(21)]
        _line(ax, [(x, .35 * math.sin(x * 7)) for x in xs], c, cx, cy, r, 2)
    elif kind == "sliders":
        for dy, kx in [(-.35, .2), (0, -.25), (.35, .1)]:
            _line(ax, [(-.55, dy), (.55, dy)], tint(c, .35), cx, cy, r, 1.6)
            ax.add_patch(Circle((cx + kx * r, cy + dy * r), .12 * r, fc=c, ec="white", lw=.8, zorder=z + 1))
    elif kind == "trophy":
        _poly(ax, [(-.4, -.5), (.4, -.5), (.3, -.05), (.1, .1), (.1, .3), (.3, .45), (-.3, .45), (-.1, .3),
                   (-.1, .1), (-.3, -.05)], c, cx, cy, r)
    elif kind == "split":
        _line(ax, [(-.6, 0), (-.1, 0)], c, cx, cy, r, 2)
        _line(ax, [(-.1, 0), (.5, -.4)], c, cx, cy, r, 2)
        _line(ax, [(-.1, 0), (.5, .4)], c, cx, cy, r, 2)
    elif kind == "lock":
        ax.add_patch(matplotlib.patches.Arc((cx, cy - .12 * r), .6 * r, .7 * r, theta1=180, theta2=360, color=c,
                                            lw=2, zorder=z))
        ax.add_patch(Rectangle((cx - .45 * r, cy - .1 * r), .9 * r, .65 * r, fc=c, ec="none", zorder=z))
    else:
        raise ValueError(f"unknown icon {kind!r}")


def icon_png_b64(kind: str, color: str, px: int = 96) -> str:
    """Render an icon on a tinted disc to a base64 PNG (embedded in .drawio files)."""
    fig = plt.figure(figsize=(1, 1), dpi=px)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-1, 1)
    ax.set_ylim(1, -1)
    ax.axis("off")
    ax.add_patch(Circle((0, 0), .98, fc=tint(color, .86), ec="none"))
    draw_glyph(ax, kind, 0, 0, .9, color)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode()


# ----------------------------------------------------------------- render (matplotlib)
def _txt(ax, x, y, s, size, color=INK, weight="normal", ha="left", va="center", z=8, style="normal",
         maxw: float | None = None):
    """Draw text; with ``maxw`` (canvas px) the font shrinks until the text fits."""
    t = ax.text(x, y, s, fontsize=size * PX_TO_PT, color=color, fontweight=weight, ha=ha, va=va, zorder=z,
                family=FONT, linespacing=1.25, fontstyle=style)
    if maxw is not None:
        fig = ax.figure
        r = fig.canvas.get_renderer()
        px_per_unit = fig.dpi / 100
        fs = size * PX_TO_PT
        while t.get_window_extent(r).width > maxw * px_per_unit and fs > size * PX_TO_PT * 0.7:
            fs *= 0.95
            t.set_fontsize(fs)
    return t


def _text_width(ax, s, size, weight="normal") -> float:
    t = ax.text(0, 0, s, fontsize=size * PX_TO_PT, fontweight=weight, family=FONT)
    w = t.get_window_extent(ax.figure.canvas.get_renderer()).width / (ax.figure.dpi / 100)
    t.remove()
    return w


def render_matplotlib(d: Diagram, png: Path, svg: Path | None = None, scale: float = 2.0) -> None:
    fig = plt.figure(figsize=(d.width / 100, d.height / 100), dpi=100 * scale)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, d.width)
    ax.set_ylim(d.height, 0)
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), d.width, d.height, fc=CANVAS, ec="none", zorder=0))

    # header
    ax.add_patch(Rectangle((0, 0), d.width, 6, fc="#0b2545", ec="none", zorder=1))
    _txt(ax, 40, 44, d.title, 26, "#0b2545", "bold")
    _txt(ax, 40, 78, d.subtitle, 14.5, MUTED)
    used = []
    for n in d.nodes:
        if n.cat not in used:
            used.append(n.cat)
    x = d.width - 40
    for cat in reversed(used):
        col, label = CATEGORIES[cat]
        wl = _text_width(ax, label, 11.5, "bold") + 30
        x -= wl
        ax.add_patch(FancyBboxPatch((x, 34), wl - 8, 24, boxstyle="round,pad=0,rounding_size=12",
                                    fc=tint(col, .88), ec=col, lw=1, zorder=2))
        _txt(ax, x + (wl - 8) / 2, 46, label, 11.5, col, "bold", ha="center")
    ax.plot([40, d.width - 40], [100, 100], color="#e3e8ef", lw=1, zorder=1)

    # groups
    for g in d.groups:
        col = CATEGORIES[g.cat][0]
        ax.add_patch(FancyBboxPatch((g.x, g.y), g.w, g.h, boxstyle="round,pad=0,rounding_size=14",
                                    fc=tint(col, .94), ec=tint(col, .45), lw=1.3, ls=(0, (5, 4)) if g.dashed else "-",
                                    zorder=1))
        if g.label_right:
            _txt(ax, g.x + g.w - 16, g.y + 20, g.label.upper(), 12, col, "bold", ha="right")
        else:
            _txt(ax, g.x + 16, g.y + 20, g.label.upper(), 12, col, "bold")

    # edges (under nodes)
    for e in d.edges:
        a, b = d.node(e.src), d.node(e.dst)
        pts = route(e, a, b)
        col = e.color or "#52606d"
        ls = (0, (5, 4)) if e.dashed else "-"
        xs, ys = zip(*pts, strict=True)
        ax.plot(xs[:-1] + (xs[-1],), ys, color=col, lw=1.7, ls=ls, zorder=3, solid_joinstyle="round")
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=16 * scale / 2 * 1.2,
                                     color=col, lw=0, zorder=4, shrinkA=0, shrinkB=0))
        if e.label or e.step:
            segs = list(zip(pts, pts[1:], strict=False))
            (sx, sy), (ex, ey) = max(segs, key=lambda s: math.dist(*s))
            lx, ly = sx + (ex - sx) * e.label_pos, sy + (ey - sy) * e.label_pos
            if e.label:
                ax.text(lx, ly, e.label, fontsize=11 * PX_TO_PT, color="#334155", ha="center", va="center",
                        zorder=7, family=FONT, linespacing=1.2,
                        bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.6", fc="white", ec="#dde3ea", lw=.8))
            if e.step:
                ox = -(_text_width(ax, e.label, 11) / 2 + 20) if e.label else 0
                ax.add_patch(Circle((lx + ox, ly), 11, fc="#0b2545", ec="white", lw=1.2, zorder=8))
                _txt(ax, lx + ox, ly, e.step, 11, "white", "bold", ha="center", z=9)

    # nodes
    for n in d.nodes:
        col = CATEGORIES[n.cat][0]
        ax.add_patch(FancyBboxPatch((n.x + 2, n.y + 3), n.w, n.h, boxstyle="round,pad=0,rounding_size=10",
                                    fc="#0b2545", ec="none", alpha=.06, zorder=4))
        ax.add_patch(FancyBboxPatch((n.x, n.y), n.w, n.h, boxstyle="round,pad=0,rounding_size=10",
                                    fc="white", ec=tint(col, .55), lw=1.2, zorder=5))
        ax.add_patch(FancyBboxPatch((n.x, n.y + 8), 5, n.h - 16, boxstyle="round,pad=0,rounding_size=2.5",
                                    fc=col, ec="none", zorder=6))
        icx, icy, ir = n.x + 34, n.y + n.h / 2, 18
        ax.add_patch(Circle((icx, icy), ir, fc=tint(col, .86), ec="none", zorder=5.5))
        draw_glyph(ax, n.icon, icx, icy, ir * .9, col)
        tx = n.x + 62
        if n.sub:
            nl = n.sub.count("\n") + 1
            avail = n.w - 62 - 10
            _txt(ax, tx, n.y + n.h / 2 - 7 * nl - 2, n.title, 14, INK, "bold", maxw=avail)
            _txt(ax, tx, n.y + n.h / 2 + 10 + 5 * (nl - 1), n.sub, 11.5, MUTED, maxw=avail)
        else:
            _txt(ax, tx, n.y + n.h / 2, n.title, 14, INK, "bold", maxw=n.w - 72)
        if n.badge:
            wl = 10 + len(n.badge) * 6.6
            ax.add_patch(FancyBboxPatch((n.x + n.w - wl - 6, n.y - 9), wl, 18, boxstyle="round,pad=0,rounding_size=9",
                                        fc=col, ec="white", lw=1, zorder=7))
            _txt(ax, n.x + n.w - wl / 2 - 6, n.y, n.badge, 10.5, "white", "bold", ha="center", z=8)

    for x_, y_, s in d.notes:
        _txt(ax, x_, y_, s, 12, MUTED, style="italic")
    _txt(ax, d.width - 40, d.height - 22, "TurboSentinel · docs/architecture · rendered by scripts/generate_diagrams.py",
         10.5, "#94a3b8", ha="right")
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=100 * scale)
    if svg is not None:
        fig.savefig(svg, format="svg")
    plt.close(fig)


# ----------------------------------------------------------------- render (draw.io)
def _side_xy(side: str) -> tuple[float, float]:
    s, _, frac = side.partition(":")
    f = float(frac) if frac else 0.5
    return {"r": (1, f), "l": (0, f), "t": (f, 0), "b": (f, 1)}[s]


def render_drawio(d: Diagram, path: Path) -> None:
    mxfile = ET.Element("mxfile", host="TurboSentinel", type="device")
    diag = ET.SubElement(mxfile, "diagram", name=d.title, id=d.name)
    model = ET.SubElement(diag, "mxGraphModel", dx="1600", dy="900", grid="1", gridSize="10", guides="1",
                          tooltips="1", connect="1", arrows="1", fold="1", page="1", pageScale="1",
                          pageWidth=str(int(d.width)), pageHeight=str(int(d.height)), background=CANVAS)
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")

    def cell(cid, value, style, x, y, w, h, vertex=True):
        c = ET.SubElement(root, "mxCell", id=cid, value=value, style=style, parent="1",
                          **({"vertex": "1"} if vertex else {}))
        ET.SubElement(c, "mxGeometry", x=f"{x:.0f}", y=f"{y:.0f}", width=f"{w:.0f}", height=f"{h:.0f}",
                      **{"as": "geometry"})
        return c

    cell("title", f"<b>{d.title}</b><br><font color='{MUTED}' style='font-size:14px'>{d.subtitle}</font>",
         "text;html=1;align=left;verticalAlign=top;fontSize=24;fontColor=#0b2545;", 40, 20, d.width - 80, 70)
    for g in d.groups:
        col = CATEGORIES[g.cat][0]
        cell(f"g_{g.id}", f"<b>{g.label.upper()}</b>",
             f"rounded=1;arcSize=4;whiteSpace=wrap;html=1;fillColor={tint(col, .94)};strokeColor={tint(col, .45)};"
             f"dashed={int(g.dashed)};verticalAlign=top;align={'right' if g.label_right else 'left'};spacingLeft=14;spacingRight=14;spacingTop=6;fontColor={col};"
             f"fontSize=12;container=0;", g.x, g.y, g.w, g.h)
    icons: dict[tuple[str, str], str] = {}
    for n in d.nodes:
        col = CATEGORIES[n.cat][0]
        sub = n.sub.replace("\n", "<br>")
        label = f"<b>{n.title}</b>" + (f"<br><font color='{MUTED}' style='font-size:11px'>{sub}</font>" if sub else "")
        cell(n.id, label,
             f"rounded=1;arcSize=14;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor={tint(col, .55)};"
             f"align=left;spacingLeft=60;fontSize=14;fontColor={INK};shadow=1;", n.x, n.y, n.w, n.h)
        cell(f"{n.id}_bar", "", f"rounded=1;fillColor={col};strokeColor=none;", n.x, n.y + 8, 5, n.h - 16)
        key = (n.icon, col)
        if key not in icons:
            icons[key] = icon_png_b64(n.icon, col)
        cell(f"{n.id}_icon", "", f"shape=image;aspect=fixed;image=data:image/png,{icons[key]};",
             n.x + 16, n.y + n.h / 2 - 18, 36, 36)
        if n.badge:
            cell(f"{n.id}_badge", n.badge,
                 f"rounded=1;arcSize=50;fillColor={col};strokeColor=#ffffff;fontColor=#ffffff;fontStyle=1;fontSize=10;",
                 n.x + n.w - 16 - len(n.badge) * 6.6, n.y - 9, 10 + len(n.badge) * 6.6, 18)
    for i, e in enumerate(d.edges):
        ex, ey = _side_xy(e.s)
        nx, ny = _side_xy(e.d)
        col = e.color or "#52606d"
        label = (f"({e.step}) " if e.step else "") + e.label.replace("\n", "<br>")
        c = ET.SubElement(root, "mxCell", id=f"e{i}", value=label, edge="1", parent="1", source=e.src,
                          target=e.dst,
                          style=f"edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;strokeColor={col};strokeWidth=1.6;"
                                f"endArrow=blockThin;endFill=1;dashed={int(e.dashed)};exitX={ex};exitY={ey};"
                                f"entryX={nx};entryY={ny};labelBackgroundColor=#ffffff;fontSize=11;"
                                f"fontColor=#334155;")
        geo = ET.SubElement(c, "mxGeometry", relative="1", **{"as": "geometry"})
        if e.via:
            arr = ET.SubElement(geo, "Array", **{"as": "points"})
            for x, y in e.via:
                ET.SubElement(arr, "mxPoint", x=f"{x:.0f}", y=f"{y:.0f}")
    for j, (x, y, s) in enumerate(d.notes):
        cell(f"note{j}", s, f"text;html=1;align=left;fontStyle=2;fontColor={MUTED};fontSize=12;", x, y - 10,
             len(s) * 7, 20)
    ET.indent(mxfile)
    path.parent.mkdir(parents=True, exist_ok=True)
    ET.ElementTree(mxfile).write(path, encoding="utf-8", xml_declaration=True)
