#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 SpiralDB, Inc. and the Vortex contributors
"""Draw the format v1 diagrams.

Writes one standalone SVG per diagram to docs/format-v1/, embedded by FORMAT.md, and the
whole illustrated guide to docs/format-v1.html. Run `python3 scripts/format_diagrams.py`
after changing a diagram, and commit the output.
"""
from html import escape
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
SVG_DIR = DOCS / "format-v1"
OUT = DOCS / "format-v1.html"
N = [0]
STANDALONE = {}

# Standalone SVGs carry their own colours, light and dark, and system fonts.
SVG_STYLE = """
svg{--bg:#fff;--ink:#14161a;--mute:#555b66;--panel:#eef1f7;--line:#c9cfdb;--acc:#c40f53;
--l0:#e0115f;--l1:#0f7f81;--l2:#b86e00;--l3:#4a4ac4;--pos:#1f5fbf;--neg:#8a3fb0;color:var(--ink)}
@media (prefers-color-scheme:dark){svg{--bg:#0d1117;--ink:#e8ecf5;--mute:#a9b1c4;--panel:#161f36;
--line:#34446e;--acc:#ff4d8d;--l0:#ff4d8d;--l1:#2cc4c6;--l2:#f2a93b;--l3:#8f8fff;--pos:#2f6fe0;--neg:#9450cc}}
text{fill:currentColor;font:14px system-ui,-apple-system,"Segoe UI",sans-serif}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:15px}.big{font-size:19px}
.small{font-size:13px;fill:var(--mute)}.lab,.hd{font-weight:600;font-size:15px}.hd{fill:var(--mute)}
.acc{fill:var(--acc)}.on{fill:#fff}.pos-t{fill:var(--pos)}.neg-t{fill:var(--neg)}
.cell{fill:var(--bg);stroke:var(--line);stroke-width:1.2}.panel{fill:var(--panel);stroke:var(--line);stroke-width:1.2}
.dash{fill:none;stroke:var(--mute);stroke-width:1.4;stroke-dasharray:5 4}.slack{fill:none;stroke:var(--line);stroke-width:1.2}
.grey{fill:#6b7385}.l0{fill:var(--l0)}.l1{fill:var(--l1)}.l2{fill:var(--l2)}.l3{fill:var(--l3)}
.pos{fill:var(--pos)}.neg{fill:var(--neg)}.err{fill:var(--acc)}
.ar{stroke:currentColor;stroke-width:1.5;fill:none}.thin{stroke-width:1;opacity:.7}
.pos-s{stroke:var(--pos);color:var(--pos)}.neg-s{stroke:var(--neg);color:var(--neg)}.err-s{stroke:var(--acc);color:var(--acc)}
.ax{stroke:var(--mute);stroke-width:1.2}
"""


def svg(name, w, h, label, body):
    N[0] += 1
    i = N[0]
    defs = (
        f'<defs><marker id="a{i}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0 0L10 5L0 10z" fill="currentColor"/>'
        f'</marker><pattern id="h{i}" width="8" height="8" patternUnits="userSpaceOnUse" '
        f'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="8" stroke="currentColor" '
        f'stroke-width="2" opacity=".35"/></pattern></defs>'
    )
    body = body.replace("#A#", f"a{i}").replace("#H#", f"h{i}")
    STANDALONE[name] = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'role="img" aria-label="{escape(label)}"><title>{escape(label)}</title>'
        f"<style>{SVG_STYLE}</style>{defs}{body}</svg>\n"
    )
    return (
        f'<div class="fig"><svg viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}">'
        f"{defs}{body}</svg></div>"
    )


def r(x, y, w, h, cls="cell", rx=4, extra=""):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" class="{cls}" {extra}/>'


def t(x, y, s, cls="", anchor="middle"):
    return f'<text x="{x}" y="{y}" text-anchor="{anchor}" class="{cls}">{escape(str(s))}</text>'


def arrow(x1, y1, x2, y2, cls="ar"):
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="{cls}" marker-end="url(##A#)"/>'


def path_arrow(d, cls="ar"):
    return f'<path d="{d}" class="{cls}" fill="none" marker-end="url(##A#)"/>'


LANE = ["l0", "l1", "l2", "l3"]

# ---------------------------------------------------------------- hero
values = [13, 5, 8, 0, 3, 2, 6]
bins = [4, 3, 4, 0, 2, 2, 3]
rems = ["101", "01", "000", "", "1", "0", "10"]
lanes = [0, 1, 2, 3, 0, 0, 0]
b = [t(75, 34, "values", "hd"), t(330, 34, "bin and remainder", "hd")]
for i, v in enumerate(values):
    y = 50 + i * 46
    b.append(r(20, y, 110, 36, "cell"))
    b.append(t(75, y + 24, v, "mono big"))
    b.append(arrow(134, y + 18, 186, y + 18))
    b.append(r(190, y, 280, 36, "cell"))
    b.append(t(205, y + 24, f"bin {bins[i]}", "mono", "start"))
    if rems[i]:
        for k, bit in enumerate(rems[i]):
            x = 300 + k * 30
            b.append(r(x, y + 5, 26, 26, LANE[lanes[i]], 3))
            b.append(t(x + 13, y + 23, bit, "mono on"))
        b.append(t(462, y + 24, f"lane {lanes[i]}", "small", "end"))
    else:
        b.append(t(300, y + 24, "no bits", "small", "start"))
# container
cx = 560
b.append(t(cx, 34, "stored column", "hd", "start"))
b.append(r(cx, 50, 420, 74, "panel"))
b.append(t(cx + 14, 78, "metadata", "lab", "start"))
b.append(t(cx + 14, 106, "u64 · Pow2 · Interleaved4 · block 8 · tz 0", "mono small", "start"))
b.append(t(cx, 152, "bin_ids (u8 child)", "lab", "start"))
for i, s in enumerate(bins):
    b.append(r(cx + i * 52, 160, 48, 34, "cell"))
    b.append(t(cx + i * 52 + 24, 183, f"{s:02x}", "mono"))
b.append(t(cx, 226, "raw_lane_offsets (u32 buffer)", "lab", "start"))
for i, s in enumerate([0, 1, 2, 3, 3]):
    cls = LANE[i] if i < 4 else "grey"
    b.append(r(cx + i * 84, 234, 80, 34, cls))
    b.append(t(cx + i * 84 + 40, 257, s, "mono on"))
b.append(t(cx, 300, "raw_bits (u8 child)", "lab", "start"))
for i, (s, cls) in enumerate([("4d", "l0"), ("01", "l1"), ("00", "l2")]):
    b.append(r(cx + i * 52, 308, 48, 34, cls))
    b.append(t(cx + i * 52 + 24, 331, s, "mono on"))
b.append(r(cx + 160, 308, 260, 34, "slack"))
b.append(r(cx + 160, 308, 260, 34, "", 4, 'fill="url(##H#)"'))
b.append(t(cx + 290, 331, "16 zero bytes", "small"))
b.append(path_arrow("M474 68 C520 68 520 177 552 177"))
b.append(path_arrow("M474 200 C520 200 520 325 552 325"))
HERO = svg("example", 1000, 372, "Seven values split into bin IDs and remainder bits, stored as metadata, bin_ids, raw_lane_offsets and raw_bits", "".join(b))

# ---------------------------------------------------------------- metadata strip
fields = [
    ("value_type", "u8", 110, "3"), ("table", "u8", 80, "0"), ("layout", "u8", 80, "0"),
    ("block_size", "u32", 130, "8"), ("tz", "u8", 60, "0"), ("features", "u64", 190, "0"),
    ("lowers", "N × u64", 190, "[]"), ("ebits", "N × u8", 120, "[]"),
]
b = []
x = 20
unit = 1
for name, ty, w, ex in fields:
    W = w * unit - 4
    cls = "panel" if name not in ("lowers", "ebits") else "dash"
    b.append(r(x, 40, W, 70, cls))
    b.append(t(x + W / 2, 68, name, "lab"))
    b.append(t(x + W / 2, 94, ty, "mono small"))
    b.append(t(x + W / 2, 30, ex, "mono small acc"))
    x += w * unit
b.append(t(20, 140, "Fixed fields, then the explicit table: empty for Pow2, 1 to 256 bins for Explicit.", "small", "start"))
META = svg("metadata", 1000, 150, "Metadata fields with their wire types", "".join(b))

# ---------------------------------------------------------------- float bijection
b = []
L, M, R = 120, 500, 880
b.append(t(20, 64, "bits", "lab", "start"))
b.append(t(20, 244, "q", "lab", "start"))
for y, segs in [
    (40, [("+0", "+∞", "+NaN", "pos"), ("−0", "−∞", "−NaN", "neg")]),
    (220, [("−NaN", "−∞", "−0", "neg"), ("+0", "+∞", "+NaN", "pos")]),
]:
    for k, (a, m, z, cls) in enumerate(segs):
        x0 = L if k == 0 else M
        b.append(r(x0, y, M - L - 4, 40, cls))
        b.append(t(x0 + 10, y + 26, a, "mono on", "start"))
        b.append(t(x0 + (M - L) * 0.72, y + 26, m, "mono on"))
        b.append(t(x0 + M - L - 14, y + 26, z, "mono on", "end"))
b.append(t(L, 30, "0x0000…", "mono small", "start"))
b.append(t(M, 30, "0x8000…", "mono small", "start"))
b.append(t(R, 30, "0xFFFF…", "mono small", "end"))
b.append(t(L, 280, "0", "mono small", "start"))
b.append(t(M, 280, "2^63", "mono small", "start"))
b.append(t(R, 280, "2^64 − 1", "mono small", "end"))
# positive half moves up, keeps order
b.append(arrow(L + 6, 84, M + 6, 214, "ar pos-s"))
b.append(arrow(M - 10, 84, R - 10, 214, "ar pos-s"))
# negative half reverses
b.append(arrow(M + 6, 84, M - 10, 214, "ar neg-s"))
b.append(arrow(R - 10, 84, L + 6, 214, "ar neg-s"))
b.append(t(L, 150, "sign 0: flip the top bit", "small pos-t", "start"))
b.append(t(R, 150, "sign 1: flip every bit", "small neg-t", "end"))
FLOAT = svg("float-order", 1000, 296, "The float bijection: positive values move to the top half, negative values reverse into the bottom half", "".join(b))

# ---------------------------------------------------------------- signed bijection
b = []
b.append(t(20, 54, "i8", "lab", "start"))
b.append(t(20, 174, "q", "lab", "start"))
for y, segs in [(30, [("0 … 127", "pos"), ("−128 … −1", "neg")]), (150, [("−128 … −1", "neg"), ("0 … 127", "pos")])]:
    for k, (s, cls) in enumerate(segs):
        x0 = L if k == 0 else M
        b.append(r(x0, y, M - L - 4, 38, cls))
        b.append(t(x0 + (M - L) / 2, y + 25, s, "mono on"))
b.append(t(L, 220, "q = 0", "mono small", "start"))
b.append(t(M, 220, "128", "mono small", "start"))
b.append(t(R, 220, "255", "mono small", "end"))
b.append(arrow(L + (M - L) / 2, 72, M + (M - L) / 2, 144, "ar pos-s"))
b.append(arrow(M + (M - L) / 2, 72, L + (M - L) / 2, 144, "ar neg-s"))
b.append(t(L, 112, "Explicit tables: flip the sign bit", "small", "start"))
SIGNED = svg("signed-order", 1000, 232, "Signed integers in Explicit tables flip the sign bit, so negative values sort first", "".join(b))

# ---------------------------------------------------------------- tz
b = []
cells = [("sign", 1, "grey"), ("exponent · 11", 11, "panel"), ("mantissa · 52", 40, "panel"), ("tz zeros", 12, "slack")]
x = 20
u = 960 / 64
for name, w, cls in cells:
    W = w * u - 3
    b.append(r(x, 30, W, 40, cls))
    if cls == "slack":
        b.append(r(x, 30, W, 40, "", 4, 'fill="url(##H#)"'))
    if w > 5:
        b.append(t(x + W / 2, 56, name, "small"))
    else:
        b.append(t(x, 22, name, "small", "start"))
    x += w * u
b.append(arrow(20 + 52 * u / 2, 76, 20 + 52 * u / 2 + 6 * u, 104))
b.append(r(20 + 12 * u, 110, 52 * u - 3, 40, "pos"))
b.append(t(20 + 12 * u + 52 * u / 2, 136, "q: 64 − tz bits, then xor as above", "small on"))
TZ = svg("float-tz", 1000, 160, "Floats whose low mantissa bits are all zero shift them out before the bijection", "".join(b))

# ---------------------------------------------------------------- pow2
b = []
pb = [("0", "{0}", 0), ("1", "{1}", 0), ("2", "2–3", 1), ("3", "4–7", 2), ("4", "8–15", 3),
      ("5", "16–31", 4), ("6", "32–63", 5), ("7", "64–127", 6)]
for i, (bn, rg, eb) in enumerate(pb):
    x = 20 + i * 108
    b.append(r(x, 30, 102, 96, "panel"))
    b.append(t(x + 51, 56, f"bin {bn}", "lab"))
    b.append(t(x + 51, 84, rg, "mono"))
    b.append(t(x + 51, 110, f"{eb} bits", "small acc"))
b.append(t(20 + 8 * 108 + 20, 84, "… bin 64:", "small", "start"))
b.append(t(20 + 8 * 108 + 20, 108, "2^63 – max", "mono small", "start"))
POW2 = svg("pow2-table", 1000, 140, "The implicit Pow2 table: bin b holds 2^(b-1) to 2^b - 1 with b - 1 remainder bits", "".join(b))

# ---------------------------------------------------------------- explicit
b = []
X0, S = 140, 26
lw = [(0, 3, 5), (5, 4, 20), (20, 0, None)]
for k, (lo, eb, nxt) in enumerate(lw):
    y = 30 + k * 50
    hi = lo + 2 ** eb
    eff = nxt if nxt is not None else hi
    b.append(t(20, y + 22, f"bin {k}", "lab", "start"))
    b.append(r(X0 + lo * S, y, (hi - lo) * S, 32, "dash"))
    b.append(r(X0 + lo * S, y, (eff - lo) * S, 32, "pos"))
    if eff - lo >= 6:
        b.append(t(X0 + lo * S + 8, y + 21, f"lower {lo}, {eb} bits", "small on", "start"))
    else:
        b.append(t(X0 + hi * S + 10, y + 21, f"lower {lo}, {eb} bits", "small", "start"))
yA = 190
b.append(f'<line x1="{X0}" y1="{yA}" x2="{X0 + 30 * S}" y2="{yA}" class="ax"/>')
for v in [0, 5, 8, 20, 21, 30]:
    b.append(f'<line x1="{X0 + v * S}" y1="{yA - 5}" x2="{X0 + v * S}" y2="{yA + 5}" class="ax"/>')
    b.append(t(X0 + v * S, yA + 22, v, "mono small"))
b.append(t(X0 + 30 * S, yA - 12, "q", "small", "end"))
EXPL = svg("explicit-table", 1000, 226, "Explicit bins: the width may reach past the next lower bound, but a value belongs to the last bin whose lower bound is at most the value", "".join(b))

# ---------------------------------------------------------------- blocks and lanes
b = []
cw, gap, x = 36, 22, 30
pos = []
for blk, (start, n) in enumerate([(0, 8), (8, 8), (16, 7)]):
    bx = x
    for j in range(n):
        row = start + j
        quads = n // 4 * 4
        lane = j % 4 if j < quads else 0
        tail = j >= quads
        b.append(r(x, 50, cw - 3, 36, LANE[lane], 3))
        b.append(t(x + (cw - 3) / 2, 73, row, "mono small on"))
        if tail:
            b.append(t(x + (cw - 3) / 2, 106, "↑", "small acc"))
        x += cw
    b.append(f'<path d="M{bx} 40 V32 H{x - 3} V40" class="ax" fill="none"/>')
    b.append(t((bx + x - 3) / 2, 24, f"block {blk} · {n} rows", "small"))
    x += gap
b.append(t(x - gap - 3, 124, "rows after the last full quad go to lane 0", "small acc", "end"))
for k in range(4):
    y = 150 + k * 30
    b.append(r(30, y, 22, 22, LANE[k], 3))
    b.append(t(62, y + 16, f"lane {k}", "small", "start"))
b.append(t(160, 166, "Each block's rows go round the four lanes in turn: row 4q + k to lane k.", "small", "start"))
b.append(t(160, 196, "block_size is a multiple of 4, so only the final block can end in a partial quad.", "small", "start"))
b.append(t(160, 226, "Lanes are rounded up to whole bytes at the end of each block.", "small", "start"))
LANES = svg("blocks-and-lanes", 1000, 276, "23 rows in blocks of 8, each row coloured by its lane", "".join(b))

# ---------------------------------------------------------------- offsets
b = []
names = ["b0 l0", "b0 l1", "b0 l2", "b0 l3", "b1 l0", "b1 l1", "b1 l2", "b1 l3", "end"]
segs = [120, 100, 110, 90, 60, 50, 70, 40]
starts = []
xx = 40
for w in segs:
    starts.append(xx)
    xx += w
starts.append(xx)
b.append(t(40, 26, "raw_lane_offsets: 4 × num_blocks + 1 little-endian u32", "lab", "start"))
for i, nm in enumerate(names):
    cls = LANE[i % 4] if i < 8 else "grey"
    b.append(r(40 + i * 104, 36, 98, 34, cls))
    b.append(t(40 + i * 104 + 49, 58, nm, "small on"))
    b.append(arrow(40 + i * 104 + 49, 74, starts[i] + 2, 176, "ar thin"))
b.append(t(xx + 150, 205, "raw_bits", "lab", "start"))
for i, w in enumerate(segs):
    b.append(r(starts[i], 182, w - 2, 36, LANE[i % 4], 2))
b.append(r(xx, 182, 140, 36, "slack", 2))
b.append(r(xx, 182, 140, 36, "", 2, 'fill="url(##H#)"'))
b.append(t(xx + 70, 205, "16 zero bytes", "small"))
b.append(f'<path d="M40 228 V236 H{starts[4] - 4} V228" class="ax" fill="none"/>')
b.append(t((40 + starts[4]) / 2, 254, "block 0", "small"))
b.append(f'<path d="M{starts[4]} 228 V236 H{xx - 4} V228" class="ax" fill="none"/>')
b.append(t((starts[4] + xx) / 2, 254, "block 1", "small"))
OFFS = svg("lane-offsets", 1000, 266, "Each lane offset points at the start of its lane in raw_bits; the last entry points at the end, before 16 zero bytes", "".join(b))

# ---------------------------------------------------------------- bit order
b = []
bits = [1, 0, 1, 1, 0, 0, 1, 0]
owner = [(0, 3, "row 0 · 13 − 8 = 5", 0), (3, 1, "row 4 · 1", 0), (4, 1, "row 5 · 0", 0), (5, 2, "row 6 · 2", 0), (7, 1, "unused", None)]
BX, BW = 120, 100
for s, n, lab, lane in owner:
    x0 = BX + s * BW
    x1 = BX + (s + n) * BW - 6
    b.append(f'<path d="M{x0} 58 V50 H{x1} V58" class="ax" fill="none"/>')
    b.append(t((x0 + x1) / 2, 40, lab, "small"))
for i, v in enumerate(bits):
    cls = "l0" if i < 7 else "slack"
    b.append(r(BX + i * BW, 64, BW - 6, 46, cls))
    b.append(t(BX + i * BW + (BW - 6) / 2, 94, v, "mono big on"))
    b.append(t(BX + i * BW + (BW - 6) / 2, 132, f"bit {i}", "small"))
b.append(t(20, 94, "lane 0", "lab", "start"))
b.append(t(BX, 170, "Written high bit first, the byte reads 0100 1101 = 0x4d.", "lab", "start"))
b.append(t(BX, 198, "Each remainder fills the next free bits from bit 0 up, low bit first, and spills into the next byte.", "small", "start"))
BITS = svg("bit-order", 1000, 214, "Lane 0's first byte 0x4d holds four remainders written low bit first", "".join(b))

# ---------------------------------------------------------------- buffers
b = []
for k, (title, ids, offs, raw) in enumerate([
    ("Empty: no row has remainder bits", ["00", "01", "01", "00", "01"], None, None),
    ("Present: every lane has 0 bytes", ["00", "02", "02", "00", "02", "00"], ["0"] * 5, "16 zero bytes"),
]):
    x0 = 20 + k * 500
    b.append(t(x0, 26, title, "lab", "start"))
    b.append(t(x0, 58, "bin_ids", "small", "start"))
    for i, s in enumerate(ids):
        b.append(r(x0 + 120 + i * 50, 40, 46, 28, "cell"))
        b.append(t(x0 + 143 + i * 50, 59, s, "mono small"))
    b.append(t(x0, 100, "offsets", "small", "start"))
    b.append(t(x0, 142, "raw_bits", "small", "start"))
    if offs:
        for i, s in enumerate(offs):
            b.append(r(x0 + 120 + i * 50, 82, 46, 28, LANE[i] if i < 4 else "grey"))
            b.append(t(x0 + 143 + i * 50, 101, s, "mono small on"))
        b.append(r(x0 + 120, 124, 240, 28, "slack"))
        b.append(r(x0 + 120, 124, 240, 28, "", 4, 'fill="url(##H#)"'))
        b.append(t(x0 + 240, 143, raw, "small"))
    else:
        b.append(r(x0 + 120, 82, 240, 28, "dash"))
        b.append(t(x0 + 240, 101, "0 bytes", "small"))
        b.append(r(x0 + 120, 124, 240, 28, "dash"))
        b.append(t(x0 + 240, 143, "0 bytes", "small"))
BUF = svg("buffers", 1000, 166, "Remainder streams are both empty or both present", "".join(b))

# ---------------------------------------------------------------- slicing
b = []
x = 30
for row in range(16):
    inside = 3 <= row < 10
    b.append(r(x, 46, 52, 36, "pos" if inside else "cell", 3))
    b.append(t(x + 26, 70, row, "mono small on" if inside else "mono small"))
    x += 56 + (18 if row == 7 else 0)
b.append(f'<path d="M30 36 V28 H{30 + 8 * 56 - 4} V36" class="ax" fill="none"/>')
b.append(t(30 + 4 * 56, 20, "block 0: kept whole", "small"))
b.append(f'<path d="M{30 + 8 * 56 + 18} 36 V28 H{x - 4} V36" class="ax" fill="none"/>')
b.append(t(30 + 8 * 56 + 18 + 4 * 56, 20, "block 1: kept whole", "small"))
b.append(t(30 + 3 * 56, 108, "host offset 3", "small acc", "start"))
b.append(t(30 + 10 * 56 + 18, 108, "slice ends at row 10", "small acc", "end"))
SLICE = svg("slicing", 1000, 122, "A host slice of rows 3 to 9 keeps the bin IDs of both whole blocks", "".join(b))

# ---------------------------------------------------------------- reading
b = []
boxes = [(20, "BinnedParts", "metadata + 3 streams"), (270, "validate()", "one pass over bin_ids"),
         (520, "Validated", "decodes without unsafe"), (770, "decode_*", "u64, i64, f16, f32, f64")]
for x0, h, s in boxes:
    b.append(r(x0, 30, 210, 70, "panel"))
    b.append(t(x0 + 105, 60, h, "lab mono"))
    b.append(t(x0 + 105, 84, s, "small"))
for x0 in (230, 480, 730):
    b.append(arrow(x0 + 2, 65, x0 + 38, 65))
b.append(r(520, 150, 210, 70, "panel"))
b.append(t(625, 180, "check_values()", "lab mono"))
b.append(t(625, 204, "decodes, checks every row", "small"))
b.append(arrow(625, 102, 625, 146))
b.append(r(270, 150, 210, 70, "err"))
b.append(t(375, 180, "FormatError", "lab mono on"))
b.append(t(375, 204, "names the rule and where", "small on"))
b.append(arrow(375, 102, 375, 146, "ar err-s"))
b.append(arrow(518, 185, 484, 185, "ar err-s"))
READ = svg("reading", 1000, 232, "Reading: validate the parts, then decode; check_values optionally checks every row", "".join(b))

# ---------------------------------------------------------------- extension
b = []
rows = [("table", [("0", "Pow2"), ("1", "Explicit"), ("2", "future"), ("3", "future")]),
        ("layout", [("0", "Interleaved4"), ("1", "future"), ("2", "future"), ("3", "future")])]
for k, (nm, slots) in enumerate(rows):
    y = 30 + k * 64
    b.append(t(20, y + 30, nm, "lab", "start"))
    for i, (v, s) in enumerate(slots):
        cls = "panel" if s != "future" else "dash"
        b.append(r(140 + i * 210, y, 200, 46, cls))
        b.append(t(140 + i * 210 + 100, y + 29, f"{v} · {s}", "small" if s == "future" else "lab"))
y = 30 + 2 * 64
b.append(t(20, y + 26, "features", "lab", "start"))
for i in range(28):
    b.append(r(140 + i * 26, y + 6, 22, 28, "cell", 2))
    b.append(t(140 + i * 26 + 11, y + 26, "0", "mono small"))
b.append(t(140 + 28 * 26 + 8, y + 26, "… 64 bits", "small", "start"))
EXT = svg("extension", 1000, 220, "Extension points: new table and layout values, and feature bits, all rejected by readers that do not know them", "".join(b))

# ---------------------------------------------------------------- page
sections = [
    ("metadata", "Metadata: eight fields, three of them enums", META, """
<p>The host container serialises these fields however it likes, protobuf for Vortex, but must keep every value exactly. Readers reject any <code>value_type</code>, <code>table</code> or <code>layout</code> they do not know, and any nonzero <code>features</code>.</p>
<div class="scroll"><table><thead><tr><th>Field</th><th>Values</th></tr></thead><tbody>
<tr><td><code>value_type</code></td><td>0 u8 · 1 u16 · 2 u32 · 3 u64 · 4 i8 · 5 i16 · 6 i32 · 7 i64 · 8 f16 · 9 f32 · 10 f64</td></tr>
<tr><td><code>table</code></td><td>0 Pow2 · 1 Explicit</td></tr>
<tr><td><code>layout</code></td><td>0 Interleaved4</td></tr>
<tr><td><code>block_size</code></td><td>a positive multiple of 4, default 8,192</td></tr>
<tr><td><code>tz</code></td><td>0 for integers · up to 10, 23 or 52 for f16, f32, f64</td></tr>
<tr><td><code>features</code></td><td>0 in v1</td></tr>
</tbody></table></div>"""),
    ("bijection", "Every value becomes an ordered u64 first", FLOAT + SIGNED + TZ, """
<p>The ordered value <code>q</code> sorts the same way as the original, so range predicates can run on bin IDs. Floats keep every NaN payload. Unsigned integers and non-negative signed integers under Pow2 are used as they are. Floats may first drop <code>tz</code> trailing zero bits shared by every value in the column.</p>"""),
    ("tables", "Bin tables: an implicit ladder or 1 to 256 learned bins", POW2 + EXPL, """
<p><strong>Pow2</strong> costs no table bytes and suits non-negative integers. A u8 column may use bins 0 to 8, an i8 column bins 0 to 7.</p>
<p><strong>Explicit</strong> bins have strictly increasing lower bounds. A bin's width may reach past the next lower bound, as the dashed outlines show. A value still belongs to the last bin whose lower bound is at most the value, so the filled bars never overlap. A bin may hold no rows.</p>"""),
    ("lanes", "Rows go round four lanes inside each block", LANES, """
<p>Each block decodes on its own. Four lanes let a decoder keep four bit cursors in registers and read four rows at a time.</p>"""),
    ("offsets", "Lane offsets point into one contiguous raw_bits", OFFS, """
<p>The first offset is 0, and each lane starts where the previous one ends. Its length is exactly the bits of its rows, rounded up to bytes. So the offsets follow from <code>bin_ids</code> and the table. They exist for O(1) block seeking, and validation recomputes them. The 16 zero bytes let a decoder load 8 or 16 bytes at any cursor without reading past the buffer.</p>"""),
    ("bits", "Bits are packed low bit first", BITS, """
<p>This is lane 0 of the example above. Row 0 (13 in bin 4, remainder 5) takes bits 0 to 2. The three tail rows take bits 3 to 6. Writers zero the unused high bits.</p>"""),
    ("buffers", "Remainder streams are both empty or both present", BUF, """
<p>Both streams must be empty when the column has no rows, and may be empty only when no row has remainder bits. When every row has width 0, either form is valid. The Pow2 writer drops them when no row needs bits. The Explicit writer keeps them whenever any bin has a width, even an unused one, as on the right.</p>"""),
    ("slicing", "Slices are the host's job, and keep whole blocks", SLICE, """
<p>A row's position in its lane depends on the widths of every earlier row in the block. So a host that slices keeps its own offset and length, and keeps the bin IDs of every block the slice touches. Null rows still carry a valid bin ID and remainder, and readers ignore what they decode to.</p>"""),
    ("reading", "Readers validate once, then decode safely", READ, """
<p><code>validate()</code> checks every structural rule with one pass over <code>bin_ids</code>. After it passes, no read leaves <code>raw_bits</code>. <code>check_values()</code> also checks that each row lies in its bin, below the next lower bound, without overflow and within the type. Writers must meet those rules, but memory safety never depends on them.</p>"""),
    ("extending", "Room to grow without breaking v1", EXT, """
<p>A new bin table or remainder layout takes a new <code>table</code> or <code>layout</code> value. An addition that combines with any of them takes a <code>features</code> bit. Readers reject what they do not know, so old readers fail loudly instead of decoding wrong values. Format v1 is defined but not frozen yet: until it is, a change updates <code>FORMAT.md</code> and regenerates the 17 test vectors in <code>tests/fixtures/v1</code>.</p>"""),
]

TYPE_OPTIONS = "".join(
    f'<option value="{t}"{" selected" if t == "u64" else ""}>{t}</option>'
    for t in ["u8", "u16", "u32", "u64", "i8", "i16", "i32", "i64", "f32", "f64"]
)
PRESET_BUTTONS = "".join(
    f'<button type="button" data-preset="{k}">{escape(v)}</button>'
    for k, v in [("example", "Seven values"), ("clusters", "Clusters"), ("signed", "Negative integers"),
                 ("floats", "Floats with tz"), ("specials", "NaN, ±0, ±∞"), ("wide", "64-bit remainders")]
)
PLAYGROUND = f"""<div class="pg">
<form id="pg-form" class="pg-controls" autocomplete="off">
<label for="pg-values">Values</label>
<textarea id="pg-values" rows="3" spellcheck="false">13, 5, 8, 0, 3, 2, 6</textarea>
<div class="pg-row">
<div><label for="pg-type">Type</label><select id="pg-type">{TYPE_OPTIONS}</select></div>
<div><label for="pg-table">Bin table</label><select id="pg-table"><option value="pow2">Pow2</option><option value="explicit">Explicit</option></select></div>
<div><label for="pg-block">Block size</label><input id="pg-block" type="number" min="4" step="4" value="8"></div>
</div>
<div id="pg-lowers-wrap" hidden>
<label for="pg-lowers">Bin lower bounds, as ordered values q</label>
<input id="pg-lowers" spellcheck="false">
<label class="check"><input type="checkbox" id="pg-auto" checked> Split at unusually wide gaps (a demo rule, not the crate's learner)</label>
</div>
<div class="presets" aria-label="Examples">{PRESET_BUTTONS}</div>
</form>
<div id="pg-out" class="pg-out" aria-live="polite"><noscript>The playground needs JavaScript.</noscript></div>
</div>"""

nav = "".join(f'<a href="#{sid}">{escape(h.split(":")[0].split(",")[0])}</a>' for sid, h, _, _ in sections)
body = "".join(
    f'<section class="band" id="{sid}"><div class="wrap"><h2>{escape(h)}</h2>{fig}{txt}</div></section>'
    for sid, h, fig, txt in sections
)

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>binned format v1</title>
<meta name="claude:search" content="An illustrated guide to the binned numeric codec's v1 wire format. Diagrams walk one seven-row example from values to bin IDs, lane offsets and LSB-first remainder bits, then cover metadata enums, value bijections, bin tables, blocks and lanes, validation and extension points. A byte-layout explainer in the style of a file-format specification.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Red+Hat+Display:wght@700&family=Red+Hat+Mono:wght@500&family=Red+Hat+Text:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{{color-scheme:light dark;--bg:light-dark(#ffffff,#070f26);--ink:light-dark(#14161a,#e8ecf5);--mute:light-dark(#555b66,#a9b1c4);--band:#0b1f4b;--panel:light-dark(#eef1f7,#12224a);--line:light-dark(#c9cfdb,#34446e);--acc:light-dark(#c40f53,#ff4d8d);
--l0:light-dark(#e0115f,#ff4d8d);--l1:light-dark(#0f7f81,#2cc4c6);--l2:light-dark(#b86e00,#f2a93b);--l3:light-dark(#4a4ac4,#8f8fff);--pos:light-dark(#1f5fbf,#2f6fe0);--neg:light-dark(#8a3fb0,#9450cc)}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
html{{scroll-padding-top:72px}}
body{{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 "Red Hat Text",system-ui,sans-serif;overflow-x:clip}}
h1,h2{{font-family:"Red Hat Display",system-ui,sans-serif;line-height:1.05;margin:0 0 .5em}}
h1{{font-size:clamp(34px,5vw,52px)}}h2{{font-size:clamp(24px,3vw,32px)}}
p{{max-width:70ch}}code{{font-family:"Red Hat Mono",ui-monospace,monospace;font-size:.92em;overflow-wrap:anywhere}}
.band{{padding-block:clamp(28px,4vw,56px);padding-inline:max(5vw,16px)}}
.wrap{{max-width:1240px;margin:0 auto}}
.hero{{background:var(--band);color:#fff;--ink:#fff;--mute:#c7d2ee;--panel:#16306b;--line:#5a72b0;--l0:#ff4d8d;--l1:#2cc4c6;--l2:#f2a93b;--l3:#8f8fff;--acc:#ff4d8d}}
.hero p{{color:var(--mute);font-size:17px}}
.why p{{color:#e8ecf5;max-width:72ch}}.why code{{color:#fff}}.try{{margin-top:28px;border-top:1px solid #34446e;padding-top:20px}}
section:nth-child(even of .band){{background:var(--panel)}}
nav{{display:flex;gap:6px 18px;flex-wrap:wrap;margin-top:18px}}nav a{{color:#fff;font-weight:600;text-decoration:none;border-bottom:2px solid var(--l0)}}
.fig{{overflow-x:auto;margin:8px 0 18px}}.fig svg{{display:block;width:100%;min-width:640px;height:auto;color:var(--ink)}}
svg text{{fill:currentColor;font:14px "Red Hat Text",system-ui,sans-serif}}
svg .mono{{font-family:"Red Hat Mono",ui-monospace,monospace;font-size:15px}}svg .big{{font-size:19px}}
svg .small{{font-size:13px;fill:var(--mute)}}svg .lab{{font-weight:600;font-size:15px}}svg .hd{{font-weight:600;font-size:15px;fill:var(--mute)}}
svg .acc{{fill:var(--acc)}}svg .pos-t{{fill:var(--pos)}}svg .neg-t{{fill:var(--neg)}}svg .on{{fill:#fff}}
.cell{{fill:var(--bg);stroke:var(--line);stroke-width:1.2}}.hero .cell{{fill:#0b1f4b}}
.panel{{fill:var(--panel);stroke:var(--line);stroke-width:1.2}}section:nth-child(even of .band) .panel{{fill:var(--bg)}}
.dash{{fill:none;stroke:var(--mute);stroke-width:1.4;stroke-dasharray:5 4}}
.slack{{fill:none;stroke:var(--line);stroke-width:1.2}}
.grey{{fill:#6b7385}}.l0{{fill:var(--l0)}}.l1{{fill:var(--l1)}}.l2{{fill:var(--l2)}}.l3{{fill:var(--l3)}}.pos{{fill:var(--pos)}}.neg{{fill:var(--neg)}}.err{{fill:var(--acc)}}
.ar{{stroke:currentColor;stroke-width:1.5;fill:none}}.thin{{stroke-width:1;opacity:.7}}.pos-s{{stroke:var(--pos);color:var(--pos)}}.neg-s{{stroke:var(--neg);color:var(--neg)}}.err-s{{stroke:var(--acc);color:var(--acc)}}
.ax{{stroke:var(--mute);stroke-width:1.2}}
table{{border-collapse:collapse;margin-top:8px}}th,td{{text-align:left;padding:8px 14px 8px 0;border-bottom:1px solid var(--line);vertical-align:top}}
.scroll{{overflow-x:auto}}
footer{{color:var(--mute);font-size:14px}}
.pg{{display:grid;grid-template-columns:minmax(0,320px) minmax(0,1fr);gap:28px;margin:18px 0 8px}}
@media(max-width:860px){{.pg{{grid-template-columns:minmax(0,1fr)}}}}
.pg label{{display:block;font-weight:600;font-size:14px;margin:12px 0 6px}}
.pg textarea,.pg input,.pg select{{width:100%;font:16px "Red Hat Mono",ui-monospace,monospace;color:#fff;background:#16306b;border:1px solid #5a72b0;border-radius:6px;padding:10px;min-height:44px}}
.pg select{{font-family:"Red Hat Text",system-ui,sans-serif}}
.pg :focus-visible{{outline:3px solid var(--l0);outline-offset:2px}}
.pg-row{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}}
.pg label.check{{display:flex;gap:8px;align-items:center;font-weight:400;color:var(--mute)}}.pg label.check input{{width:20px;min-height:20px}}
.pg input[readonly]{{opacity:.7}}
.presets{{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}}
.presets button{{font:600 14px "Red Hat Text",system-ui,sans-serif;color:#fff;background:transparent;border:1px solid #5a72b0;border-radius:22px;padding:10px 14px;min-height:44px;cursor:pointer}}
.presets button:hover{{background:#16306b}}
.pg-out h3{{font:600 15px "Red Hat Text",system-ui,sans-serif;color:var(--mute);margin:16px 0 8px}}
.pg-sum{{margin:0 0 4px;font-size:17px;color:#fff!important}}
.pg-err{{background:var(--l0);color:#fff!important;padding:12px 14px;border-radius:6px}}
.pg-grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:0 28px}}
.rows{{list-style:none;margin:0;padding:0;font:14px "Red Hat Mono",ui-monospace,monospace}}
.rows li{{display:grid;grid-template-columns:minmax(0,1.1fr) minmax(0,1fr) 50px minmax(0,2fr) 48px;gap:8px;align-items:center;padding:4px 6px;border-radius:5px}}
.rows .q,.rows .lane,.none{{color:var(--mute);font-size:12px;overflow:hidden;text-overflow:ellipsis}}
.rows .v{{overflow:hidden;text-overflow:ellipsis}}
.bits{{display:flex;flex-wrap:wrap;gap:2px}}.bits b{{display:inline-block;min-width:16px;text-align:center;border-radius:3px;font-weight:500;color:#fff}}
.l0{{background:var(--l0)}}.l1{{background:var(--l1)}}.l2{{background:var(--l2)}}.l3{{background:var(--l3)}}.lend{{background:#6b7385}}
.blk{{margin-bottom:10px}}.ln{{display:flex;flex-wrap:wrap;align-items:center;gap:4px;margin:3px 0}}.ln .small{{width:52px}}
.sw{{width:12px;height:12px;border-radius:3px;display:inline-block}}
.chip{{font:13px "Red Hat Mono",ui-monospace,monospace;color:#fff;padding:2px 6px;border-radius:4px;min-width:26px;text-align:center}}.l-none{{background:transparent;border:1px solid #5a72b0}}
.bins td,.bins th{{padding:4px 14px 4px 0;font:13px "Red Hat Mono",ui-monospace,monospace;border-color:#34446e}}
.pg .small,.pg-out .small{{color:var(--mute);font-size:13px}}
.pg-out .mono{{font-family:"Red Hat Mono",ui-monospace,monospace}}
.lbl{{font-size:13px;color:var(--mute);margin:12px 0 4px}}
.bytes{{display:flex;flex-wrap:wrap;gap:4px;font:13px "Red Hat Mono",ui-monospace,monospace}}
.byte{{border:1px solid #5a72b0;border-radius:4px;padding:3px 6px;min-width:30px;text-align:center}}.byte.wide{{min-width:44px;color:#fff;border-color:transparent}}
.rb{{display:inline-flex;flex-direction:column;align-items:center;gap:2px}}
.bitrow{{display:flex;border:1px solid #5a72b0;border-radius:4px;overflow:hidden}}
.bitrow i{{font-style:normal;width:15px;text-align:center;color:#fff;font-size:12px;line-height:20px}}.bitrow i.pad{{color:var(--mute);background:transparent}}
.slackbox{{justify-content:center;border:1px dashed #5a72b0;border-radius:4px;padding:3px 8px}}
.hl{{outline:2px solid #fff;outline-offset:1px;position:relative;z-index:1}}li.hl{{outline:none;background:#16306b}}
@media(prefers-reduced-motion:no-preference){{.hl{{transition:outline-color .1s}}}}
</style></head><body>
<header class="band hero"><div class="wrap">
<h1>binned format v1</h1>
<div class="why">
<p>Most numeric columns aren't spread evenly. Values cluster: prices near a few price points, latencies mostly small with a long tail, IDs in a few ranges. Plain bit-packing ignores that. Take a <code>u32</code> column whose values sit near 100 or near 5,000, such as <code>100, 101, 103, 5000, 5003, 5001, 102, 5007</code>. The largest value, 5,007, needs 13 bits. Frame-of-reference doesn't help, because the gap between the clusters still spans about 4,900, which is also 13 bits. So you pay 13 bits for every value, even though each one is really "near 100" or "near 5,000" plus a tiny offset.</p>
<p>Binning stores those two parts separately. The table here has two bins: bin 0 starts at 100 and is 2 bits wide, and bin 1 starts at 5,000 and is 3 bits wide. Each row becomes a <strong>bin ID</strong> plus a <strong>remainder</strong>: 103 is (bin 0, remainder 3) and 5,007 is (bin 1, remainder 7). The remainders are just 2 or 3 raw bits, bit-packed. The bin IDs are one byte per row in the stored format, but they're meant to go through an entropy coder like rANS or Zstd. With two roughly equally common bins, that costs about 1 bit per row. So each value costs roughly 3.5 to 4 bits instead of 13, or 32 uncompressed. The split works because the two parts behave differently. The bin ID carries the predictable structure, which an entropy coder squeezes well. The remainder is close to random noise, so raw bits are already the best you can do. The explicit table is learned from a sample so the bins match where the data actually sits. The Pow2 table (bins for 0, 1, 2–3, 4–7, …) needs no learning and fits skewed small integers, such as counts and sizes.</p>
<p>The layout also pays off for speed and queries. Bins are sorted, and floats and signed integers are first mapped to unsigned values that sort the same way. So a filter like <code>value &lt; 1000</code> can be answered mostly from the bin IDs: any row in bin 0 passes and any row in bin 1 fails, without unpacking a single remainder. Only a bin that straddles the threshold needs decoding. When you do decode, the remainders are dealt across four interleaved lanes per block. A decoder then reads four rows at a time with four independent bit cursors and no branches, and each block can be decoded on its own for random access.</p>
</div>
<p class="try"><strong>Try it.</strong> Type your own values below, or press <em>Clusters</em> for the example above. The page encodes them in your browser, byte for byte as the crate does. Hover a row to find its bits.</p>
{PLAYGROUND}
<nav class="scroll">{nav}</nav>
</div></header>
{body}
<footer class="band"><div class="wrap">Source of truth: <code>FORMAT.md</code> and <code>tests/fixtures/v1</code> in spiraldb/binned. Generated by <code>scripts/format_diagrams.py</code>. The worked example is the crate's <code>seven_rows_put_the_last_three_remainders_in_lane_zero</code> test.</div></footer>
<script src="format-v1.js"></script>
</body></html>
"""
SVG_DIR.mkdir(parents=True, exist_ok=True)
for name, text in STANDALONE.items():
    (SVG_DIR / f"{name}.svg").write_text(text)
OUT.write_text(page)
print(f"wrote {OUT} and {len(STANDALONE)} SVGs in {SVG_DIR}")
