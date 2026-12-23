# The Model Lab 3D view mockup (docs/model-lab-plan.md section 5.1a):
# an illustration drawn as an isometric SVG, its curves invented, not a
# running page. Standard library only.
#   scripts/py scripts/lab-mockup.py images/lab-3d-mockup.svg
import math, sys
out = sys.argv[1]
W, H = 1400, 900
S = []  # svg parts
def add(x): S.append(x)
C30, S30 = math.cos(math.radians(30)), 0.5
def iso(x, y, z, ox, oy):
    return (ox + (x - y) * C30, oy + (x + y) * S30 - z)
def shade(hexc, f):
    r, g, b = int(hexc[1:3], 16), int(hexc[3:5], 16), int(hexc[5:7], 16)
    return '#%02x%02x%02x' % tuple(max(0, min(255, int(c * f))) for c in (r, g, b))
def box(x, y, z, w, d, h, col, ox, oy, op=1.0, stroke='#333', dash=None):
    P = lambda a, b, c: iso(a, b, c, ox, oy)
    top = [P(x, y, z + h), P(x + w, y, z + h), P(x + w, y + d, z + h), P(x, y + d, z + h)]
    left = [P(x, y + d, z), P(x + w, y + d, z), P(x + w, y + d, z + h), P(x, y + d, z + h)]
    right = [P(x + w, y, z), P(x + w, y + d, z), P(x + w, y + d, z + h), P(x + w, y, z + h)]
    ds = f' stroke-dasharray="{dash}"' if dash else ''
    for pts, f in ((left, 0.75), (right, 0.9), (top, 1.08)):
        add('<polygon points="%s" fill="%s" fill-opacity="%.2f" stroke="%s" stroke-width="1"%s/>' %
            (' '.join('%.1f,%.1f' % p for p in pts), shade(col, f), op, stroke, ds))
def text(x, y, s, size=13, col='#222', anchor='start', weight='normal'):
    add(f'<text x="{x:.1f}" y="{y:.1f}" font-family="Helvetica, Arial, sans-serif" font-size="{size}" fill="{col}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')
def label(px, py, tx, ty, s, col='#444'):
    add(f'<line x1="{px:.1f}" y1="{py:.1f}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="{col}" stroke-width="1"/>')
    add(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.5" fill="{col}"/>')
    text(tx + 4, ty + 4, s, 12, col)

add(f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">')
add('<rect width="100%" height="100%" fill="#f6f6f4"/>')
# title bar
add('<rect x="0" y="0" width="1400" height="44" fill="#2d2d38"/>')
text(20, 28, 'Model Lab', 18, '#fff', weight='bold')
text(130, 28, 'Assemble   Run   Compare   Batch', 14, '#bbb')
text(1380, 28, 'mockup: an illustration of the planned 3D view, not a running page', 12, '#f0c060', 'end')

# palette
add('<rect x="12" y="56" width="210" height="830" rx="8" fill="#fff" stroke="#ccc"/>')
text(24, 80, 'Pieces', 15, weight='bold')
pal = [('Embedding', '#8fb8de'), ('RMSNorm', '#c9c9c9'), ('Attention', '#e8a87c'), ('MLP (gelu)', '#9ccc8a'),
       ('MoE: 4 experts', '#c49be0'), ('mHC mixer (n=4)', '#f2d16b'), ('Memory drum', '#7fc4bf'),
       ('LoRA sleeve', '#f08a8a'), ('Projection wedge', '#b0a2d6'), ('Head', '#8fb8de')]
for i, (n, c) in enumerate(pal):
    y0 = 100 + i * 77
    add(f'<rect x="22" y="{y0}" width="190" height="68" rx="6" fill="#fafafa" stroke="#e2e2e2"/>')
    box(0, 0, 0, 34, 34, 14 if 'sleeve' not in n else 5, c, 62, y0 + 26)
    text(110, y0 + 30, n, 12)
    text(110, y0 + 47, 'still image (until 3D)' if i in (6, 8) else 'drag onto the stack', 10, '#888')

# stage
add('<rect x="234" y="56" width="760" height="830" rx="8" fill="#eef1f5" stroke="#ccc"/>')
text(248, 80, 'The stack (drag to turn; activations flow up in orange, gradients down in blue)', 13, '#333')
ox, oy = 600, 650
# floor grid
for g in range(0, 361, 40):
    a, b = iso(g, 0, 0, ox, oy), iso(g, 360, 0, ox, oy); add(f'<line x1="{a[0]:.0f}" y1="{a[1]:.0f}" x2="{b[0]:.0f}" y2="{b[1]:.0f}" stroke="#d6dbe3"/>')
    a, b = iso(0, g, 0, ox, oy), iso(360, g, 0, ox, oy); add(f'<line x1="{a[0]:.0f}" y1="{a[1]:.0f}" x2="{b[0]:.0f}" y2="{b[1]:.0f}" stroke="#d6dbe3"/>')
X, Y, Wd, Dp = 100, 100, 80, 80
# token pegs
for k in range(6):
    box(X + 8 + k * 12, Y + 36, 0, 7, 7, 34, '#5a87b8', ox, oy)
z = 52
layers = [('Embedding  27 x 16', '#8fb8de', 18, 1.0), ('RMSNorm', '#c9c9c9', 8, 0.45), ('Attention (1 head)', '#e8a87c', 26, 1.0),
          ('RMSNorm', '#c9c9c9', 8, 0.45), ('MoE: router + 4 experts', '#c49be0', 30, 1.0), ('mHC mixer, 4 streams', '#f2d16b', 10, 1.0),
          ('Head  16 x 27', '#8fb8de', 18, 1.0)]
pos = {}
for n, c, h0, op in layers:
    h = h0 * 1.8
    if n.startswith('MoE'):
        box(X + 20, Y + 20, z, 40, 40, h, c, ox, oy)  # router cone stand-in
        for i, (dx, dy) in enumerate(((-20, 27), (27, -20), (74, 27), (27, 74))):
            lit = i in (0, 2)
            box(X + dx, Y + dy, z + 8, 26, 26, 30, '#d9b8f0' if not lit else '#a35fd0', ox, oy, stroke='#6a3d8c' if lit else '#999')
    else:
        box(X, Y, z, Wd, Dp, h, c, ox, oy, op, '#333' if op == 1 else '#999')
    pos[n] = z + h / 2
    z += h + 34
# mHC prongs (4 streams) up the back corner
for k in range(4):
    a = iso(X + Wd + 8 + k * 7, Y - 8, 22, ox, oy); b = iso(X + Wd + 8 + k * 7, Y - 8, z - 6, ox, oy)
    add(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="#c9a227" stroke-width="3"/>')
# LoRA sleeve on attention
za = 52 + 18*1.8 + 34 + 8*1.8 + 34
box(X - 6, Y - 6, za + 10, Wd + 12, Dp + 12, 10, '#f08a8a', ox, oy, 0.7)
# memory drum at the side
mx, my = iso(X - 70, Y + 60, pos['MoE: router + 4 experts'], ox, oy)
add(f'<ellipse cx="{mx-40:.0f}" cy="{my-24:.0f}" rx="28" ry="12" fill="#a8dcd8" stroke="#333"/>')
add(f'<rect x="{mx-68:.0f}" y="{my-24:.0f}" width="56" height="44" fill="#7fc4bf" stroke="#333"/>')
add(f'<ellipse cx="{mx-40:.0f}" cy="{my+20:.0f}" rx="28" ry="12" fill="#6aaea9" stroke="#333"/>')
pm = iso(X, Y + 60, pos['MoE: router + 4 experts'], ox, oy)
add(f'<line x1="{mx-12:.0f}" y1="{my:.0f}" x2="{pm[0]:.0f}" y2="{pm[1]:.0f}" stroke="#2f7f79" stroke-width="4"/>')
# misfit ghost piece
gx, gy = iso(0, 290, 520, ox, oy)
box(0, 290, 520, 60, 60, 22, '#f08a8a', ox, oy, 0.35, '#c0392b', '5,4')
text(gx - 40, gy - 70, 'Expert LoRA: no fit here', 12, '#c0392b', weight='bold')
text(gx - 40, gy - 54, 'needs an MoE block', 11, '#c0392b')
# flow arrows
for (z0, z1, col, dx) in ((30, z - 10, '#e67e22', -14), (z - 10, 30, '#2e86de', -26)):
    a, b = iso(X + dx, Y + Dp + 30, z0, ox, oy), iso(X + dx, Y + Dp + 30, z1, ox, oy)
    add(f'<line x1="{a[0]:.1f}" y1="{a[1]:.1f}" x2="{b[0]:.1f}" y2="{b[1]:.1f}" stroke="{col}" stroke-width="3" marker-end="url(#ah{col[1:]})"/>')
add('<defs>' + ''.join(f'<marker id="ah{c}" markerWidth="8" markerHeight="8" refX="4" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#{c}"/></marker>' for c in ('e67e22', '2e86de')) + '</defs>')
# labels
for n in pos:
    p = iso(X + Wd, Y + Dp, pos[n], ox, oy)
    label(p[0], p[1], 820, p[1] - 30, n)
pt = iso(X + 50, Y + 43, 20, ox, oy); label(pt[0], pt[1], 820, pt[1] + 10, 'Token ids: pegs')
pl = iso(X - 6, Y + Dp + 6, za + 15, ox, oy); label(pl[0], pl[1], 250, pl[1] + 60, 'LoRA sleeve, rank 2 (trained)', '#c0392b')
text(mx - 100, my + 56, 'Memory drum', 12, '#2f7f79', weight='bold')
text(mx - 100, my + 71, 'plugs into a side socket', 11, '#2f7f79')
pp = iso(X + Wd + 20, Y - 8, z - 40, ox, oy); label(pp[0], pp[1], 300, 130, '4 residual streams (mHC prongs)', '#9a7d10')
text(250, 872, 'Gray, translucent = frozen.  Lit experts = top-2 for the token shown.  Sizes come from the recipe.', 12, '#555')

# right panel
add('<rect x="1006" y="56" width="382" height="830" rx="8" fill="#fff" stroke="#ccc"/>')
text(1020, 82, 'Recipe check', 15, weight='bold')
for i, (ok, s) in enumerate(((1, 'width 16 matches at every face'), (1, 'MoE: 4 experts, top-2'), (1, 'mHC: 4 streams, Sinkhorn 20 rounds'),
                             (0, 'expert LoRA needs an MoE block'))):
    col = '#27ae60' if ok else '#c0392b'
    add(f'<circle cx="1028" cy="{104 + i*22}" r="5" fill="{col}"/>'); text(1040, 108 + i * 22, s, 12, col)
text(1020, 210, 'Parameters  4,080 base  +  128 trained (LoRA)', 12)
text(1020, 240, 'Run: fine-tune, 64-token steps, Adam 0.01', 15, weight='bold')
# loss chart
cx0, cy0, cw, ch = 1030, 260, 330, 170
add(f'<rect x="{cx0}" y="{cy0}" width="{cw}" height="{ch}" fill="#fafafa" stroke="#ddd"/>')
import random
random.seed(3)
for col, base, name, yy in (('#e67e22', 0.15, 'this recipe', 0), ('#7f8c8d', 0.45, 'dense baseline', 1)):
    pts = []
    for i in range(60):
        v = base + (2.1 - base) * math.exp(-i / 9.0) + random.uniform(-0.04, 0.04)
        pts.append('%.1f,%.1f' % (cx0 + 8 + i * 5.3, cy0 + ch - 10 - v / 2.3 * (ch - 20)))
    add(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{col}" stroke-width="2"/>')
    add(f'<rect x="{cx0+200}" y="{cy0+14+yy*18}" width="12" height="3" fill="{col}"/>'); text(cx0 + 218, cy0 + 19 + yy * 18, name, 11)
text(cx0, cy0 + ch + 16, 'loss against step (illustrative curves)', 10, '#888')
text(1020, 480, 'Batch queue', 15, weight='bold')
rows = [('1', 'dense', 'done', '0.45'), ('2', 'MoE top-2', 'done', '0.21'), ('3', 'MoE + mHC', 'running 41/60', '0.18'),
        ('4', '+ memory drum', 'queued', ''), ('5', 'relu instead of gelu', 'queued', '')]
for i, r in enumerate(rows):
    y0 = 502 + i * 30
    add(f'<rect x="1020" y="{y0}" width="354" height="26" rx="4" fill="{"#fff6ea" if "running" in r[2] else "#f7f7f7"}" stroke="#e5e5e5"/>')
    box(0, 0, 0, 10, 10, 8, '#c49be0' if 'MoE' in r[1] else '#9ccc8a', 1034, y0 + 17)
    text(1052, y0 + 17, r[0] + '  ' + r[1], 12); text(1270, y0 + 17, r[2], 11, '#777'); text(1366, y0 + 17, r[3], 12, '#222', 'end')
text(1020, 680, 'Each row is a thumbnail of its stack; one', 11, '#666')
text(1020, 696, 'factor changes per row (one at a time), seeded,', 11, '#666')
text(1020, 712, 'and the CLI gives the same numbers.', 11, '#666')
add('</svg>')
open(out, 'w').write('\n'.join(S))
