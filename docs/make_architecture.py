'''
Draws the architecture diagram in the README.

    python docs/make_architecture.py docs/architecture.svg
'''

import sys

INK, MUTED, LINE = "#1c2127", "#59626e", "#3d4650"
DATA = ("#dce9f5", "#2b5a87")  # fill, stroke: data stores
MODEL = ("#dff0e6", "#3f7d5c")  # models / processing
SIM = ("#fdf6e7", "#c08a3e")  # simulator steps
OUT = ("#ece6f3", "#6b5a94")  # outputs
SANS = "'Source Sans 3', -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
W, H = 1240, 640
out = []
add = out.append


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, t, size=12, fill=INK, weight=400, anchor="middle", family=SANS, extra=""):
    add(
        f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}"{extra}>{esc(t)}</text>'
    )


def label_block(cx, y, title, lines, code=None):
    '''Centred bold title, optional monospace line, then body lines.'''
    text(cx, y, title, 14, INK, 700)
    y += 17
    if code:
        text(cx, y, code, 11, MUTED, family=MONO)
        y += 18
    else:
        y += 2
    for line in lines:
        text(cx, y, line, 12, INK)
        y += 16


def cylinder(x, y, w, h, style, title, lines):
    fill, stroke = style
    ry = 13
    add(
        f'<path d="M{x},{y + ry} V{y + h - ry} A{w / 2},{ry} 0 0 0 {x + w},{y + h - ry} V{y + ry}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
    )
    add(
        f'<ellipse cx="{x + w / 2}" cy="{y + ry}" rx="{w / 2}" ry="{ry}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
    )
    label_block(x + w / 2, y + 2 * ry + 26, title, lines)


def process(x, y, w, h, style, title, lines, code=None, radius=8):
    fill, stroke = style
    add(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
    )
    label_block(x + w / 2, y + 26, title, lines, code)


def document(x, y, w, h, style, title, lines, code):
    fill, stroke = style
    b = y + h - 12
    add(
        f'<path d="M{x},{y} H{x + w} V{b} Q{x + 0.75 * w},{b - 18} {x + 0.5 * w},{b} T{x},{b} Z" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
    )
    label_block(x + w / 2, y + 26, title, lines, code)


def browser(x, y, w, h, style, title, lines, code):
    fill, stroke = style
    add(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
    )
    add(f'<path d="M{x},{y + 20} H{x + w}" stroke="{stroke}" stroke-width="1.5"/>')
    for i in range(3):
        add(f'<circle cx="{x + 14 + 12 * i}" cy="{y + 10}" r="3" fill="{stroke}"/>')
    label_block(x + w / 2, y + 44, title, lines, code)


def connector(points, label=None, label_at=None):
    '''An arrow through the points, with an optional label written just above it.'''
    d = "M" + " L".join(f"{px},{py}" for px, py in points)
    add(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="1.5" marker-end="url(#arrow)"/>')
    if label:
        lx, ly = label_at
        for i, line in enumerate(label):
            text(lx, ly - 9 - 14 * (len(label) - 1 - i), line, 11.5, MUTED)


add(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="t d">'
)
add('<title id="t">card-risk architecture</title>')
add(
    '<desc id="d">Public card transactions feed a fraud model, and simulated applicants feed three underwriting '
    'models. Both feed a Monte Carlo credit policy simulator, which produces reports, a model comparison and '
    'an interactive dashboard.</desc>'
)
add(
    f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" '
    f'orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{LINE}"/></marker></defs>'
)
add(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
text(30, 40, "card-risk architecture", 20, INK, 700, "start")
text(
    30,
    62,
    "Two models feed a Monte Carlo credit policy simulator. Everything is simulated except the public card transactions.",
    13,
    MUTED,
    anchor="start",
)

DX, DW = 30, 220
MX, MW = 300, 240
SX, SW = 660, 270
OX, OW = 1000, 220

##### Fraud row #####
cylinder(
    DX,
    104,
    DW,
    136,
    DATA,
    "Card transactions",
    ["786,363 public transactions,", "1.6% fraud; downloaded by the", "pipeline, not stored here"],
)
process(
    MX,
    115,
    MW,
    114,
    MODEL,
    "Fraud model",
    [
        "About 100 leak-free history and",
        "velocity features, then XGBoost;",
        "tested on the most recent month",
    ],
    "card_risk.fraud",
)
connector([(DX + DW, 172), (MX, 172)])
connector([(MX + MW, 172), (SX, 172)], ["share of fraud", "dollars caught"], ((MX + MW + SX) / 2, 172))

##### Underwriting row #####
cylinder(
    DX,
    296,
    DW,
    158,
    DATA,
    "Simulated applicants",
    [
        "200,000 applications in 24",
        "monthly vintages. True risk is",
        "known (linear or nonlinear);",
        "only booked ones have outcomes",
    ],
)
process(
    MX,
    305,
    MW,
    140,
    MODEL,
    "Underwriting models",
    [
        "Logistic regression, random forest",
        "and XGBoost, trained on booked",
        "accounts, tested out of time;",
        "tree models keep risk monotone",
    ],
    "card_risk.underwriting",
)
connector([(DX + DW, 375), (MX, 375)])
connector(
    [(MX + MW, 375), (SX, 375)],
    ["scores for 50,036", "recent applicants"],
    ((MX + MW + SX) / 2, 375),
)

##### Simulator container #####
fill, stroke = SIM
add(
    f'<rect x="{SX}" y="96" width="{SW}" height="424" rx="8" fill="#ffffff" stroke="{stroke}" stroke-width="1.5"/>'
)
add(
    f'<path d="M{SX},{130} V104 Q{SX},96 {SX + 8},96 H{SX + SW - 8} Q{SX + SW},96 {SX + SW},104 V130 Z" fill="{stroke}"/>'
)
text(SX + SW / 2, 118, "Credit policy simulator", 14, "#ffffff", 700)
text(SX + SW / 2, 149, "card_risk.simulator", 11, MUTED, family=MONO)
steps = [
    ("Credit policy", ["line and APR per score decile,", "plus an approve threshold"]),
    ("Economy", ["boom, benign, minor recession or", "recession; random macro paths"]),
    ("Loss forecast", ["quarterly default probability by", "account age and lagged macro"]),
    ("Cash flows", ["interest, interchange, losses and", "funding give NPV and metrics"]),
]
y = 160
for i, (title, lines) in enumerate(steps):
    add(
        f'<rect x="{SX + 18}" y="{y}" width="{SW - 36}" height="62" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
    )
    text(SX + SW / 2, y + 21, title, 13, INK, 700)
    text(SX + SW / 2, y + 38, lines[0], 12)
    text(SX + SW / 2, y + 53, lines[1], 12)
    if i < len(steps) - 1:
        connector([(SX + SW / 2, y + 62), (SX + SW / 2, y + 78)])
    y += 78
text(SX + SW / 2, 490, "Decisions use the model's score;", 11.5, MUTED, extra=' font-style="italic"')
text(SX + SW / 2, 505, "outcomes use the true risk.", 11.5, MUTED, extra=' font-style="italic"')

##### Outputs #####
document(
    OX,
    96,
    OW,
    124,
    OUT,
    "Reports",
    ["one policy across 1,000 random", "economies; 2,000 random", "policies in each scenario"],
    "make simulator",
)
document(
    OX,
    246,
    OW,
    124,
    OUT,
    "Model comparison",
    ["each model's NPV on the same", "economies, repeated on", "5 simulated portfolios"],
    "make compare",
)
browser(
    OX,
    396,
    OW,
    124,
    OUT,
    "Dashboard",
    ["set a policy; see where it lands", "among random policies and", "across scenarios"],
    "make dashboard",
)
for cy in (152, 302, 458):
    connector([(SX + SW, cy), (OX, cy)])

##### Legend #####
add(f'<path d="M30,548 H{W - 30}" stroke="#e2e5e9"/>')
ly = 566
cylinder_x = 30
add(
    f'<path d="M{cylinder_x},{ly + 5} V{ly + 21} A14,5 0 0 0 {cylinder_x + 28},{ly + 21} V{ly + 5}" fill="{DATA[0]}" stroke="{DATA[1]}" stroke-width="1.5"/>'
)
add(
    f'<ellipse cx="{cylinder_x + 14}" cy="{ly + 5}" rx="14" ry="5" fill="{DATA[0]}" stroke="{DATA[1]}" stroke-width="1.5"/>'
)
text(68, ly + 19, "Data", 12, INK, anchor="start")
add(
    f'<rect x="126" y="{ly + 2}" width="34" height="22" rx="6" fill="{MODEL[0]}" stroke="{MODEL[1]}" stroke-width="1.5"/>'
)
text(170, ly + 19, "Models", 12, INK, anchor="start")
add(
    f'<rect x="240" y="{ly + 2}" width="34" height="22" rx="6" fill="{SIM[0]}" stroke="{SIM[1]}" stroke-width="1.5"/>'
)
text(284, ly + 19, "Simulator step", 12, INK, anchor="start")
add(
    f'<path d="M392,{ly + 2} H426 V{ly + 21} Q417.5,{ly + 15} 409,{ly + 21} T392,{ly + 21} Z" fill="{OUT[0]}" stroke="{OUT[1]}" stroke-width="1.5"/>'
)
text(436, ly + 19, "What you run and see", 12, INK, anchor="start")
add(f'<path d="M588,{ly + 13} L622,{ly + 13}" stroke="{LINE}" stroke-width="1.5" marker-end="url(#arrow)"/>')
text(632, ly + 19, "Data flow", 12, INK, anchor="start")
text(
    30,
    618,
    "One tested Python package (src/card_risk). Every stage is a Makefile command, configured by configs/default.yaml. "
    "Notebooks: 01 fraud, 02 underwriting and simulator.",
    12,
    MUTED,
    anchor="start",
)
add("</svg>")
open(sys.argv[1], "w").write("\n".join(out) + "\n")
