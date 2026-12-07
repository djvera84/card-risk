'''
Draws the architecture diagram in the README.

    python docs/make_architecture.py docs/architecture.svg

The top half shows the system: data, the machine learning models, the Monte Carlo credit
policy simulator and what you run from it. The bottom half shows how the live demo at
simulator.danieljvera.com is served.
'''

import sys

INK, MUTED, LINE, RULE = "#1c2127", "#59626e", "#3d4650", "#e2e5e9"
DATA = ("#dce9f5", "#2b5a87")  # fill, stroke: data stores
MODEL = ("#dff0e6", "#3f7d5c")  # machine learning models
SIM = ("#fdf6e7", "#c08a3e")  # simulator steps
OUT = ("#ece6f3", "#6b5a94")  # what you run and see
HOST = ("#f4f5f7", "#59626e")  # hosting
CLOUDFLARE, AWS = "#d9730d", "#232f3e"
SANS = "'Source Sans 3', -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
W, H = 1240, 946
out = []
add = out.append


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, t, size=12, fill=INK, weight=400, anchor="middle", family=SANS, extra=""):
    add(
        f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" '
        f'fill="{fill}" text-anchor="{anchor}"{extra}>{esc(t)}</text>'
    )


def caps(x, y, t, fill=MUTED, anchor="start", size=11):
    text(x, y, t, size, fill, 700, anchor, extra=' letter-spacing="1.5"')


def label_block(cx, y, title, lines, code=None, size=12):
    '''Centred bold title, optional monospace line, then body lines.'''
    text(cx, y, title, 14, INK, 700)
    y += 17
    if code:
        text(cx, y, code, 11, MUTED, family=MONO)
        y += 18
    else:
        y += 2
    for line in lines:
        text(cx, y, line, size, INK)
        y += 16


def rect(x, y, w, h, style, radius=8, dashed=False, width=1.5):
    fill, stroke = style
    dash = ' stroke-dasharray="6 4"' if dashed else ""
    add(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{radius}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{width}"{dash}/>'
    )


def cylinder(x, y, w, h, style, tag, title, lines):
    fill, stroke = style
    ry = 13
    add(
        f'<path d="M{x},{y + ry} V{y + h - ry} A{w / 2},{ry} 0 0 0 {x + w},{y + h - ry} V{y + ry}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
    )
    add(
        f'<ellipse cx="{x + w / 2}" cy="{y + ry}" rx="{w / 2}" ry="{ry}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="1.5"/>'
    )
    caps(x + w / 2, y + 2 * ry + 18, tag, stroke, "middle", 10)
    label_block(x + w / 2, y + 2 * ry + 38, title, lines)


def process(x, y, w, h, style, title, lines, code=None):
    rect(x, y, w, h, style)
    label_block(x + w / 2, y + 26, title, lines, code)


def document(x, y, w, h, style, title, lines, code):
    fill, stroke = style
    b = y + h - 12
    add(
        f'<path d="M{x},{y} H{x + w} V{b} Q{x + 0.75 * w},{b - 18} {x + 0.5 * w},{b} T{x},{b} Z" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
    )
    label_block(x + w / 2, y + 26, title, lines, code)


def browser(x, y, w, h, style, title, lines, code=None):
    fill, stroke = style
    rect(x, y, w, h, style, radius=6)
    add(f'<path d="M{x},{y + 20} H{x + w}" stroke="{stroke}" stroke-width="1.5"/>')
    for i in range(3):
        add(f'<circle cx="{x + 14 + 12 * i}" cy="{y + 10}" r="3" fill="{stroke}"/>')
    label_block(x + w / 2, y + 44, title, lines, code)


def container(x, y, w, h, color, title, fill="#ffffff"):
    '''A titled box that holds other shapes.'''
    add(
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{color}" '
        f'stroke-width="1.5"/>'
    )
    add(
        f'<path d="M{x},{y + 34} V{y + 8} Q{x},{y} {x + 8},{y} H{x + w - 8} Q{x + w},{y} {x + w},{y + 8} '
        f'V{y + 34} Z" fill="{color}"/>'
    )
    text(x + w / 2, y + 22, title, 14, "#ffffff", 700)


def connector(points, label=None, label_at=None):
    '''An arrow through the points, with an optional label written just above it.'''
    d = "M" + " L".join(f"{px},{py}" for px, py in points)
    add(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="1.5" marker-end="url(#arrow)"/>')
    if label:
        lx, ly = label_at
        for i, line in enumerate(label):
            text(lx, ly - 9 - 14 * (len(label) - 1 - i), line, 11.5, MUTED)


add(
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
    'role="img" aria-labelledby="t d">'
)
add('<title id="t">card-risk architecture</title>')
add(
    '<desc id="d">Public card transactions feed a fraud model, and synthetic applicants feed three '
    "underwriting models. Both feed a Monte Carlo credit policy simulator, which repeats random economic "
    "draws to produce a distribution of NPV, shown in reports, a model comparison and a dashboard. The live "
    "dashboard runs on an AWS server reached through Cloudflare at simulator.danieljvera.com.</desc>"
)
add(
    '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" '
    f'orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="{LINE}"/></marker></defs>'
)
add(f'<rect width="{W}" height="{H}" fill="#ffffff"/>')
text(30, 40, "card-risk architecture", 20, INK, 700, "start")
text(
    30,
    62,
    "Two sets of machine learning models feed a Monte Carlo credit policy simulator. "
    "Everything is synthetic except the public card transactions.",
    13,
    MUTED,
    anchor="start",
)

DX, DW = 30, 210
MX, MW = 285, 225
SX, SW = 590, 340
OX, OW = 1000, 210
caps(DX, 90, "DATA")
caps(MX, 90, "MACHINE LEARNING MODELS")
caps(SX, 90, "SIMULATION")
caps(OX, 90, "WHAT YOU RUN")

##### Fraud row #####
cylinder(
    DX,
    102,
    DW,
    140,
    DATA,
    "PUBLIC DATA",
    "Card transactions",
    ["786,363 transactions, 1.6% fraud;", "downloaded, not stored here"],
)
process(
    MX,
    115,
    MW,
    114,
    MODEL,
    "Fraud model",
    ["XGBoost on about 100 leak-free", "history and velocity features;", "tested on the most recent month"],
    "card_risk.fraud",
)
connector([(DX + DW, 172), (MX, 172)])
connector([(MX + MW, 172), (SX, 172)], ["fraud loss", "rate"], ((MX + MW + SX) / 2, 172))

##### Underwriting row #####
cylinder(
    DX,
    300,
    DW,
    178,
    DATA,
    "SYNTHETIC DATA",
    "Applicant database",
    [
        "200,000 simulated applications",
        "in 24 monthly vintages. True risk",
        "is known (linear or nonlinear);",
        "only booked ones have outcomes",
    ],
)
process(
    MX,
    312,
    MW,
    156,
    MODEL,
    "Underwriting models",
    [
        "Logistic regression, random forest",
        "and XGBoost, trained on booked",
        "accounts, tested out of time;",
        "tree models keep risk monotone.",
        "They score 50,036 applicants",
    ],
    "card_risk.underwriting",
)
connector([(DX + DW, 390), (MX, 390)])
connector([(MX + MW, 390), (SX, 390)], ["applicant", "scores"], ((MX + MW + SX) / 2, 390))

##### Simulator: one policy in, a Monte Carlo loop, a distribution out #####
container(SX, 100, SW, 496, SIM[1], "Credit policy simulator")
text(SX + SW / 2, 153, "card_risk.simulator", 11, MUTED, family=MONO)
CX = SX + SW / 2

rect(SX + 18, 162, SW - 36, 50, SIM)
text(CX, 182, "Credit policy", 13, INK, 700)
text(CX, 200, "line and APR per score decile, approve threshold", 12)
connector([(CX, 212), (CX, 228)])

# The loop: every pass draws one random economy and records one NPV.
rect(SX + 12, 228, SW - 24, 250, ("#ffffff", SIM[1]), dashed=True)
caps(SX + 24, 247, "MONTE CARLO", SIM[1])
text(SX + 134, 247, "repeat for every random draw", 11.5, MUTED, anchor="start")
STEP_X, STEP_W = SX + 26, SW - 86
steps = [
    ("Draw an economy", "one of four scenarios, random macro path"),
    ("Forecast losses", "quarterly default rates from the economy"),
    ("Project cash flows", "revenue minus losses and costs gives NPV"),
]
step_y = [258, 322, 386]
for (title, line), y in zip(steps, step_y, strict=True):
    rect(STEP_X, y, STEP_W, 50, SIM)
    text(STEP_X + STEP_W / 2, y + 20, title, 13, INK, 700)
    text(STEP_X + STEP_W / 2, y + 38, line, 11.5)
for y in step_y[:-1]:
    connector([(STEP_X + STEP_W / 2, y + 50), (STEP_X + STEP_W / 2, y + 64)])
# The arrow back to the top is what makes it a loop.
LOOP_X = STEP_X + STEP_W + 26
LOOP_MID = (step_y[0] + step_y[2]) / 2 + 25
connector(
    [
        (STEP_X + STEP_W, step_y[2] + 25),
        (LOOP_X, step_y[2] + 25),
        (LOOP_X, step_y[0] + 25),
        (STEP_X + STEP_W, step_y[0] + 25),
    ]
)
text(
    LOOP_X + 15,
    LOOP_MID,
    "next draw",
    11.5,
    MUTED,
    extra=f' transform="rotate(-90 {LOOP_X + 15} {LOOP_MID})"',
)
text(CX, 452, "1,000 random economies for one policy,", 11.5, MUTED)
text(CX, 467, "or 2,000 random policies in one economy", 11.5, MUTED)
connector([(CX, 478), (CX, 494)])

# What comes out is a distribution, not one number.
rect(SX + 18, 494, SW - 36, 56, SIM)
for i, height in enumerate([6, 13, 24, 34, 28, 17, 9, 4]):
    add(
        f'<rect x="{SX + 34 + 9 * i}" y="{540 - height}" width="7" height="{height}" fill="{SIM[1]}" '
        'opacity="0.75"/>'
    )
add(f'<path d="M{SX + 30},540 H{SX + 110}" stroke="{SIM[1]}" stroke-width="1.2"/>')
text(SX + 126, 517, "NPV distribution", 13, INK, 700, "start")
text(SX + 126, 535, "mean, 5th percentile, chance of loss", 12, INK, anchor="start")
text(
    CX,
    572,
    "Decisions use the model's score; outcomes use the true risk.",
    11.5,
    MUTED,
    extra=' font-style="italic"',
)

##### What you run #####
document(
    OX,
    100,
    OW,
    130,
    OUT,
    "Reports",
    ["one policy across 1,000 random", "economies; 2,000 random", "policies in each scenario"],
    "make simulator",
)
document(
    OX,
    283,
    OW,
    130,
    OUT,
    "Model comparison",
    ["each model's NPV on the same", "economies, repeated on", "5 synthetic portfolios"],
    "make compare",
)
browser(
    OX,
    466,
    OW,
    130,
    OUT,
    "Dashboard",
    ["set a policy; see where it lands", "among random policies and", "across scenarios"],
    "make dashboard",
)
for cy in (165, 348, 531):
    connector([(SX + SW, cy), (OX, cy)])

##### How the live demo is served #####
add(f'<path d="M30,626 H{W - 30}" stroke="{RULE}"/>')
caps(30, 652, "HOW THE LIVE DEMO IS SERVED")
text(
    262,
    652,
    "The dashboard above runs on one small server. Visitors reach it at the same address, with no redirect.",
    12,
    MUTED,
    anchor="start",
)
ROW = 752  # centre line of the hosting row

browser(
    30,
    ROW - 52,
    190,
    104,
    HOST,
    "Visitor's browser",
    ["the address stays the same"],
    "simulator.danieljvera.com",
)
connector([(220, ROW), (270, ROW)], ["HTTPS"], (245, ROW))

container(270, ROW - 82, 240, 164, CLOUDFLARE, "Cloudflare")
text(390, ROW - 30, "owns the address, serves HTTPS", 12)
rect(288, ROW - 14, 204, 78, ("#fdf0e2", CLOUDFLARE))
text(390, ROW + 10, "Cloudflare Tunnel", 13, INK, 700)
text(390, ROW + 28, "an encrypted link the server", 12)
text(390, ROW + 44, "opens outward to Cloudflare", 12)
container(570, ROW - 82, 440, 164, AWS, "AWS (us-east-2), defined in Terraform")
rect(588, ROW - 36, 252, 104, ("#ffffff", AWS))
# Drawn after the AWS box so the arrow into the server is not hidden behind it.
connector([(510, ROW), (588, ROW)], ["tunnel"], (540, ROW))
text(714, ROW - 14, "EC2 server, always on", 13, INK, 700)
text(714, ROW + 4, "hosting/aws", 11, MUTED, family=MONO)
text(714, ROW + 22, "runs the Streamlit dashboard (app.py)", 12)
text(714, ROW + 38, "and the tunnel client; accepts no", 12)
text(714, ROW + 54, "inbound connections and has no SSH", 12)
# Parameter Store as a small data store inside AWS.
PX, PY, PW, PH = 868, ROW - 34, 124, 100
add(
    f'<path d="M{PX},{PY + 10} V{PY + PH - 10} A{PW / 2},10 0 0 0 {PX + PW},{PY + PH - 10} V{PY + 10}" '
    f'fill="{HOST[0]}" stroke="{AWS}" stroke-width="1.5"/>'
)
add(
    f'<ellipse cx="{PX + PW / 2}" cy="{PY + 10}" rx="{PW / 2}" ry="10" fill="{HOST[0]}" stroke="{AWS}" '
    'stroke-width="1.5"/>'
)
text(PX + PW / 2, PY + 42, "Parameter Store", 12.5, INK, 700)
text(PX + PW / 2, PY + 59, "tunnel token,", 12)
text(PX + PW / 2, PY + 75, "encrypted", 12)
connector([(PX, ROW + 16), (840, ROW + 16)])

process(1050, ROW - 52, 160, 104, HOST, "GitHub", ["the server pulls the", "latest main"], "make deploy")
connector([(1050, ROW), (1010, ROW)])

##### Legend #####
add(f'<path d="M30,866 H{W - 30}" stroke="{RULE}"/>')
ly = 880
add(
    f'<path d="M30,{ly + 5} V{ly + 21} A14,5 0 0 0 58,{ly + 21} V{ly + 5}" fill="{DATA[0]}" stroke="{DATA[1]}" '
    'stroke-width="1.5"/>'
)
add(f'<ellipse cx="44" cy="{ly + 5}" rx="14" ry="5" fill="{DATA[0]}" stroke="{DATA[1]}" stroke-width="1.5"/>')
text(68, ly + 19, "Data", 12, INK, anchor="start")
legend = [
    (118, MODEL, False, "Machine learning model"),
    (306, SIM, False, "Simulator step"),
    (444, ("#ffffff", SIM[1]), True, "Monte Carlo loop"),
    (706, HOST, False, "Hosting"),
]
for x, style, dashed, label in legend:
    rect(x, ly + 2, 34, 22, style, radius=6, dashed=dashed)
    text(x + 44, ly + 19, label, 12, INK, anchor="start")
add(
    f'<path d="M596,{ly + 2} H630 V{ly + 21} Q621.5,{ly + 15} 613,{ly + 21} T596,{ly + 21} Z" fill="{OUT[0]}" '
    f'stroke="{OUT[1]}" stroke-width="1.5"/>'
)
text(640, ly + 19, "Output", 12, INK, anchor="start")
add(f'<path d="M804,{ly + 13} L838,{ly + 13}" stroke="{LINE}" stroke-width="1.5" marker-end="url(#arrow)"/>')
text(848, ly + 19, "Data flow", 12, INK, anchor="start")
text(
    30,
    930,
    "One tested Python package (src/card_risk). Every stage is a Makefile command, configured by "
    "configs/default.yaml. Notebooks: 01 fraud, 02 underwriting and simulator.",
    12,
    MUTED,
    anchor="start",
)
add("</svg>")
with open(sys.argv[1], "w") as f:
    f.write("\n".join(out) + "\n")
