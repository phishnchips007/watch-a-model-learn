"""Drawing briefs. Each brief is plain text plus checks on the shapes that come out.

A shape is a dict: circle {k,x,y,r,c} with a centre, or rect {k,x,y,w,h,c} with a top-left corner.
The canvas is 100 x 100 and y grows downwards.
Every brief also has a reference drawing, used to prove the checks can be passed.
"""
from math import cos, hypot, pi, sin

RULES = """You draw pictures by writing Python. The canvas is 100 by 100. (0, 0) is the top-left corner and y grows downwards.

Two functions already exist. Call them directly and do not define them yourself:
circle(x, y, r, color)      # x, y is the centre
rect(x, y, w, h, color)     # x, y is the top-left corner

Rules: keep every shape fully inside the canvas, draw nothing extra, and never completely cover a shape with a later one.
Write colours as plain names, such as "red". Make sure your code actually runs the drawing calls.
Reply with one Python code block and nothing else. You may use loops and the math module.

Example brief: Draw a black square with a white circle in the middle of it.
```python
rect(20, 20, 60, 60, "black")
circle(50, 50, 15, "white")
```"""

TOL = 0.75


def near(a, b, tol=TOL):
    return abs(a - b) <= tol


def same(vals, tol=TOL):
    return max(vals) - min(vals) <= tol


def steps(vals):
    return [b - a for a, b in zip(vals, vals[1:])]


def C(x, y, r, c):
    return dict(k="circle", x=x, y=y, r=r, c=c)


def R(x, y, w, h, c):
    return dict(k="rect", x=x, y=y, w=w, h=h, c=c)


def box(s):
    if s["k"] == "circle":
        return s["x"] - s["r"], s["y"] - s["r"], s["x"] + s["r"], s["y"] + s["r"]
    return s["x"], s["y"], s["x"] + s["w"], s["y"] + s["h"]


def gap(a, b):
    """Space between two circles. Zero means touching, negative means overlapping."""
    return hypot(a["x"] - b["x"], a["y"] - b["y"]) - a["r"] - b["r"]


def only(kind, n, color=None):
    return lambda s: len(s) == n and all(q["k"] == kind and (color is None or q["c"] == color) for q in s)


def covers(top, low):
    """True when `top` completely hides `low`."""
    a, b, c, d = box(low)
    if top["k"] == "rect":
        A, B, C_, D = box(top)
        return A <= a and B <= b and C_ >= c and D >= d
    if low["k"] == "circle":
        return hypot(top["x"] - low["x"], top["y"] - low["y"]) + low["r"] <= top["r"]
    return all(hypot(x - top["x"], y - top["y"]) <= top["r"] for x in (a, c) for y in (b, d))


def inside(s):
    return all(box(q)[0] >= -0.01 and box(q)[1] >= -0.01 and box(q)[2] <= 100.01 and box(q)[3] <= 100.01 for q in s)


def visible(s):
    return not any(covers(t, q) for i, q in enumerate(s) for t in s[i + 1:])


# Rules given to the model in every brief, checked in every brief.
COMMON = [("inside the canvas", inside), ("nothing hidden", visible)]
xs = lambda s: sorted(s, key=lambda q: q["x"])
ys = lambda s: sorted(s, key=lambda q: q["y"])


def row(n, c):
    r = 90 / n / 2 - 2
    return (f"Draw {n} {c} circles in a horizontal row. They are all the same size, evenly spaced, and do not touch.",
            [(f"{n} {c} circles", only("circle", n, c)),
             ("same size", lambda s: same([q["r"] for q in s])),
             ("level", lambda s: same([q["y"] for q in s])),
             ("evenly spaced", lambda s: same(steps([q["x"] for q in xs(s)]))),
             ("not touching", lambda s: all(gap(a, b) > 0.2 for a, b in zip(xs(s), xs(s)[1:])))],
            [C(5 + 90 / n * (i + .5), 50, r, c) for i in range(n)])


def growing(n, c):
    rs = [2 + i for i in range(1, n + 1)]
    x, ref = 5, []
    for r in rs:
        ref.append(C(x + r, 50, r, c)); x += 2 * r
    return (f"Draw {n} {c} circles in a horizontal row with their centres level. From left to right each one is bigger than the last, and each just touches the next.",
            [(f"{n} {c} circles", only("circle", n, c)),
             ("level", lambda s: same([q["y"] for q in s])),
             ("each one bigger", lambda s: all(d > 0.4 for d in steps([q["r"] for q in xs(s)]))),
             ("each touches the next", lambda s: all(near(gap(a, b), 0) for a, b in zip(xs(s), xs(s)[1:])))],
            ref)


def snowman(n, c):
    rs = [5 + 3 * i for i in range(n)]
    y, ref = 4, []
    for r in rs:
        ref.append(C(50, y + r, r, c)); y += 2 * r
    return (f"Draw a snowman from {n} {c} circles stacked vertically. The biggest is at the bottom, each one above is smaller, and each just touches the one below.",
            [(f"{n} {c} circles", only("circle", n, c)),
             ("lined up", lambda s: same([q["x"] for q in s])),
             ("biggest at the bottom", lambda s: all(d > 0.4 for d in steps([q["r"] for q in ys(s)]))),
             ("each touches the next", lambda s: all(near(gap(a, b), 0) for a, b in zip(ys(s), ys(s)[1:])))],
            ref)


def lattice(s, rows, cols):
    X = sorted(q["x"] for q in s); Y = sorted(q["y"] for q in s)
    cx = [X[i * rows:(i + 1) * rows] for i in range(cols)]; cy = [Y[i * cols:(i + 1) * cols] for i in range(rows)]
    if not all(same(g) for g in cx + cy):
        return None
    cells = {(min(range(cols), key=lambda i: abs(cx[i][0] - q["x"])), min(range(rows), key=lambda i: abs(cy[i][0] - q["y"]))) for q in s}
    return ([g[0] for g in cx], [g[0] for g in cy]) if len(cells) == rows * cols else None


def grid(rows, cols, c):
    p = 90 / max(rows, cols); w = p - 4
    def even(s):
        g = lattice(s, rows, cols)
        d = steps(g[0]) + steps(g[1]) if g else []
        return bool(g) and same(d)
    return (f"Draw a grid of {c} squares with {rows} rows and {cols} columns. All squares are the same size, with the same gap between neighbours across and down.",
            [(f"{rows * cols} {c} squares", lambda s: only("rect", rows * cols, c)(s) and all(near(q["w"], q["h"], .1) for q in s)),
             ("same size", lambda s: same([q["w"] for q in s])),
             ("even grid", even),
             ("gaps between squares", lambda s: (g := lattice(s, rows, cols)) is not None and all(d > s[0]["w"] + 0.2 for d in steps(g[0]) + steps(g[1])))],
            [R(5 + p * j, 5 + p * i, w, w, c) for i in range(rows) for j in range(cols)])


def target(n, a, b):
    return (f"Draw a target: {n} circles sharing the same centre, each smaller than the one before. The largest is {a}, and the colours alternate {a}, {b}, {a} and so on.",
            [(f"{n} circles", only("circle", n)),
             ("same centre", lambda s: same([q["x"] for q in s]) and same([q["y"] for q in s])),
             ("every ring shows", lambda s: all(d < -0.9 for d in steps([q["r"] for q in s]))),
             ("colours alternate", lambda s: [q["c"] for q in sorted(s, key=lambda q: -q["r"])] == [(a, b)[i % 2] for i in range(n)])],
            [C(50, 50, 45 - 45 / n * i, (a, b)[i % 2]) for i in range(n)])


def stairs(n, c):
    w = 90 / n
    return (f"Draw a staircase of {n} {c} rectangles standing on the same ground line. They have equal widths, sit side by side with no gaps, and each is taller than the one to its left by the same amount.",
            [(f"{n} {c} rectangles", only("rect", n, c)),
             ("same width", lambda s: same([q["w"] for q in s])),
             ("same ground line", lambda s: same([q["y"] + q["h"] for q in s])),
             ("side by side", lambda s: all(near(p["x"] + p["w"], q["x"]) for p, q in zip(xs(s), xs(s)[1:]))),
             ("even steps up", lambda s: (d := steps([q["h"] for q in xs(s)])) and min(d) > 0.9 and same(d))],
            [R(5 + w * i, 95 - 80 / n * (i + 1), w, 80 / n * (i + 1), c) for i in range(n)])


def ring(n, a, b):
    def on_ring(s):
        d = [hypot(q["x"] - s_[0]["x"], q["y"] - s_[0]["y"]) for s_ in [[q for q in s if q["c"] == a]] if len(s_) == 1 for q in s if q["c"] == b]
        return len(d) == n and same(d) and min(d) > 1
    def even(s):
        from math import atan2
        m = [q for q in s if q["c"] == a]; o = [q for q in s if q["c"] == b]
        if len(m) != 1 or len(o) != n: return False
        t = sorted(atan2(q["y"] - m[0]["y"], q["x"] - m[0]["x"]) for q in o)
        return same(steps(t) + [t[0] + 2 * pi - t[-1]], 0.06)
    return (f"Draw a flower: one {a} circle in the middle and {n} {b} circles of equal size spaced evenly around it, all the same distance from the middle. No circles overlap.",
            [(f"1 {a} and {n} {b} circles", lambda s: len(s) == n + 1 and all(q["k"] == "circle" for q in s) and sum(q["c"] == a for q in s) == 1 and sum(q["c"] == b for q in s) == n),
             ("equal petals", lambda s: same([q["r"] for q in s if q["c"] == b] or [0, 99])),
             ("same distance out", on_ring), ("evenly around", even),
             ("no overlaps", lambda s: all(gap(p, q) > -0.3 for i, p in enumerate(s) for q in s[i + 1:]))],
            [C(50, 50, 9, a)] + [C(50 + 32 * cos(2 * pi * i / n), 50 + 32 * sin(2 * pi * i / n), 9, b) for i in range(n)])


def checker(n, a, b):
    w = 80 / n
    def board(s):
        g = lattice(s, n, n)
        return bool(g) and all(near(d, s[0]["w"], .3) for d in steps(g[0]) + steps(g[1]))
    def alternate(s):
        g = lattice(s, n, n)
        if not g: return False
        i = lambda v, L: min(range(n), key=lambda j: abs(L[j] - v))
        par = {(i(q["x"], g[0]) + i(q["y"], g[1])) % 2: set() for q in s}
        for q in s: par[(i(q["x"], g[0]) + i(q["y"], g[1])) % 2].add(q["c"])
        return par.get(0) == {a} and par.get(1) == {b}
    return (f"Draw a {n} by {n} checkerboard of equal squares with no gaps. The top-left square is {a} and the colours alternate between {a} and {b}.",
            [(f"{n * n} squares", lambda s: only("rect", n * n)(s) and all(near(q["w"], q["h"], .1) for q in s)),
             ("same size", lambda s: same([q["w"] for q in s], .3)), ("no gaps", board), ("colours alternate", alternate)],
            [R(10 + w * j, 10 + w * i, w, w, (a, b)[(i + j) % 2]) for i in range(n) for j in range(n)])


def house(wall, door, win):
    def pick(s, c): return [q for q in s if q["c"] == c]
    def door_ok(s):
        b, d = pick(s, wall), pick(s, door)
        return len(b) == len(d) == 1 and near(b[0]["x"] + b[0]["w"] / 2, d[0]["x"] + d[0]["w"] / 2) and near(b[0]["y"] + b[0]["h"], d[0]["y"] + d[0]["h"])
    def win_ok(s):
        b, w = pick(s, wall), xs(pick(s, win))
        return len(b) == 1 and len(w) == 2 and near(w[0]["y"], w[1]["y"]) and near(w[0]["w"], w[1]["w"]) and near(w[0]["h"], w[1]["h"]) and near(w[0]["x"] - b[0]["x"], b[0]["x"] + b[0]["w"] - w[1]["x"] - w[1]["w"])
    def within(s):
        b = pick(s, wall)
        return len(b) == 1 and all(box(q)[0] >= b[0]["x"] - .1 and box(q)[1] >= b[0]["y"] - .1 and box(q)[2] <= box(b[0])[2] + .1 and box(q)[3] <= box(b[0])[3] + .1 for q in s)
    def apart(s):
        o = [box(q) for q in s if q["c"] != wall]
        return all(p[2] <= q[0] + .1 or q[2] <= p[0] + .1 or p[3] <= q[1] + .1 or q[3] <= p[1] + .1 for i, p in enumerate(o) for q in o[i + 1:])
    return (f"Draw the front of a house using rectangles only: one {wall} wall, one {door} door centred on the bottom edge of the wall, and two matching {win} windows level with each other, the same distance from the left and right edges of the wall. The door and windows are inside the wall and do not overlap.",
            [("wall, door, two windows", lambda s: only("rect", 4)(s) and sorted(q["c"] for q in s) == sorted([wall, door, win, win])),
             ("door centred at the bottom", door_ok), ("windows match", win_ok), ("all inside the wall", within), ("no overlaps", apart)],
            [R(10, 30, 80, 60, wall), R(42, 60, 16, 30, door), R(20, 40, 14, 14, win), R(66, 40, 14, 14, win)])


def pyramid(n, c):
    r = 45 / n
    ref = [C(50 + (j - (n - 1 - i) / 2) * 2 * r, 95 - r - i * 2 * r * .87, r * .99, c) for i in range(n) for j in range(n - i)]
    def rows(s):
        o, g = sorted(s, key=lambda q: -q["y"]), []
        for q in o:
            if g and near(g[-1][0]["y"], q["y"], 1): g[-1].append(q)
            else: g.append([q])
        return g
    return (f"Draw a pyramid of {c} circles, all the same size: {n} in the bottom row, one fewer in each row above, and 1 at the top. Every row is centred on the same vertical line and no circles overlap.",
            [(f"{n * (n + 1) // 2} {c} circles", only("circle", n * (n + 1) // 2, c)),
             ("same size", lambda s: same([q["r"] for q in s], .3)),
             ("one fewer each row", lambda s: [len(g) for g in rows(s)] == list(range(n, 0, -1))),
             ("rows centred", lambda s: same([sum(q["x"] for q in g) / len(g) for g in rows(s)])),
             ("no overlaps", lambda s: all(gap(p, q) > -0.3 for i, p in enumerate(s) for q in s[i + 1:]))], ref)


def centre(r, c):
    return (f"Draw one {c} circle with radius {r}, exactly in the middle of the canvas.",
            [(f"1 {c} circle", only("circle", 1, c)), (f"radius {r}", lambda s: near(s[0]["r"], r, .1)),
             ("in the middle", lambda s: near(s[0]["x"], 50) and near(s[0]["y"], 50))], [C(50, 50, r, c)])


def pair(a, b):
    return (f"Draw two circles of the same size side by side: a {a} one on the left and a {b} one on the right. They are level and do not touch.",
            [(f"1 {a} and 1 {b} circle", lambda s: only("circle", 2)(s) and sorted(q["c"] for q in s) == sorted([a, b])),
             ("same size", lambda s: same([q["r"] for q in s])), ("level", lambda s: same([q["y"] for q in s])),
             (f"{a} on the left", lambda s: [q["c"] for q in xs(s)] == [a, b]), ("not touching", lambda s: gap(s[0], s[1]) > .2)],
            [C(28, 50, 15, a), C(72, 50, 15, b)])


def corners(w, c):
    want = {(0, 0), (100 - w, 0), (0, 100 - w), (100 - w, 100 - w)}
    return (f"Draw four {c} squares, each {w} wide, one in every corner of the canvas and touching the edges.",
            [(f"4 {c} squares", only("rect", 4, c)), (f"{w} wide", lambda s: all(near(q["w"], w, .1) and near(q["h"], w, .1) for q in s)),
             ("one in every corner", lambda s: all(any(near(q["x"], x) and near(q["y"], y) for q in s) for x, y in want))],
            [R(x, y, w, w, c) for x, y in sorted(want)])


def nested(a, b):
    mid = lambda q, k, d: q[k] + q[d] / 2
    return (f"Draw a large {a} square with a smaller {b} square exactly centred inside it.",
            [(f"1 {a} and 1 {b} square", lambda s: only("rect", 2)(s) and sorted(q["c"] for q in s) == sorted([a, b]) and all(near(q["w"], q["h"], .1) for q in s)),
             (f"{b} is smaller", lambda s: [q["c"] for q in sorted(s, key=lambda q: -q["w"])] == [a, b] and abs(s[0]["w"] - s[1]["w"]) > .9),
             ("same centre", lambda s: near(mid(s[0], "x", "w"), mid(s[1], "x", "w")) and near(mid(s[0], "y", "h"), mid(s[1], "y", "h")))],
            [R(15, 15, 70, 70, a), R(35, 35, 30, 30, b)])


def stripes(cs):
    n = len(cs)
    return (f"Fill the whole canvas with {n} horizontal stripes of equal height. From top to bottom they are {', '.join(cs)}.",
            [(f"{n} rectangles", only("rect", n)), ("full width", lambda s: all(near(q["x"], 0) and near(q["w"], 100) for q in s)),
             ("equal height", lambda s: all(near(q["h"], 100 / n) for q in s)), ("no gaps", lambda s: all(near(q["y"], 100 / n * i) for i, q in enumerate(ys(s)))),
             ("right order", lambda s: [q["c"] for q in ys(s)] == list(cs))],
            [R(0, 100 / n * i, 100, 100 / n, c) for i, c in enumerate(cs)])


FAMILIES = {
    "centre": (centre, [(10, "red"), (25, "blue"), (40, "green"), (15, "purple"), (30, "orange")]),
    "pair": (pair, [("red", "blue"), ("green", "yellow"), ("black", "orange"), ("purple", "pink"), ("teal", "red")]),
    "corners": (corners, [(10, "red"), (20, "blue"), (15, "green"), (30, "purple"), (25, "orange")]),
    "nested": (nested, [("red", "white"), ("blue", "yellow"), ("black", "red"), ("purple", "pink"), ("green", "orange")]),
    "stripes": (stripes, [(("red", "white"),), (("black", "red", "yellow"),), (("green", "white", "orange"),), (("blue", "white", "blue", "white"),), (("red", "orange", "yellow", "green", "blue"),)]),
    "row": (row, [(3, "red"), (4, "blue"), (5, "green"), (6, "purple"), (8, "orange")]),
    "growing": (growing, [(3, "blue"), (4, "red"), (5, "teal"), (4, "purple"), (6, "orange")]),
    "snowman": (snowman, [(2, "gray"), (3, "blue"), (3, "teal"), (4, "gray"), (4, "purple")]),
    "grid": (grid, [(2, 3, "red"), (3, 3, "blue"), (3, 4, "teal"), (4, 4, "purple"), (5, 3, "orange")]),
    "target": (target, [(3, "red", "white"), (4, "blue", "yellow"), (5, "red", "white"), (6, "black", "orange"), (4, "purple", "pink")]),
    "stairs": (stairs, [(3, "brown"), (4, "blue"), (5, "red"), (6, "teal"), (8, "purple")]),
    "ring": (ring, [(4, "yellow", "red"), (5, "yellow", "purple"), (6, "orange", "blue"), (8, "yellow", "pink"), (6, "red", "teal")]),
    "checker": (checker, [(2, "black", "red"), (3, "black", "orange"), (4, "blue", "yellow"), (5, "purple", "pink"), (4, "black", "teal")]),
    "house": (house, [("orange", "brown", "blue"), ("red", "black", "yellow"), ("gray", "red", "teal"), ("yellow", "green", "blue"), ("pink", "purple", "teal")]),
    "pyramid": (pyramid, [(2, "red"), (3, "blue"), (3, "orange"), (4, "teal"), (5, "purple")]),
}


def all_briefs():
    out = []
    for fam, (make, params) in FAMILIES.items():
        for i, p in enumerate(params):
            text, checks, ref = make(*p)
            out.append(dict(id=f"{fam}-{i}", family=fam, text=text, checks=checks + COMMON, ref=ref))
    return out


def judge(brief, shapes):
    """Run every check. Returns {check name: passed}. A crash or empty drawing fails everything."""
    res = {}
    for name, fn in brief["checks"]:
        try:
            res[name] = bool(shapes) and bool(fn(shapes))
        except Exception:
            res[name] = False
    return res
