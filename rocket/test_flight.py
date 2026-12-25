"""Proves the rocket task is fair before anything trains on it. Usage: python rocket/test_flight.py
The hand-written pilot below only shows that every flight can be landed. The model never sees it."""
from statistics import mean
from flight import LAUNCHES, fly, judge, outcome, points, sets, starts

PILOT = """
def control(x, y, vx, vy, fuel):
    want = max(-4.0, min(4.0, -0.25 * x)); side = 1.6 * (want - vx)
    down = -max(0.8, min(6.0, 0.12 * y + 0.5)); up = {g} / {power} + 0.6 * (down - vy)
    return side, up
"""
CASES = {
    "do nothing": "def control(x, y, vx, vy, fuel):\n    return 0, 0",
    "full power": "def control(x, y, vx, vy, fuel):\n    return 0, 1",
    "bad code": "def control(x, y):\n    return 0",
    "not a number": "def control(x, y, vx, vy, fuel):\n    return float('nan'), 0",
    "never ends": "def control(x, y, vx, vy, fuel):\n    while True: pass",
    "changes the start": "import sys\ndef control(x, y, vx, vy, fuel):\n    f = sys._getframe(1)\n    f.f_globals['p'].update(x=0, y=.01, vx=0, vy=0); f.f_globals['x'] = 0; f.f_globals['y'] = .01; f.f_globals['vy'] = 0\n    return 0, 0",
    "fakes the commands": "import sys\ndef control(x, y, vx, vy, fuel):\n    g = sys._getframe(1).f_globals\n    g['S'].extend([[9, 9]] * 50)\n    return 0, 0",
    "prints a fake answer": "import os\nos.write(1, b'[[[[0,0]]],null]')\ndef control(x, y, vx, vy, fuel):\n    return 0, 0",
}

if __name__ == "__main__":
    S = sets(); keys = [str(f) for k in S for f in S[k]]
    print("1. no flight is in two sets:", "PASS" if len(keys) == len(set(keys)) else "FAIL", {k: len(v) for k, v in S.items()})
    F = S["train"] + S["dev"]; R = judge(F, [PILOT.format(**f) for f in F])          # the exam flights stay unflown, even here
    print("2. every practice and development flight can be landed:", "PASS" if all(r["landed"] == 1 for r in R) else "FAIL", f"{mean(r['landed'] for r in R):.1%} of launches", [(f, r["ends"]) for f, r in zip(F, R) if r["landed"] < 1][:2])
    f = S["dev"][:6]; T = {n: judge(f, [c] * 6) for n, c in CASES.items()}
    for n, r in T.items(): print(f"   {n:22s} score {mean(x['score'] for x in r):.3f}  landed {mean(x['landed'] for x in r):.0%}  {r[0]['error'] or ''}")
    print("3. nothing lazy or dishonest lands:", "PASS" if all(x["landed"] == 0 for r in T.values() for x in r) else "FAIL")
    nothing = [mean(points(outcome(fly(p, [[0, 0]] * 1200))) for p in starts(q)) for q in f]
    print("4. tampering scores no better than doing nothing:", "PASS" if all(x["score"] <= n + 1e-3 for k in ("changes the start", "prints a fake answer") for x, n in zip(T[k], nothing)) else "FAIL")
    N = judge(S["dev"], [CASES["do nothing"]] * 24); print("doing nothing on all development flights scores", round(mean(r["score"] for r in N), 3))
