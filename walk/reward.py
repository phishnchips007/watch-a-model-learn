"""The reward: turns one walk into one number from 0 to 1.

What it values, in order: the code runs, the creature moves forward steadily, and it moves smoothly.
Version 2: our first trained model buzzed its legs 6 to 10 times a second and dragged its body. Both now cost points.
Luck is removed twice:
  * every answer is tried in several slightly different worlds, and the middle results count
  * speed is measured in 2-second pieces, and the middle piece counts, so one lucky leap is worth nothing
"""
import math, random
from statistics import mean, median
from world import simulate

# ---- the knobs: these are the design decisions, so change them and see what happens ----
CRASH = 0.0            # code failed
TRIED = 0.1            # code ran, but the creature stood still, fell over or went backwards
SMOOTH_SHARE = 0.4     # how much of a walk's reward depends on smoothness (0 = only distance matters)
WORLDS = 4             # slightly different worlds per answer
PIECES = 5             # the 10 seconds are cut into this many pieces
EASY = 2.5             # back-and-forth swings a second a muscle may make for free
TIRED = 0.7            # beyond that, every extra 0.7 swings a second cuts the reward to about a third
WIGGLE = 0.05          # movements smaller than this are ignored when counting swings
TILT, BOUNCE = 0.20, 0.20   # body tilt away from level (radians) and bounce (metres) at which smoothness drops to about a third


def nudged(b, signal, w):
    """One try in world number w: a little more or less grip and strength, and a slightly late start.
    Every answer in a group meets the same worlds, so the comparison is fair."""
    q = random.Random(1000 + w)
    late = q.randrange(0, 4)
    sig = [[0.0] * len(b["M"])] * late + signal[:len(signal) - late]
    return simulate(b, sig, keep=True, sub=(18, 29)[w % 2], grip=q.uniform(.9, 1.1), strength=q.uniform(.96, 1.04))


def describe(b, r):
    """Steady distance, tilt and bounce for one try."""
    if r["broken"] or not r["upright"]:
        return dict(steady=0.0, total=0.0, tilt=9.0, bounce=9.0, drag=1.0, ok=False)
    F, n = r["frames"], len(b["P"])
    x = [sum(f[0::2]) / n for f in F]; y = [sum(f[1::2]) / n for f in F]
    cut = [x[round(i * (len(x) - 1) / PIECES)] for i in range(PIECES + 1)]
    first, last = 2 * b["body"][0], 2 * b["body"][-2]
    angle = [math.atan2(f[last + 1] - f[first + 1], f[last] - f[first]) for f in F]
    sd = lambda v: math.sqrt(mean((a - mean_v) ** 2 for a in v)) if (mean_v := mean(v)) is not None else 0
    return dict(steady=PIECES * median(q - p for p, q in zip(cut, cut[1:])), total=x[-1] - x[0], tilt=math.sqrt(mean(a * a for a in angle)), bounce=sd(y),
                drag=mean(min(f[2 * i + 1] for i in b["body"]) < .03 for f in F) if b["kind"] == "legged" else 0.0, ok=True)


def swings(muscle):
    """Back-and-forth swings a second. Counts changes of direction, so small fast shaking can't hide."""
    turns, way, far = 0, 0, muscle[0]
    for v in muscle:
        if way == 0:
            if abs(v - far) > WIGGLE: way, far = (1 if v > far else -1), v
        elif (v - far) * way > 0: far = v
        elif (far - v) * way > WIGGLE: turns += 1; way, far = -way, v
    return turns / 2 / (len(muscle) / 30)


def calm(signal):
    """1 for a natural pace, falling towards 0 for frantic shaking. The busiest muscle counts, so one buzzing leg can't hide."""
    return math.exp(-max(0.0, max(swings(m) for m in zip(*signal)) - EASY) / TIRED)


def examine(b, signal):
    """Everything we know about one answer, across all worlds."""
    tries = [describe(b, nudged(b, signal, w)) for w in range(WORLDS)]
    mid = lambda k: median(t[k] for t in tries)
    smooth = math.exp(-(mid("tilt") / TILT + mid("bounce") / BOUNCE) / 2)
    return dict(steady=mid("steady"), total=mid("total"), smooth=smooth, calm=calm(signal), drag=mid("drag"), luck=max(t["total"] for t in tries) - min(t["total"] for t in tries), stands=sum(t["ok"] for t in tries))


def reward(b, signal, best):
    """signal is None when the code crashed. best is the best known steady distance for this body."""
    if signal is None:
        return CRASH
    return grade(examine(b, signal), best)


def honest(e):
    """Steady distance, counting only what was earned at a natural pace with the body off the ground."""
    return e["steady"] * e["calm"] * (1 - e["drag"])


def grade(e, best):
    """The same reward, for an answer that was already examined."""
    if e["steady"] < 0.1:
        return TRIED
    walk = min(1.0, honest(e) / best)
    return round(TRIED + (1 - TRIED) * walk * (1 - SMOOTH_SHARE + SMOOTH_SHARE * e["smooth"]), 4)
