"""A tiny 2D world: creatures made of points and springs. Some springs are muscles."""
import math, random

SECONDS, RATE, SUB = 10, 30, 18          # muscle signals at 30 Hz, physics at 540 Hz
G, K, DAMP, MU, STRETCH = 9.8, 2600.0, 16.0, 0.9, 0.28


def legged(legs, gap, height, lean=0.0):
    """A stiff body on legs. Every leg has a front and a back muscle meeting at the foot."""
    P, S, M = [], [], []
    for i in range(legs + 1):
        P += [(i * gap, height), (i * gap, height + .5)]
        S.append((2 * i, 2 * i + 1))
        if i: S += [(2 * i - 2, 2 * i), (2 * i - 1, 2 * i + 1), (2 * i - 2, 2 * i + 1), (2 * i - 1, 2 * i)]
    for i in range(legs):
        P.append(((i + .5 + lean) * gap, 0.0)); f = len(P) - 1
        M += [(2 * i, f), (2 * i + 2, f)]
    names = [f"leg {i + 1} {side} muscle" for i in range(legs) for side in ("back", "front")]
    text = (f"The creature has a stiff body on {legs} legs. Leg 1 is at the back and leg {legs} is at the front. "
            f"Each leg has two muscles joining the foot to the body: a back muscle and a front muscle. "
            f"Making the back muscle longer and the front muscle shorter swings the foot forward. Making both shorter lifts the foot. "
            f"The legs are {height:.1f} m long and {gap:.1f} m apart.")
    return dict(kind="legged", P=P, S=S, M=M, names=names, text=text, body=list(range(2 * legs + 2)))


def worm(parts, gap, thick):
    """A soft crawler with no legs. Top and bottom muscles run along its length."""
    P, S, M = [], [], []
    for i in range(parts + 1):
        P += [(i * gap, 0.0), (i * gap, thick)]
        S.append((2 * i, 2 * i + 1))
        if i:
            M += [(2 * i - 2, 2 * i), (2 * i - 1, 2 * i + 1)]; S += [(2 * i - 2, 2 * i + 1), (2 * i - 1, 2 * i)]
    names = [f"part {i + 1} {side} muscle" for i in range(parts) for side in ("bottom", "top")]
    text = (f"The creature is a soft worm with no legs, lying on the ground, made of {parts} parts in a line. Part 1 is the tail and part {parts} is the head. "
            f"Each part has a bottom muscle and a top muscle running along its length. Shortening the bottom muscle while the top gets longer arches that part upwards. "
            f"Each part is {gap:.1f} m long and {thick:.1f} m thick.")
    return dict(kind="worm", P=P, S=S, M=M, names=names, text=text, body=list(range(len(P))))


def bodies():
    out = [legged(n, g, h) for n, g, h in [(2, 1.2, .8), (2, 1.6, 1.0), (3, .9, .7), (3, 1.2, 1.0), (5, 1.0, .9), (4, .8, .7), (4, 1.0, 1.0), (5, .8, .8), (6, .7, .6)]]
    out += [worm(n, g, t) for n, g, t in [(3, .8, .5), (4, .7, .4), (5, .6, .5)]]
    for i, b in enumerate(out): b["id"] = f"{b['kind']}-{len(b['M']) // 2}-{i}"
    return out


def simulate(b, signal, keep=False, sub=SUB, grip=1.0, strength=1.0):
    """signal: 300 rows of muscle values in -1..1. Returns dict(distance, upright, broken[, frames])."""
    X = [p[0] for p in b["P"]]; Y = [p[1] for p in b["P"]]; n = len(X); VX = [0.0] * n; VY = [0.0] * n
    edge = b["S"] + b["M"]; rest = [math.dist(b["P"][i], b["P"][j]) for i, j in edge]; m0 = len(b["S"])
    act = [0.0] * len(b["M"]); L = rest[:]; dt = 1 / (RATE * sub); x0 = sum(X) / n; frames = []; E = list(enumerate(edge))
    for row in signal:
        if keep: frames.append([round(v, 3) for q in zip(X, Y) for v in q])
        for _ in range(sub):
            for k, target in enumerate(row):                      # muscles take about 0.08 s to respond
                act[k] += (target - act[k]) * dt / .08; L[m0 + k] = rest[m0 + k] * (1 + STRETCH * strength * act[k])
            FX = [0.0] * n; FY = [-G] * n
            for k, (i, j) in E:
                dx = X[j] - X[i]; dy = Y[j] - Y[i]; d = math.sqrt(dx * dx + dy * dy) or 1e-6; dx /= d; dy /= d
                f = K * (d - L[k]) + DAMP * ((VX[j] - VX[i]) * dx + (VY[j] - VY[i]) * dy)
                FX[i] += f * dx; FY[i] += f * dy; FX[j] -= f * dx; FY[j] -= f * dy
            for i in range(n):
                if Y[i] < 0:
                    N = max(0.0, -9000 * Y[i] - 60 * VY[i]); FY[i] += N
                    want = -(VX[i] / dt + FX[i]); lim = MU * grip * N; FX[i] += max(-lim, min(lim, want))
                VX[i] = (VX[i] + FX[i] * dt) * .9998; VY[i] = (VY[i] + FY[i] * dt) * .9998
                X[i] += VX[i] * dt; Y[i] += VY[i] * dt
        if not all(abs(v) < 30 for v in VX + VY): return dict(distance=0.0, upright=False, broken=True, frames=frames)
    up = sum(Y[i + 1] - Y[i] for i in b["body"][::2])
    return dict(distance=sum(X) / n - x0, upright=up > 0, broken=False, frames=frames)


def score_distance(r):
    """Distance only counts if the creature is in one piece and the right way up."""
    return r["distance"] if r["upright"] and not r["broken"] else 0.0


def measure(b, signal):
    """The score that counts: the worse of two physics speeds, so a gait can't win on numerical luck."""
    return min(score_distance(simulate(b, signal, sub=s)) for s in (SUB, 29))


def wave(b, freq, lag, twist, amp=1.0):
    """A simple family of gaits, used to find out what each body can do."""
    return [[amp * math.sin(2 * math.pi * (freq * t / RATE - lag * (k // 2)) + twist * (k % 2)) for k in range(len(b["M"]))] for t in range(SECONDS * RATE)]


def search(args):
    """Best simple gait for one body, found by random search."""
    b, tries, seed = args; q = random.Random(seed); best = (-9, None)
    for _ in range(tries):
        p = (q.uniform(.4, 3.5), q.uniform(-.5, .5), q.uniform(-math.pi, math.pi), q.uniform(.5, 1))
        d = measure(b, wave(b, *p))
        if d > best[0]: best = (d, p)
    return best
