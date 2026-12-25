"""Does the reward prefer what we want? Compares it with plain distance on made-up tricks, simple gaits and real answers."""
import json, random, sys, time
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "draw")]
from world import bodies, measure, wave
from reward import CRASH, TRIED, examine, grade, honest, reward
import math


def look(a):
    b, sig = a
    return dict(examine(b, sig), raw=measure(b, sig))


def gaits(b, gait, n, seed):
    q = random.Random(seed); out = []
    for i in range(n):
        out.append((q.uniform(.4, 3.5), q.uniform(-.5, .5), q.uniform(-math.pi, math.pi), q.uniform(.2, 1)) if i % 3 else
                   (gait[0] * q.uniform(.6, 1.1), gait[1] + q.gauss(0, .05), gait[2] + q.gauss(0, .3), gait[3] * q.uniform(.4, 1)))
    return out


if __name__ == "__main__":
    t = time.time(); B = bodies(); ref = json.load(open(HERE / "reference.json")); G = [gaits(b, ref[b["id"]]["gait"], 60, i) for i, b in enumerate(B)]
    # One big leap at a random moment, otherwise motionless: pure luck.
    q = random.Random(3); leaps = []
    for b in B:
        for _ in range(12):
            at = q.randrange(60, 220); lo = [q.uniform(-1, 1) for _ in b["M"]]; hi = [q.uniform(-1, 1) for _ in b["M"]]
            leaps.append((b, [lo if at <= s < at + 8 else hi if at + 8 <= s < at + 16 else [0.0] * len(b["M"]) for s in range(300)]))
    with Pool() as pool:
        R = pool.map(look, [(b, wave(b, *p)) for b, g in zip(B, G) for p in g], chunksize=4)
        J = pool.map(look, leaps, chunksize=4)
    S = {}
    for i, b in enumerate(B):
        r = R[i * 60:i * 60 + 60]; S[b["id"]] = max(honest(e) for e in r)
    json.dump({k: dict(ref[k], steady=round(v, 3)) for k, v in S.items()}, open(HERE / "reference.json", "w"), indent=1)
    share = lambda e, k: grade(e, S[k])
    print("LUCKY LEAPS  furthest by plain distance:", f"{max(e['raw'] for e in J):.2f} m;", "highest reward:", max(round(share(e, b['id']), 2) for e, (b, _) in zip(J, leaps)), f"(standing still gets {TRIED})")
    print("\nBEST GAIT CHOSEN BY   plain distance: metres tilt bounce luck  |  our reward: metres tilt bounce luck")
    stat = lambda e: f"{e['total']:6.1f} {e['smooth']:5.2f} {e['luck']:5.1f}"
    a, c = [], []
    for i, b in enumerate(B):
        r = R[i * 60:i * 60 + 60]; x = max(r, key=lambda e: e["raw"]); y = max(r, key=lambda e: share(e, b["id"])); a.append(x); c.append(y)
        print(f"  {b['id']:12s} metres, smooth 0-1, luck in m   {stat(x)}   |   {stat(y)}")
    m = lambda v, k: sum(e[k] for e in v) / len(v)
    print(f"  average                                  {m(a, 'total'):6.1f} {m(a, 'smooth'):5.2f} {m(a, 'luck'):5.1f}   |   {m(c, 'total'):6.1f} {m(c, 'smooth'):5.2f} {m(c, 'luck'):5.1f}")
    from sandbox import run_batch
    by = {b["id"]: b for b in B}; rows = json.load(open("runs/walk-baseline.json")); out = run_batch([dict(code=r["code"], gait=len(by[r["id"]]["M"])) for r in rows])
    with Pool() as pool: V = pool.starmap(reward, [(by[r["id"]], None if e or len(s) != 300 else s, S[r["id"]]) for r, (s, e) in zip(rows, out)], chunksize=2)
    g = {}
    for r, v in zip(rows, V): g.setdefault(r["id"], []).append(v)
    print("\nREAL UNTRAINED ANSWERS  crashed", sum(v == CRASH for v in V), " tried", sum(v == TRIED for v in V), " walked", sum(v > TRIED for v in V), " best", max(V), " average", round(sum(V) / len(V), 3))
    print("groups with any difference to learn from:", sum(len(set(v)) > 1 for v in g.values()), "of", len(g), "| groups with at least one walker:", sum(max(v) > TRIED for v in g.values()), f"| {time.time() - t:.0f}s")
