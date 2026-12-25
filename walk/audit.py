"""Is it walking, or exploiting the simulator? Usage: python walk/audit.py NAME STEP
Replays answers under physics the reward never used, and measures how fast the muscles shake."""
import json, math, sys
from multiprocessing import Pool
from pathlib import Path
from statistics import mean, median
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "draw")]
from reward import swings
from sets import body
from world import score_distance, simulate, wave


def speed(sig):
    """How fast the busiest muscle swings back and forth, in cycles a second. Still creatures count as 0."""
    return max(swings(m) for m in zip(*sig))


def look(a):
    spec, sig = a; b = body(spec); d = {s: score_distance(simulate(b, sig, sub=s)) for s in (18, 29, 41, 90)}
    r = simulate(b, sig, keep=True, sub=41); feet = range(2 * (spec[0] + 1), 3 * spec[0] + 2)
    air = mean(all(f[2 * i + 1] > .02 for i in feet) for f in r["frames"]) if r["frames"] else 0
    return dict(d=d, hz=speed(sig), air=air, top=max(max(f[1::2]) for f in r["frames"]))


def gait(a):
    spec, p = a; b = body(spec); return score_distance(simulate(b, wave(b, *p), sub=41))


if __name__ == "__main__":
    from sandbox import run_batch
    import random
    R = json.load(open(HERE.parent / "runs" / sys.argv[1] / f"test-{sys.argv[2]}.json")); R = [r for i, r in enumerate(R) if i % 2 == 0]
    out = [x for k in range(0, len(R), 32) for x in run_batch([dict(code=r["code"], gait=2 * r["spec"][0]) for r in R[k:k + 32]])]
    ok = [(r, s) for r, (s, e) in zip(R, out) if not e and len(s) == 300]; specs = list(dict.fromkeys(tuple(r["spec"]) for r in R)); q = random.Random(5)
    with Pool() as pool:
        V = pool.map(look, [(r["spec"], s) for r, s in ok], chunksize=2)
        fast = [(q.uniform(4, 12), q.uniform(-.5, .5), q.uniform(-math.pi, math.pi), 1) for _ in range(24)]; F = pool.map(gait, [(s, p) for s in specs for p in fast], chunksize=4)
    print(len(V), "answers.  average distance by physics steps a second:", {f"{30 * s}": round(mean(v["d"][s] for v in V), 2) for s in (18, 29, 41, 90)}, "(the last two were never used for scoring)")
    walk = [v for v in V if v["d"][18] > 1]; hold = [v["d"][90] / v["d"][18] for v in walk]
    print(f"of {len(walk)} that walked over 1 m, {sum(h > .7 for h in hold)} keep at least 70% in the finest physics; typical share kept {median(hold):.2f}" if walk else "none walked over 1 m")
    print("shaking speed, cycles a second: middle", median(v["hz"] for v in V), "| over 4:", f"{mean(v['hz'] > 4 for v in V):.0%}", "| time with every foot off the ground:", f"{mean(v['air'] for v in V):.0%}", "| highest point reached, m:", round(max(v["top"] for v in V), 1))
    print("random fast shaking (4 to 12 a second), best of 24 per body:", [round(max(F[i * 24:i * 24 + 24]), 1) for i in range(len(specs))])
