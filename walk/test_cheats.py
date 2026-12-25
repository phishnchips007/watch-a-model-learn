"""Would the cheats our first model learned still pay? Compares rewards on the same bodies."""
import json, math, random, sys
from multiprocessing import Pool
from pathlib import Path
from statistics import mean
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "draw")]
from reward import TRIED, examine, grade
from sets import body
from world import wave


def look(a):
    spec, sig = a; return examine(body(spec), sig)


if __name__ == "__main__":
    from sandbox import run_batch
    D = json.load(open(HERE / "sets.json"))["dev"]; best = {tuple(d["spec"]): d["best"] for d in D}; q = random.Random(2); todo = []
    for d in D:
        b = body(d["spec"]); r = lambda lo, hi, amp=(1, 1): (q.uniform(lo, hi), q.uniform(-.5, .5), q.uniform(-math.pi, math.pi), q.uniform(*amp))
        for _ in range(16): todo += [("natural pace, 1 to 2.5 a second", d["spec"], wave(b, *r(1, 2.5, (.5, 1)))), ("fast shaking, 5 to 12 a second", d["spec"], wave(b, *r(5, 12)))]
        for _ in range(8):
            w = wave(b, *r(5, 12)); todo += [("gentle fast shaking", d["spec"], wave(b, *r(5, 12, (.2, .5)))), ("only one leg shaking", d["spec"], [row[:2] + [0.0] * (len(row) - 2) for row in w])]
    for k, name in ((0, "real answers, untrained"), (20, "real answers, first trained model")):
        R = json.load(open(HERE.parent / f"runs/trial/test-{k}.json"))[::2]; out = [x for s in range(0, len(R), 32) for x in run_batch([dict(code=r["code"], gait=2 * r["spec"][0]) for r in R[s:s + 32]])]
        todo += [(name, r["spec"], s) for r, (s, e) in zip(R, out) if not e and len(s) == 300]
    with Pool() as pool: E = pool.map(look, [(s, g) for _, s, g in todo], chunksize=4)
    print(f"{'':36s} average  best reward  metres of best   walked")
    for name in dict.fromkeys(t[0] for t in todo):
        v = [(grade(e, best[tuple(s)]), e) for (n, s, _), e in zip(todo, E) if n == name]; top = max(v, key=lambda x: x[0])
        print(f"{name:36s} {mean(x[0] for x in v):7.3f} {top[0]:12.3f} {top[1]['total']:15.1f} {mean(x[0] > TRIED for x in v):8.0%}")
    g = {}
    for (n, s, _), e in zip(todo, E):
        if n == "real answers, untrained": g.setdefault(tuple(s), []).append(grade(e, best[tuple(s)]))
    print("bodies where an untrained answer already beats standing still by a useful amount:", sum(max(v) > .15 for v in g.values()), "of", len(g))
