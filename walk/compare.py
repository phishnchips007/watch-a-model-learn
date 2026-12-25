"""Before and after training, on bodies never trained on. Usage: python walk/compare.py NAME LAST_STEP
Prints the numbers and writes runs/NAME/compare.html."""
import json, random, sys
from multiprocessing import Pool
from pathlib import Path
from statistics import mean, median
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "draw")]
from sets import body
from audit import speed
from reward import TRIED, WORLDS, describe, nudged


def film(a):
    """Film the try whose distance is closest to the answer's middle result."""
    spec, sig = a; b = body(spec)
    if sig is None: sig = [[0.0] * len(b["M"])] * 300
    r = [nudged(b, sig, w) for w in range(WORLDS)]; d = [describe(b, q)["total"] for q in r]; m = median(d)
    w = min(range(WORLDS), key=lambda i: abs(d[i] - m)); f = r[w]["frames"]; f += [f[-1]] * (300 - len(f))
    return dict(f=[[round(v, 2) for v in q] for q in f])                  # every frame, or fast shaking would be invisible


def interval(pairs, tries=4000):
    """95% range for the average change, resampling whole bodies."""
    q = random.Random(0); s = sorted(mean(q.choices(pairs, k=len(pairs))) for _ in range(tries)); return s[int(.025 * tries)], s[int(.975 * tries)]


if __name__ == "__main__":
    from sandbox import run_batch
    home = HERE.parent / "runs" / sys.argv[1]; T = [json.load(open(home / f"test-{k}.json")) for k in (0, sys.argv[2])]
    every = [r for t in T for r in t]; ran = [x for k in range(0, len(every), 32) for x in run_batch([dict(code=r["code"], gait=2 * r["spec"][0]) for r in every[k:k + 32]])]
    with Pool(8) as pool: hz = iter(pool.map(speed, [s for s, e in ran if not e and len(s) == 300], chunksize=4))
    for r, (s, e) in zip(every, ran): r["hz"] = next(hz) if not e and len(s) == 300 else 0
    specs = list(dict.fromkeys(tuple(r["spec"]) for r in T[0])); by = [{s: [r for r in t if tuple(r["spec"]) == s] for s in specs} for t in T]; facts = []
    for name, f in (("average distance, m", lambda r: r["metres"]), ("answers that walk, %", lambda r: 100 * (r["reward"] > TRIED)), ("reward", lambda r: r["reward"]), ("crashed, %", lambda r: 100 * r["crashed"]), ("moved over 1 m, %", lambda r: 100 * (r["metres"] > 1)), ("shaking over 4 a second, %", lambda r: 100 * (r["hz"] > 4))):
        b, a = ([mean(map(f, t[s])) for s in specs] for t in by); lo, hi = interval([y - x for x, y in zip(b, a)]); facts.append([name, mean(b), mean(a), lo, hi])
        print(f"{name:27s} {mean(b):8.3f} -> {mean(a):8.3f}   change {mean(a) - mean(b):+.3f}, 95% range {lo:+.3f} to {hi:+.3f}   better on {sum(y > x for x, y in zip(b, a))} of {len(specs)} bodies")
    order = lambda q: sorted(q, key=lambda r: r["metres"]); chosen = [order(t[s])[i] for s in specs for i in (len(by[0][s]) // 2, -1) for t in by]
    out = [r for k in range(0, len(chosen), 24) for r in run_batch([dict(code=r["code"], gait=2 * r["spec"][0]) for r in chosen[k:k + 24]])]
    sigs = [None if e or len(s) != 300 else s for s, e in out]; assert all((g is None) == r["crashed"] for g, r in zip(sigs, chosen)), "an answer behaved differently the second time"
    with Pool(8) as pool: F = pool.map(film, [(r["spec"], g) for r, g in zip(chosen, sigs)], chunksize=1)
    for x, r in zip(F, chosen): x.update(d=r["metres"], hz=r["hz"], crashed=r["crashed"], code=r["code"])
    data = [dict(kind="legged", n=s[0], text=f"{s[0]} legs, {s[1]} m apart and {s[2]} m tall", M=body(s)["M"], avg=[round(mean(r["metres"] for r in t[s]), 2) for t in by], runs=[F[4 * i:4 * i + 2], F[4 * i + 2:4 * i + 4]]) for i, s in enumerate(specs)]
    html = (HERE / "compare.html").read_text().replace("/*DATA*/null", json.dumps(dict(kinds=[len({r["code"] for r in t}) for t in T], total=len(T[0]), steps=sys.argv[2], tries=len(by[0][specs[0]]), facts=facts, bodies=data), separators=(",", ":")).replace("</", "<\\/"))
    (home / "compare.html").write_text(html); print(home / "compare.html", len(html) // 1024, "KB")
