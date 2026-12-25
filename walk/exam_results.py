"""Reads the finished exam and prints every result. Writes nothing. Usage: python walk/exam_results.py"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
from statistics import mean, median
HERE = Path(__file__).parent; OUT = HERE.parent / "runs" / "exam"
sys.path[:0] = [str(HERE), str(HERE.parent / "draw")]
from compare import interval
from exam import MODELS, TRIES, TRIED, make
from world import score_distance, simulate

FACTS = dict(score=lambda r: r["reward"], metres=lambda r: r["metres"], over1m=lambda r: 100 * (r["metres"] > 1), walks=lambda r: 100 * (r["reward"] > TRIED), crashed=lambda r: 100 * r["crashed"], frantic=lambda r: 100 * (r["calm"] < .5))


def fine(a): return [score_distance(simulate(make(a[0]), a[1], sub=s)) for s in (18, 90)]


def by_body(R, f, keep=lambda r: True):
    d = {}
    for r in R:
        if keep(r): d.setdefault(tuple(r["spec"]), []).append(f(r))
    return {k: mean(v) for k, v in d.items()}


def versus(a, b):
    """Change from a to b with its 95% range, over the same bodies."""
    assert a.keys() == b.keys(); c = [b[k] - a[k] for k in a]; lo, hi = interval(c); return f"{mean(c):+.3f} (range {lo:+.3f} to {hi:+.3f}), better on {sum(x > 0 for x in c)} of {len(c)}"


if __name__ == "__main__":
    from sandbox import run_batch
    L = json.load(open(OUT / "locked.json")); T = {m: json.load(open(OUT / f"{m}.json")) for m in MODELS}; V = json.load(open(OUT / "rival.json"))
    assert all(len(R) == TRIES * sum(map(len, L["groups"].values())) for R in T.values())
    for g in L["groups"]:
        k = lambda r: r["group"] == g; print(f"\n== {g}: {len(L['groups'][g])} bodies, {TRIES} answers each")
        for m, R in T.items(): print(f"{m:10s}", {n: round(mean(by_body(R, f, k).values()), 3) for n, f in FACTS.items()})
        for a, b in (("untrained", "memory200"), ("untrained", "long150"), ("long150", "memory200")):
            for n in ("score", "metres"): print(f"  {a} -> {b} {n}: {versus(by_body(T[a], FACTS[n], k), by_body(T[b], FACTS[n], k))}")
    main = lambda r: r["group"] == "main"; one = {tuple(r["spec"]): r["reward"] for r in V if len(r["spec"]) == 3 and r["spec"][0] < 6}
    print("\n== one recipe for every body (main)", round(mean(one.values()), 3))
    for m in ("long150", "memory200"): print(f"  recipe -> {m}: {versus(one, by_body(T[m], FACTS['score'], main))}")
    print("\n== score and metres by number of legs")
    for n in (2, 3, 4, 5): print(n, {m: [round(mean(by_body(R, FACTS[f], lambda r: main(r) and r["spec"][0] == n).values()), 3) for f in ("score", "metres")] for m, R in T.items()})
    print("\n== physics the score never used, 2 answers a body")
    for m in ("long150", "memory200"):
        R = [r for i, r in enumerate(T[m]) if main(r) and i % 8 == 0]; J = [dict(code=r["code"], gait=2 * r["spec"][0]) for r in R]
        ok = [(r["spec"], s) for k in range(0, len(J), 32) for r, (s, e) in zip(R[k:k + 32], run_batch(J[k:k + 32])) if not e and len(s) == 300]
        with Pool(8) as pool: D = pool.map(fine, ok, chunksize=2)
        w = [b / a for a, b in D if a > 1]; print(f"{m}: average {mean(a for a, _ in D):.2f} m, in the finest physics {mean(b for _, b in D):.2f} m; {sum(x > .7 for x in w)} of {len(w)} walkers keep at least 70%, typical share kept {median(w):.2f}")
