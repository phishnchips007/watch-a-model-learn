"""Did it learn to fit each body? Runs every answer on its own body and on others with the same number of legs.
Usage: python walk/swap.py NAME STEP"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
from statistics import mean
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "draw")]
from reward import reward
from sets import body


def go(a):
    spec, sig, best = a; return reward(body(spec), sig, best)


if __name__ == "__main__":
    from sandbox import run_batch
    from compare import interval
    R = json.load(open(HERE.parent / "runs" / sys.argv[1] / f"test-{sys.argv[2]}.json")); D = {tuple(d["spec"]): d["best"] for d in json.load(open(HERE / "sets.json"))["dev"]}
    out = [x for k in range(0, len(R), 32) for x in run_batch([dict(code=r["code"], gait=2 * r["spec"][0]) for r in R[k:k + 32]])]
    S = [(tuple(r["spec"]), None if e or len(s) != 300 else s) for r, (s, e) in zip(R, out)]
    todo = [(t, sig, D[t], t == s) for s, sig in S for t in D if t[0] == s[0]]
    with Pool(10) as pool: V = pool.map(go, [t[:3] for t in todo], chunksize=4)
    own, other = [{t: mean(v for v, x in zip(V, todo) if x[0] == t and x[3] == k) for t in D} for k in (True, False)]
    lo, hi = interval([own[t] - other[t] for t in D])
    print(f"reward from programs written for this body {mean(own.values()):.3f}, from programs written for others {mean(other.values()):.3f}, difference {mean(own.values()) - mean(other.values()):+.3f}, 95% range {lo:+.3f} to {hi:+.3f}; own better on {sum(own[t] > other[t] for t in D)} of {len(D)} bodies")
