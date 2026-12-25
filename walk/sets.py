"""Split walking bodies into training, development and exam sets. Writes walk/sets.json.

Every combination of legs, spacing and height the instructions can describe is dealt out once, so no
training prompt can ever appear in another set. Exam bodies are only listed here, never scored.
"""
import hashlib, json, random, sys
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "draw")]
from world import legged, simulate, wave
from reward import examine, honest
import math

TRAIN, DEV, TRIES = 48, 12, 40


def body(spec):
    """spec: [legs, gap, height]"""
    b = legged(*spec); b["id"] = "legs{}-gap{}-high{}".format(*spec); return b


def look(a):
    spec, p = a; b = body(spec)
    if p is None:
        r = simulate(b, [[0.0] * len(b["M"])] * 300); return r["upright"] and not r["broken"]
    return honest(examine(b, wave(b, *p)))


if __name__ == "__main__":
    every = [[n, g / 10, h / 10] for n in (2, 3, 4, 5) for g in range(7, 17) for h in range(6, 11)]
    random.Random(7).shuffle(every); dev, train, exam = every[:DEV], every[DEV:DEV + TRAIN], every[DEV + TRAIN:]
    q = random.Random(11); chosen = dev + train
    gaits = [(q.uniform(.4, 2.8), q.uniform(-.5, .5), q.uniform(-math.pi, math.pi), q.uniform(.4, 1)) for _ in range(TRIES)]
    with Pool() as pool:
        stands = pool.map(look, [(s, None) for s in chosen])
        V = pool.map(look, [(s, p) for s in chosen for p in gaits], chunksize=8)
    best = [max(V[i * TRIES:(i + 1) * TRIES]) for i in range(len(chosen))]
    row = lambda i: dict(spec=chosen[i], best=round(best[i], 2))
    good = [i for i in range(len(chosen)) if stands[i] and best[i] > 2]
    out = dict(dev=[row(i) for i in good if i < DEV], train=[row(i) for i in good if i >= DEV], exam=exam)
    seen = [tuple(x["spec"]) for k in ("dev", "train") for x in out[k]] + [tuple(x) for x in exam]
    assert len(seen) == len(set(seen)), "a body appears in two sets"
    out["hash"] = {k: hashlib.sha256(json.dumps(out[k]).encode()).hexdigest()[:12] for k in ("dev", "train", "exam")}
    json.dump(out, open(HERE / "sets.json", "w"), indent=1)
    print({k: len(out[k]) for k in ("train", "dev", "exam")}, "dropped as unstable or unable to walk:", len(chosen) - len(good))
    print("best known steady distance: from", min(best[i] for i in good), "to", max(best[i] for i in good), "m")
