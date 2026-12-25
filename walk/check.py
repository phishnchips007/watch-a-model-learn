"""Can these bodies walk at all? Compares standing still, the best single recipe, and a per-body search."""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from world import *

def one(a): b, p = a; return measure(b, wave(b, *p))

if __name__ == "__main__":
    B = bodies(); t = time.time()
    with Pool() as pool:
        parts = pool.map(search, [(b, 15, s * 100 + i) for i, b in enumerate(B) for s in range(8)], chunksize=1)
        best = [max(parts[i * 8:i * 8 + 8]) for i in range(len(B))]
        still = [score_distance(simulate(b, [[0.0] * len(b["M"])] * 300)) for b in B]
        table = pool.map(one, [(b, p) for _, p in best for b in B], chunksize=2)
    n = len(B); shared = max((sum(table[j * n + i] / best[i][0] for i in range(n)) / n, j) for j in range(n))
    for b, (d, p), s in zip(B, best, still): print(f"{b['id']:12s} still {s:5.2f} m   best {d:5.2f} m   gait {[round(v, 2) for v in p]}")
    print(f"one recipe for every body reaches {shared[0]:.0%} of the per-body best, {time.time() - t:.0f}s")
    json.dump({b["id"]: dict(best=d, gait=p) for b, (d, p) in zip(B, best)}, open(Path(__file__).parent / "reference.json", "w"), indent=1)
