"""Check the physics on the best gaits, then write runs/walks.html: untrained tries racing the best known gait."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "draw")]
from world import bodies, measure, score_distance, simulate, wave


def fine(a):
    """Same gait at a physics speed the score never uses. A real walk should go about as far."""
    b, p = a
    return score_distance(simulate(b, wave(b, *p), sub=41))


def film(a):
    b, sig = a
    r = simulate(b, sig, keep=True)
    return dict(d=round(measure(b, sig), 2), f=[[round(v, 2) for v in q] for q in r["frames"][::1]])


if __name__ == "__main__":
    from sandbox import run_batch
    B = bodies(); ref = json.load(open(HERE / "reference.json")); rows = json.load(open("runs/walk-baseline.json"))
    pick = [b for b in B if b["id"] in ("legged-4-6", "legged-2-1", "legged-6-8", "worm-5-11")]
    jobs, code = [], []
    for b in pick:
        q = sorted((r for r in rows if r["id"] == b["id"] and not r["error"]), key=lambda r: r["distance"])
        for r in (q[len(q) // 2], q[-1]): jobs.append(b); code.append(dict(code=r["code"], gait=len(b["M"])))
    sig = [s for s, e in run_batch(code)]
    todo = []
    for i, b in enumerate(pick): todo += [(b, sig[2 * i]), (b, sig[2 * i + 1]), (b, wave(b, *ref[b["id"]]["gait"]))]
    with Pool() as pool:
        f = pool.map_async(fine, [(b, ref[b["id"]]["gait"]) for b in B], chunksize=1); runs = pool.map(film, todo, chunksize=1)
        for b, d in zip(B, f.get()): print(f"{b['id']:12s} best {ref[b['id']]['best']:6.2f} m   with finer physics {d:6.2f} m")
    data = [dict(id=b["id"], kind=b["kind"], n=len(b["M"]) // 2, M=b["M"], S=b["S"], runs=runs[3 * i:3 * i + 3]) for i, b in enumerate(pick)]
    html = (HERE / "replay.html").read_text().replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
    Path("runs/walks.html").write_text(html); print("runs/walks.html", len(html) // 1024, "KB")
