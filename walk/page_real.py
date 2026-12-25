"""Build site/run.js from real training runs. Nothing in it is simulated training.
Needs runs/final200 (walk/join.py), its brain.json (walk/brain_run.py), its tests every 10 steps (walk/milestones.py)
and the finished exam (walk/exam.py)."""
import base64, json, struct, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path
from statistics import mean, median
HERE = Path(__file__).parent; ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(HERE.parent / "draw")]
from audit import speed
from reward import WORLDS, describe, nudged
from exam import make
from sets import body
RUN, LAST = "final200", 200; STEPS = list(range(0, LAST + 1, 10))
FEATURED = [([4, 0.7, 0.8], "Four legs"), ([5, 0.8, 0.8], "Five legs"), ([2, 1.2, 0.9], "Two legs")]
GROUP_BODY = [4, 0.7, 0.9]                       # a training body: its real groups of eight, as the model practised on it
STORY_BODY = [3, 1.3, 0.7]
STORIES = [("trial", 20), ("trial2", 20), ("trial3", 20), (RUN, LAST)]


def signals(rows):
    from sandbox import run_batch
    J = [dict(code=r["code"], gait=len(make(r["spec"])["M"])) for r in rows]
    with ThreadPoolExecutor(3) as ex: out = [x for p in ex.map(run_batch, [J[k:k + 32] for k in range(0, len(J), 32)]) for x in p]
    for r, (s, e) in zip(rows, out):
        r["sig"] = None if e or len(s) != 300 else s; assert (r["sig"] is None) == r["crashed"], "an answer behaved differently the second time"


def film(a):
    """Film the world whose distance is closest to the scored one. Whole centimetres, stored as small differences."""
    spec, sig, fps = a; b = make(spec)
    if sig is None: return dict(f=None)
    R = [nudged(b, sig, w) for w in range(WORLDS)]; D = [describe(b, r) for r in R]; m = median(d["total"] for d in D)
    w = min(range(WORLDS), key=lambda i: abs(D[i]["total"] - m)); F = R[w]["frames"]; now = [round(100 * v) for v in F[0]]; first, raw = now[:], []
    for f in F[30 // fps::30 // fps]:
        d = [max(-127, min(127, round(100 * v) - n)) for v, n in zip(f, now)]; now = [n + e for n, e in zip(now, d)]; raw += d
    off = max(abs(100 * v - n) for v, n in zip(F[len(F) - 1 - (len(F) - 1) % (30 // fps)], now)); assert off < 30, ("film drifted", off)
    return dict(s=first, f=base64.b64encode(struct.pack(f"{len(raw)}b", *raw)).decode(), fell=not D[w]["ok"], fps=fps)


def moves(rows):
    """How many really different movements each group of 16 holds. Different wording can move a creature the same way."""
    key = [None if r["sig"] is None else str([[round(v, 2) for v in q] for q in r["sig"]]) for r in rows]
    return mean(len(set(key[i:i + 16]) - {None}) for i in range(0, len(key), 16))


if __name__ == "__main__":
    load = lambda n, k: json.load(open(ROOT / "runs" / n / f"test-{k}.json")); T = {k: load(RUN, k) for k in STEPS}; S = [load(n, k) for n, k in STORIES]
    specs = [r["spec"] for r in T[0][::16]]; assert all([r["spec"] for r in t[::16]] == specs for t in [*T.values(), *S]); best = {}
    sets = json.load(open(HERE / "sets.json")); best = {tuple(d["spec"]): d["best"] for d in sets["dev"] + sets["train"]}
    groups = {}
    for l in open(ROOT / "runs" / RUN / "answers.jsonl"):
        a = json.loads(l)
        if a["spec"] == GROUP_BODY: groups.setdefault(a["step"], []).append(a)
    have = sorted(groups); races = sorted({min(have, key=lambda s: abs(s - w)) for w in (1, 25, 50, 75, 100, 125, 150, 175, 200)}); assert all(len(groups[k]) == 8 for k in races)
    past = json.load(open(ROOT / "runs" / RUN / "past.json"))
    X = {m: [r for r in json.load(open(ROOT / "runs/exam" / f"{m}.json"))] for m in ("untrained", "memory200")}; count = len(X["untrained"]) // 16
    pairs = [(X["untrained"][16 * i:16 * i + 16], X["memory200"][16 * i:16 * i + 16]) for i in range(count)]; assert all(len({str(r["spec"]) for r in a + b}) == 1 for a, b in pairs)
    pairs.sort(key=lambda p: ("main", "six", "worms").index(p[0][0]["group"]) * 100 + (p[0][0]["spec"][0] if p[0][0]["group"] == "main" else 0) + mean(r["metres"] for r in p[1]) / 1000)     # by kind, then by distance after training
    middle = [sorted(b, key=lambda r: r["metres"])[8] for _, b in pairs]
    every = [r for t in [*T.values(), *S, *(groups[k] for k in races), middle] for r in t]; signals(every)
    typical = lambda t, s: sorted((r for r in t if r["spec"] == s), key=lambda r: r["metres"])[8]
    jobs, spot = [], {}
    def add(k, r, fps=15): spot[k] = (len(jobs), r); jobs.append((r["spec"], r["sig"], fps))
    for k in STEPS: [add(("t", k, i), typical(T[k], s)) for i, s in enumerate(specs)]
    for k in races: [add(("g", k, i), r) for i, r in enumerate(groups[k])]
    for i, t in enumerate(S): add(("s", i), typical(t, STORY_BODY), 30)
    for i, x in enumerate(middle): add(("x", i), x)
    with Pool(8) as pool:
        F = pool.map(film, jobs, chunksize=2); hz = [pool.map(speed, [r["sig"] for r in t if r["sig"]], chunksize=8) for t in S]
    def look(k, **more): i, r = spot[k]; return dict(F[i], d=r["metres"], **more)
    shape = lambda s: dict(kind="legged", n=s[0], gap=s[1], high=s[2], M=body(s)["M"], best=best[tuple(s)])
    facts = lambda t: dict(metres=round(mean(r["metres"] for r in t), 3), over=round(mean(r["metres"] > 1 for r in t), 3), crashed=round(mean(r["crashed"] for r in t), 3), reward=round(mean(r["reward"] for r in t), 3), programs=len({r["code"] for r in t}), moves=round(moves(t), 1))
    log = [json.loads(l) for l in open(ROOT / "runs" / RUN / "log.jsonl")]
    run = dict(every=10, last=LAST, facts=[facts(T[k]) for k in STEPS], rewards=[r["reward"] for r in log if "step" in r], tied=[r["tied"] for r in log if "step" in r],
               brain=json.load(open(ROOT / "runs" / RUN / "brain.json")),
               bodies=[dict(shape(s), runs=[look(("t", k, i)) for k in STEPS]) for i, s in enumerate(specs)],
               featured=[dict(at=specs.index(s), name=n, code=[typical(T[k], s)["code"].strip() for k in STEPS]) for s, n in FEATURED],
               race=dict(shape(GROUP_BODY), at=races, groups=[[look(("g", k, i), r=spot["g", k, i][1]["reward"]) for i in range(8)] for k in races], past=[past.get(f"{k}|{GROUP_BODY}") for k in races]),
               story=dict(shape(STORY_BODY), runs=[look(("s", i), step=k, shake=round(sum(h > 4 for h in hz[i]) / len(S[i]), 3), hz=round(speed(typical(S[i], STORY_BODY)["sig"]), 1), **{"all": facts(S[i])}) for i, (n, k) in enumerate(STORIES)]))
    def plain(s): b = make(s); return dict(kind=b["kind"], n=s[1] if s[0] == "worm" else s[0], gap=s[2] if s[0] == "worm" else s[1], high=s[-1], M=b["M"])
    main = [p for p in pairs if p[0][0]["group"] == "main"]; both = lambda f: [round(mean(f(r) for p in main for r in p[j]), 4) for j in (0, 1)]
    run["exam"] = dict(metres=both(lambda r: r["metres"]), over=both(lambda r: r["metres"] > 1), crashed=both(lambda r: r["crashed"]), score=both(lambda r: r["reward"]), better=sum(mean(r["reward"] for r in b) > mean(r["reward"] for r in a) for a, b in main),
        bodies=[dict(plain(a[0]["spec"]), group=a[0]["group"], was=round(mean(r["metres"] for r in a), 2), now=round(mean(r["metres"] for r in b), 2), runs=[look(("x", i))]) for i, (a, b) in enumerate(pairs)])
    p = ROOT / "site" / "run.js"; p.write_text("// Real training data, built by walk/page_real.py from runs/. No simulated training.\nwindow.RUN = " + json.dumps(run, separators=(",", ":")).replace("<", "\\u003c") + ";\n")
    for k, f in zip(STEPS, run["facts"]): print(k, f, [round(b["runs"][k // 10]["d"], 1) for b in run["bodies"]], "fell", [i + 1 for i, b in enumerate(run["bodies"]) if b["runs"][k // 10].get("fell")])
    for r in run["story"]["runs"]: print("story", {k: v for k, v in r.items() if k not in "sf"})
    print("exam", {k: v for k, v in run["exam"].items() if k != "bodies"}, len(run["exam"]["bodies"]), "bodies, fell", sum(bool(b["runs"][0].get("fell")) for b in run["exam"]["bodies"]))
    print("races", [(k, [r["r"] for r in g]) for k, g in zip(races, run["race"]["groups"])]); print(p.stat().st_size // 1024, "KB")
