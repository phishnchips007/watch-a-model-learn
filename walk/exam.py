"""The final exam. Meant to run once.

    python walk/exam.py lock        fix the bodies, models, rules and seed, before any model sees an exam body
    python walk/exam.py rehearse    prove the exam works, using only bodies that were already used
    python walk/exam.py run         the exam. Saves as it goes; saved answers are never written again

Every number is averaged per body first, so a range comes from resampling bodies, not answers.
"""
import hashlib, json, math, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path
from statistics import mean
HERE = Path(__file__).parent; ROOT = HERE.parent; OUT = ROOT / "runs" / "exam"
sys.path[:0] = [str(HERE), str(HERE.parent / "draw")]
import sets
from reward import CRASH, TRIED, examine, grade, honest
from world import simulate, wave, worm

TRIES, SEED = 16, 2026
MODELS = dict(untrained=None, long150="runs/long150/weights-150.safetensors", memory200="runs/memory200/weights-200.safetensors")
RULES = ["Score = the training reward, averaged over 16 answers per body, then over bodies.",
         "The headline is memory200 against the untrained model on the main bodies (2 to 5 legs), reported whatever it shows.",
         "memory200 replaces long150 on the live page only if the 95% range of its score gain over long150 on the main bodies is entirely above zero.",
         "Bodies that cannot stand, or whose best known walk is 2 m or less, are dropped before any model runs (0.5 m for worms). This is the rule training and development bodies had.",
         "Six legs and worms are reported separately and never mixed into the headline.",
         "The single-recipe rival is the memory200 program that did best over the 12 development bodies, chosen before the exam.",
         "One run, one seed. No retraining or retuning afterwards."]


def make(spec):
    """spec: [legs, gap, height] or ["worm", parts, gap, thickness]"""
    if spec[0] != "worm": return sets.body(spec)
    b = worm(*spec[1:]); b["id"] = "worm{}-gap{}-thick{}".format(*spec[1:]); return b


def look(a):
    spec, p = a; b = make(spec)
    if p is None:
        r = simulate(b, [[0.0] * len(b["M"])] * 300); return r["upright"] and not r["broken"]
    return honest(examine(b, wave(b, *p)))


def judge(a):
    spec, best, sig = a
    if sig is None: return dict(reward=CRASH, metres=0.0, steady=0.0, smooth=0.0, calm=1.0, drag=0.0, crashed=True)
    e = examine(make(spec), sig)
    return dict(reward=grade(e, best), metres=round(e["total"], 3), steady=round(e["steady"], 3), smooth=round(e["smooth"], 3), calm=round(e["calm"], 3), drag=round(e["drag"], 3), crashed=False)


def score(pool, items, codes):
    from sandbox import run_batch
    jobs = [dict(code=c, gait=len(make(i["spec"])["M"])) for i, c in zip(items, codes)]
    with ThreadPoolExecutor(3) as ex: out = [r for part in ex.map(run_batch, [jobs[s:s + 22] for s in range(0, len(jobs), 22)]) for r in part]
    return pool.map(judge, [(i["spec"], i["best"], None if e or len(s) != 300 else s) for i, (s, e) in zip(items, out)], chunksize=2)


def known(pool, specs, floor):
    """Best known walk for each body, from the same 40 simple gaits every other body was measured with."""
    q = random.Random(11); G = [(q.uniform(.4, 2.8), q.uniform(-.5, .5), q.uniform(-math.pi, math.pi), q.uniform(.4, 1)) for _ in range(sets.TRIES)]
    stands = pool.map(look, [(s, None) for s in specs]); V = pool.map(look, [(s, p) for s in specs for p in G], chunksize=16); n = len(G)
    return [dict(spec=s, best=round(b, 2)) for i, s in enumerate(specs) if stands[i] and (b := max(V[i * n:(i + 1) * n])) > floor]


sha = lambda b: hashlib.sha256(b).hexdigest()[:16]


def lock():
    assert not (OUT / "locked.json").exists(), "the exam is already locked"
    S = json.load(open(HERE / "sets.json")); assert sha(json.dumps(S["exam"]).encode())[:12] == S["hash"]["exam"], "the exam list changed"
    q = random.Random(2026); six = [[6, g / 10, h / 10] for g in range(7, 17) for h in range(6, 11) if (g, h) != (7, 6)]
    worms = [["worm", n, g / 10, t / 10] for n in (3, 4, 5) for g in range(6, 10) for t in (4, 5) if (n, g, t) not in ((3, 8, 5), (4, 7, 4), (5, 6, 5))]     # three worms and one six-legged body were seen in the first free tests
    with Pool(10) as pool:
        groups = dict(main=known(pool, S["exam"], 2), six=known(pool, q.sample(six, 12), 2), worms=known(pool, q.sample(worms, 12), .5))
        dev = S["dev"]; R = json.load(open(ROOT / "runs/memory200/test-200.json")); C = list(dict.fromkeys(r["code"] for r in R if r["reward"] > TRIED))
        V = score(pool, [d for _ in C for d in dev], [c for c in C for _ in dev])
    own = [mean(v["reward"] for v in V[i * len(dev):(i + 1) * len(dev)]) for i in range(len(C))]; top = max(range(len(C)), key=own.__getitem__)
    used = {tuple(d["spec"]) for k in ("dev", "train") for d in S[k]}; every = [tuple(d["spec"]) for g in groups.values() for d in g]
    assert not used & set(every) and len(every) == len(set(every)), "an exam body was already used"
    OUT.mkdir(exist_ok=True); d = dict(rules=RULES, tries=TRIES, seed=SEED, when=time.strftime("%Y-%m-%d %H:%M"), models={k: v and [v, sha((ROOT / v).read_bytes())] for k, v in MODELS.items()},
        reward=sha((HERE / "reward.py").read_bytes()), world=sha((HERE / "world.py").read_bytes()), rival=dict(code=C[top], development=round(own[top], 4)), groups=groups)
    json.dump(d, open(OUT / "locked.json", "w"), indent=1)
    print("locked:", {k: f"{len(v)} of {n}" for (k, v), n in zip(groups.items(), (len(S["exam"]), 12, 12))}, "| rival on development bodies", round(own[top], 3))


def sit(groups, out, tries):
    """Every model answers every body. Scoring runs beside the next model's writing, since one uses the chip's GPU and the other its CPU."""
    import train; train.body = make; L = train.Learner(); items = [dict(d, group=g) for g, v in groups.items() for d in v for _ in range(tries)]; t = time.time()
    with Pool(8) as pool, ThreadPoolExecutor(1) as side:
        def finish(name, codes):
            f = out / f"{name}.json"
            if not f.exists(): json.dump([dict(i, code=c, **r) for i, c, r in zip(items, codes, score(pool, items, codes))], open(f, "w"))
            R = json.load(open(f)); print(name, "scored", {g: round(mean(r["reward"] for r in R if r["group"] == g), 4) for g in groups} if len(items) < 200 else len(R), f"{time.time() - t:.0f}s", flush=True)
        todo = []
        for name, w in MODELS.items():                                       # untrained first: a fresh learner has done no training
            f = out / f"{name}-answers.json"
            if f.exists(): codes = json.load(open(f))
            else:
                if w: L.model.load_weights(str(ROOT / w), strict=False)
                L.mx.random.seed(SEED); codes = [a["code"] for a in L.write([i["spec"] for i in items])]; json.dump(codes, open(f, "w"))
            print(name, "wrote", len(codes), f"{time.time() - t:.0f}s", flush=True); todo.append(side.submit(finish, name, codes))
        for x in todo: x.result()


def run():
    d = json.load(open(OUT / "locked.json")); assert d["rules"] == RULES and (d["tries"], d["seed"]) == (TRIES, SEED)
    for k, v in d["models"].items(): assert not v or sha((ROOT / v[0]).read_bytes()) == v[1], f"{k} changed since the lock"
    assert d["reward"] == sha((HERE / "reward.py").read_bytes()) and d["world"] == sha((HERE / "world.py").read_bytes()), "scoring changed since the lock"
    sit(d["groups"], OUT, TRIES)
    items = [x for g in ("main", "six") for x in d["groups"][g]]
    with Pool(8) as pool: json.dump([dict(i, **r) for i, r in zip(items, score(pool, items, [d["rival"]["code"]] * len(items)))], open(OUT / "rival.json", "w"))
    print("exam finished", flush=True)


def rehearse():
    import tempfile
    S = json.load(open(HERE / "sets.json")); B = {tuple(d["spec"]): d["best"] for d in S["dev"]}; R = json.load(open(ROOT / "runs/memory200/test-200.json"))[::4]
    with Pool(8) as pool:
        V = score(pool, [dict(spec=r["spec"], best=B[tuple(r["spec"])]) for r in R], [r["code"] for r in R])
        print("1. the exam scores old answers exactly as training did:", "PASS" if all(v["reward"] == r["reward"] and v["metres"] == r["metres"] for v, r in zip(V, R)) else "FAIL", len(R), "answers")
        K = known(pool, [d["spec"] for d in S["dev"]], 2); print("2. best known walks come out the same as before:", "PASS" if K == S["dev"] else "FAIL")
        extra = known(pool, [[6, .7, .6], ["worm", 5, .6, .5]], .5); print("3. six legs and worms can be measured:", extra)
        codes = ["import math\ndef move(p, t):\n    return math.sin(6 * t - p), math.sin(6 * t - p + 1.5)", "def move(p, t):\n    return 1 / 0"]
        print("   a hand-written wave and a crash score", [r["reward"] for r in score(pool, [x for x in extra for _ in codes], codes * len(extra))])
    with tempfile.TemporaryDirectory() as t: sit(dict(main=S["dev"][:4], extra=extra), Path(t), 4)


if __name__ == "__main__": dict(lock=lock, rehearse=rehearse, run=run)[sys.argv[1]]()
