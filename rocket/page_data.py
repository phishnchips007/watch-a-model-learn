"""Builds site/rocket/run.js, the data behind the rocket page. Every flight is a saved program flown again in the sealed container,
and its result has to match the saved one. The brain's colors are measured from the saved weights. Nothing here is simulated training.

    python rocket/page_data.py brain       measure the weights (once, about a minute)
    python rocket/page_data.py             fly everything and write the file
"""
import base64, csv, json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
HERE = Path(__file__).parent; ROOT = HERE.parent; RUNS = ROOT / "runs"; ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
sys.path[:0] = [str(HERE), str(ROOT / "draw"), str(ROOT / "walk")]
from flight import RUNNER, fly, outcome, sets, starts
from sandbox import run_batch
FINAL, REPEAT, FAILED = "rocket-teach/1225-163341", "rocket-teach/1225-164447", "rocket-teach/1225-162155"; EVERY = 4
load = lambda p: json.load(open(RUNS / p))


def chain():
    """The versions the final model was built on, oldest first, with the training steps behind each."""
    out, name = [], load(FINAL + "/run.json")["builds_on"]
    while name: r = load(f"rocket/{name}/run.json"); out.append(("rocket/" + name, r["total_steps"])); name = r["builds_on"]
    return out[::-1] + [(FINAL, out[0][1] + load(FINAL + "/run.json")["steps"])]


def brain():
    """As in walk/brain_run.py: each cell is the size of one push training gave a weight matrix, as a share of that matrix."""
    import mlx.core as mx, numpy as np
    from huggingface_hub import snapshot_download
    from train import KEYS, MODEL, SCALE
    mx.set_default_device(mx.cpu); W = {}; C = chain(); V = np.zeros((len(C) + 1, 28, 7, 16))
    for f in Path(snapshot_download(MODEL, local_files_only=True)).glob("*.safetensors"): W.update(mx.load(str(f)))
    size = [[float(mx.linalg.norm(W[f"model.layers.{l}.{k}.weight"].astype(mx.float32)).item()) for k in KEYS] for l in range(28)]
    for i, (name, _) in enumerate(C):
        T = mx.load(str(RUNS / name / "weights.safetensors"))
        for l in range(28):
            for m, k in enumerate(KEYS):
                a, b = (np.array(T[f"model.layers.{l}.{k}.lora_{x}"].astype(mx.float32)) for x in "ab")
                V[i + 1, l, m] = np.linalg.svd(np.linalg.qr(a)[1] @ np.linalg.qr(b.T)[1].T, compute_uv=False) * SCALE / size[l][m]
    top = float(np.quantile(V[-1], .995)); whole = np.sqrt((V ** 2).sum(-1)); q = np.clip(np.round(255 * V / top), 0, 255).astype(np.uint8)
    json.dump(dict(steps=[0] + [s for _, s in C], top=top, most=whole.argmax(-1).tolist(), cells=base64.b64encode(q.tobytes()).decode()), open(RUNS / "rocket-page-brain.json", "w"))
    print("full color", f"{top:.3%}", "average push at each version", [f"{v:.2%}" for v in whole.mean((1, 2))])


def main():
    S = sets(); dev, exam, train = S["dev"], S["exam"], S["train"]; C = chain(); jobs = []
    def add(code, start, want=None): jobs.append((code, start, want)); return len(jobs) - 1
    def middle(rows, i): return sorted((r for r in rows if r["flight"] == i), key=lambda r: r["score"])[4]
    def saved(r, start): return add(r["code"], starts(start)[0], None if r["crashed"] else r["ends"][0]["landed"])
    count = lambda rows: sum(bool(e["landed"]) for r in rows for e in r["ends"])
    tests = [load("rocket-old-rules/untrained.json")] + [load(n + "/test.json") for n, _ in C]
    stages = [dict(step=s, landed=count(t), pick=[(saved(m, dev[i]), m["code"], i) for i in range(24) for m in [middle(t, i)]]) for s, t in zip([0] + [s for _, s in C], tests)]
    known = {sum(r["score"] for r in t) / len(t): t for d in sorted((RUNS / "rocket").iterdir()) if (d / "test.json").exists() for t in [json.load(open(d / "test.json"))]}
    def tested(score): k = min(known, key=lambda v: abs(v - score)); assert abs(k - score) < 2e-6, ("no saved run scored", score); return known[k]
    log = []
    for r in csv.DictReader(open(HERE / "results.tsv"), delimiter="\t", quoting=csv.QUOTE_NONE):
        t = load(FINAL + "/test.json") if r["memory_gb"] == "-" else tested(float(r["score"])); log.append(dict(t=t, kept=r["status"] == "keep", what=r["description"]))
    log.insert(-1, dict(t=load(FAILED + "/test.json"), kept=False, what="first try at teaching the improved programs, using rewards")); log.append(dict(t=load(REPEAT + "/test.json"), kept=False, what="the winning run again, with different luck"))
    tour, proven, evolved = load("rocket-evolve/tour.json"), load("rocket-evolve/proven.json"), load("rocket-evolve/evolved.json"); share = lambda c: sum(v for _, v in c[1]) / len(c[1]); first = max(tour, key=share)[0]
    grow = [dict(code=c, runs=[add(c, starts(dict(train[i], trial="page"))[1]) for i in range(48)]) for c in (first, proven[0][0])]
    E = [load("rocket-exam/untrained.json"), load("rocket-exam/exam.json")]; ex = [[saved(t[8 * i], exam[i]) for i in range(100)] for t in E]; by = [[count(t[8 * i:8 * i + 8]) for i in range(100)] for t in E]
    FEATURE = [int(a) for a in ARGS] or [10, 12, 23]
    for l in log: m = middle(l["t"], FEATURE[0]); l["run"] = saved(m, dev[FEATURE[0]]); l["landed"] = count(l.pop("t"))
    parts = [jobs[k:k + 40] for k in range(0, len(jobs), 40)]
    with ThreadPoolExecutor(3) as pool: raw = [x for p in pool.map(lambda p: run_batch([dict(code=c, starts=[s]) for c, s, _ in p], runner=RUNNER), parts) for x in p]
    P, wrong = [], 0
    for (code, s, want), (F, err) in zip(jobs, raw):
        if err or not F: P.append(None); wrong += want is not None; continue
        path = fly(s, F[0]); o = outcome(path); wrong += want is not None and o["landed"] != want; keep = list(range(0, len(path) - 1, EVERY)) + [len(path) - 1]
        P.append(dict(p=[v for i in keep for v in (round(path[i][0] * 10), round(path[i][1] * 10), round(9 * max(0, min(1, F[0][min(i, len(F[0]) - 1)][1]))) if path[i][4] > 0 else 0, round(path[i][2] * 10))], n=len(path) - 1, ok=o["landed"], down=o["down"], drop=round(o["drop"], 1), miss=round(o["miss"], 1), slide=round(o["slide"], 1)))
    print("flights", len(jobs), "| results that don't match the saved ones:", wrong); assert wrong == 0
    for i in range(24): print(i, dev[i], "".join("L" if (q := P[s["pick"][i][0]]) and q["ok"] else "." if not q else "u" if not q["down"] else "x" for s in stages))
    out = dict(every=EVERY, brain=load("rocket-page-brain.json"), dev=[dev[i] for i in FEATURE], at=FEATURE,
        stages=[dict(step=s["step"], landed=s["landed"], runs=[P[s["pick"][i][0]] for i in FEATURE], code=[s["pick"][i][1].strip() for i in FEATURE]) for s in stages],
        log=[dict(landed=l["landed"], kept=l["kept"], what=l["what"], run=P[l["run"]]) for l in log],
        rounds=[h["best"] for h in evolved["history"]], grow=[dict(code=g["code"].strip(), runs=[P[j] for j in g["runs"]]) for g in grow], practice=[train[i] for i in range(48)],
        exam=dict(flights=exam, landed=[count(t) for t in E], by=by, runs=[[P[j] for j in e] for e in ex]))
    f = ROOT / "site" / "rocket" / "run.js"; f.parent.mkdir(exist_ok=True); f.write_text("// Real training data, built by rocket/page_data.py from runs/. No simulated training.\nwindow.RUN = " + json.dumps(out, separators=(",", ":")).replace("<", "\\u003c") + ";\n")
    print(f.stat().st_size // 1024, "KB | grow", [sum(bool(r and r["ok"]) for r in g["runs"]) for g in out["grow"]], "| exam", out["exam"]["landed"], [sum(bool(r and r["ok"]) for r in e) for e in out["exam"]["runs"]], "| stages", [s["landed"] for s in stages], "| log", len(log)); print(first)


if __name__ == "__main__": brain() if ARGS == ["brain"] else main()
