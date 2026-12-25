"""LOCKED. Trains with rocket/knobs.py for a fixed 10 minutes, tests the result, and prints a summary.

    python rocket/lab.py > run.log 2>&1            one experiment
    python rocket/lab.py again > run.log 2>&1      the same change again with different luck, to double-check a win
    python rocket/lab.py crown RUN                 make a finished run the version the next experiments build on

The routine around it (change, commit, run, log, keep or discard) is in rocket/program.md, which follows
karpathy/autoresearch. A run starts from the best version so far
(runs/rocket/best.json), or from the original model if there is none, and remembers the best practice programs from
every finished run, kept or discarded. The score comes from 24 development flights,
8 answers each. The 100 exam flights can't be reached from here.
"""
import importlib, json, random, sys, time
from multiprocessing import freeze_support
from pathlib import Path
from statistics import mean
HERE = Path(__file__).parent; OUT = HERE.parent / "runs" / "rocket"
sys.path[:0] = [str(HERE), str(HERE.parent / "walk"), str(HERE.parent / "draw")]
import train as T
from probe import code_of
from flight import fingerprint, judge, prompt, sets

MINUTES, TRIES, SEED = 10, 8, 99


class Pilot(T.Learner):
    """The part 1 learner, with rocket instructions."""
    def __init__(self, knobs):
        T.RATE, T.HEAT, T.LEASH = knobs.RATE, knobs.HEAT, knobs.LEASH; super().__init__()

    def ask(self, f): return self.tok.apply_chat_template([{"role": "user", "content": prompt(f)}], add_generation_prompt=True)

    def spread(self, model, x, start, heat=None): return super().spread(model, x, start, heat or T.HEAT)

    def write(self, flights, heat=None):
        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler
        P = [self.ask(f) for f in flights]; self.model.eval(); out = []
        for k in range(0, len(P), 64):
            r = batch_generate(self.model, self.tok, P[k:k + 64], max_tokens=T.LONGEST, sampler=make_sampler(temp=heat or T.HEAT), return_token_ids=True, completion_batch_size=64, prefill_batch_size=16)
            for j, ids in enumerate(r.token_ids):
                cut = len(ids) >= T.LONGEST; out.append(dict(prompt=P[k + j], ids=ids + ([] if cut else [self.tok.eos_token_id]), code=code_of(r.texts[j]), cut=cut))
        self.mx.clear_cache(); return out

    def recall(self, f, code): return dict(prompt=self.ask(f), ids=self.tok.encode("```python\n" + code.strip("\n") + "\n```", add_special_tokens=False) + [self.tok.eos_token_id])


def test(L, dev):
    """Always at the same heat and seed, whatever the knobs say, so experiments stay comparable."""
    L.mx.random.seed(SEED); F = [f for f in dev for _ in range(TRIES)]; A = L.write(F, heat=0.8); R = judge(F, [a["code"] for a in A])
    return [dict(flight=i // TRIES, code=a["code"], cut=a["cut"], **r) for i, (a, r) in enumerate(zip(A, R))]


def summary(rows):
    return dict(score=mean(r["score"] for r in rows), landed=100 * mean(r["landed"] for r in rows), crashed=100 * mean(r["crashed"] for r in rows), programs=len({r["code"] for r in rows}))


def check_lock(): assert json.load(open(HERE / "locked.json")) == fingerprint(), "a locked file changed"


def best_so_far():
    f = OUT / "best.json"; return json.load(open(f)) if f.exists() else None


def remember(again):
    """Every practice program from every finished run, with its locked result. Only practice flights are in there, never test flights.
    A repeat leaves out its own first try (same knobs, same starting version), so the second win is independent."""
    same = (HERE / "knobs.py").read_text(); base = (best_so_far() or {}).get("run"); found = {}
    for d in sorted(d.parent for d in OUT.glob("*/run.json")):
        if again and (d / "knobs.py").read_text() == same and json.load(open(d / "run.json"))["builds_on"] == base: continue
        for line in open(d / "answers.jsonl"): a = json.loads(line); found[a["flight"], a["code"]] = {k: a[k] for k in ("crashed", "score", "landed", "ends", "error")}
    return [(i, code, r) for (i, code), r in found.items()]


def practise(L, K, train, out, luck, memory):
    """memory: past programs with their locked results, so they can be graded again if the practice reward has changed."""
    began = time.time(); k = 0; q = random.Random(luck); L.mx.random.seed(5 + luck); best, seen, kept = {}, {}, {}
    for i, code, r in memory: best.setdefault(i, []).append((float(K.reward(r)), code)); kept[i, code] = r
    for i in best: top = max(best[i])[0]; best[i] = sorted((b for b in best[i] if b[0] >= top - K.NEAR), reverse=True)[:8]
    while time.time() - began < 60 * MINUTES:                               # the step under way when time runs out is finished
        k += 1; t = time.time(); done = (t - began) / (60 * MINUTES); pick = list(K.choose(train, k, done, q, seen)); assert len(pick) == K.BODIES
        F = [train[i] for i in pick for _ in range(K.GROUP)]; A = L.write(F); R = judge(F, [a["code"] for a in A]); G = [float(K.reward(r)) for r in R]; extra, adv = [], []
        for j, i in enumerate(pick):
            mine = G[j * K.GROUP:(j + 1) * K.GROUP]; have = best.get(i, []); past = q.sample(have, min(K.MEMORY, len(have))); v = T.advantages(mine + [r for r, _ in past])
            adv += v[:K.GROUP]; extra += [(L.recall(train[i], c), w) for (_, c), w in zip(past, v[K.GROUP:])]; seen.setdefault(i, []).append(mean(mine))
        u = L.learn(A + [a for a, _ in extra], adv + [w for _, w in extra])
        for i, a, g, r in zip([i for i in pick for _ in range(K.GROUP)], A, G, R):
            kept[i, a["code"]] = r; row = {c: r for r, c in best.get(i, [])}; row[a["code"]] = g; top = max(row.values()); best[i] = sorted(((r, c) for c, r in row.items() if r >= top - K.NEAR), reverse=True)[:8]
        s = dict(step=k, reward=round(mean(G), 4), score=round(mean(r["score"] for r in R), 4), landed=round(mean(r["landed"] for r in R), 4), crashed=round(mean(r["crashed"] for r in R), 3),
                 cut=round(mean(a["cut"] for a in A), 3), different=round(len({a["code"] for a in A}) / len(A), 3), tied=sum(len(set(G[j:j + K.GROUP])) == 1 for j in range(0, len(G), K.GROUP)), drift=round(u["drift"], 2), seconds=round(time.time() - t))
        with open(out / "log.jsonl", "a") as f: f.write(json.dumps(s) + "\n")
        with open(out / "answers.jsonl", "a") as f:
            for i, a, r, g in zip([i for i in pick for _ in range(K.GROUP)], A, R, G): f.write(json.dumps(dict(step=k, flight=i, code=a["code"], reward=round(g, 4), **r)) + "\n")
        print(json.dumps(s), flush=True)
    json.dump([[i, c, kept[i, c]] for i in best for _, c in best[i]], open(out / "memory.json", "w")); return k, time.time() - began


def crown(name):
    """The next experiments build on this run."""
    d = OUT / name; rows = json.load(open(d / "test.json")); info = json.load(open(d / "run.json")); json.dump(dict(run=name, score=summary(rows)["score"], steps=info["total_steps"]), open(OUT / "best.json", "w"), indent=1); print(open(OUT / "best.json").read())


def main(again):
    K = importlib.import_module("knobs"); check_lock(); began = time.time(); out = OUT / time.strftime("%m%d-%H%M%S"); out.mkdir(parents=True); (out / "knobs.py").write_text((HERE / "knobs.py").read_text())
    S = sets(); L = Pilot(K); old = best_so_far(); before = old["steps"] if old else 0; memory = remember(again)
    if old: L.model.load_weights(str(OUT / old["run"] / "weights.safetensors"), strict=False)
    steps, trained = practise(L, K, S["train"], out, 1 + before + (1000 if again else 0), memory); json.dump(dict(builds_on=old and old["run"], again=again, steps=steps, total_steps=before + steps), open(out / "run.json", "w")); L.save(out / "weights.safetensors"); rows = test(L, S["dev"]); json.dump(rows, open(out / "test.json", "w")); check_lock(); s = summary(rows)
    print("---"); show = lambda k, v: print(f"{k + ':':18s}{v}")
    show("score", f"{s['score']:.6f}"); show("landed_percent", f"{s['landed']:.2f}"); show("crashed_percent", f"{s['crashed']:.1f}"); show("programs", s["programs"])
    show("training_seconds", f"{trained:.1f}"); show("total_seconds", f"{time.time() - began:.1f}"); show("peak_memory_gb", f"{L.mx.get_peak_memory() / 1e9:.1f}"); show("num_steps", steps); show("total_steps", before + steps); show("score_to_beat", f"{old['score']:.6f}" if old else "none"); show("saved_in", out.relative_to(HERE.parent))


if __name__ == "__main__":
    freeze_support(); crown(sys.argv[2]) if sys.argv[1:2] == ["crown"] else main(sys.argv[1:] == ["again"])
