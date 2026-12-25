"""Teach the model to walk with GRPO, on this Mac.

    python walk/train.py check          prove the parts work (about a minute)
    python walk/train.py run NAME 20    train for 20 steps, testing on unseen bodies before and after
    python walk/train.py run NAME 150 OLD 50    continue run OLD from its step 50, up to step 150

One step: pick bodies -> write 8 programs for each -> run them in the sandbox -> physics gives a reward
-> programs better than their group's average become more likely, worse ones less likely.
"""
import json, math, random, sys, time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path
from statistics import mean, pstdev
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "draw")]
from reward import CRASH, TRIED, examine, grade
from sets import body

# ---- the settings: predict what each one does before you change it ----
BODIES, GROUP = 8, 8        # bodies per step, answers per body (64 answers a step)
RATE = 5e-5                 # learning rate: how big each change to the weights is
HEAT = 0.8                  # sampling temperature: higher means more varied answers
RANK, SCALE = 16, 2.0       # size and strength of the trained LoRA weights
LEASH = 0.03                # cost of drifting from the original model. 0 lets it collapse onto one answer, too high stops it learning
ALIKE = 0.25                # stop if fewer than this share of answers are different, two steps in a row
MEMORY = 1                  # past answers each group also competes with, so good finds aren't forgotten. 0 switches it off
NEAR = 0.05                 # past answers within this much of the best one for that body may be picked
SOFT = 0.05                 # stops tiny reward differences from counting as much as big ones
BROKEN = 0.6                # stop if this share of answers crash or run out of room, two steps in a row
LONGEST = 400               # tokens an answer may use
EXAM_TRIES = 16             # answers per body when testing
MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
KEYS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def judge(a):
    """Runs in a separate process: physics and reward for one answer."""
    spec, best, sig = a
    if sig is None: return dict(reward=CRASH, metres=0.0, smooth=0.0, calm=1.0, drag=0.0, crashed=True)
    e = examine(body(spec), sig)
    return dict(reward=grade(e, best), metres=round(e["total"], 3), smooth=round(e["smooth"], 3), calm=round(e["calm"], 3), drag=round(e["drag"], 3), crashed=False)


def score(pool, items, codes):
    """items: one dict(spec, best) per answer."""
    from sandbox import run_batch
    jobs = [dict(code=c, gait=2 * i["spec"][0]) for i, c in zip(items, codes)]
    with ThreadPoolExecutor(3) as ex: out = [r for part in ex.map(run_batch, [jobs[s:s + 22] for s in range(0, len(jobs), 22)]) for r in part]
    return pool.map(judge, [(i["spec"], i["best"], None if e or len(s) != 300 else s) for i, (s, e) in zip(items, out)], chunksize=1)


def advantages(rewards):
    """How much better each answer did than its own group. A group where all tie teaches nothing."""
    m, s = mean(rewards), pstdev(rewards)
    return [(r - m) / (s + SOFT) for r in rewards] if s > 1e-6 else [0.0] * len(rewards)


class Memory:
    """The best answers found so far for each training body. Text is stored, so it can be filled from an earlier run's log."""
    def __init__(self): self.best = {}

    def add(self, spec, code, reward):
        if reward <= TRIED: return
        row = {c: r for r, c in self.best.get(tuple(spec), [])}; row[code] = reward; top = max(row.values())
        self.best[tuple(spec)] = sorted(((r, c) for c, r in row.items() if r >= top - NEAR), reverse=True)[:8]

    def pick(self, spec, q, n):
        have = self.best.get(tuple(spec), []); return q.sample(have, min(n, len(have)))


class Learner:
    def __init__(self, seed=0):
        import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
        from mlx_lm import load
        from mlx_lm.tuner.trainer import grad_checkpoint
        from mlx_lm.tuner.utils import linear_to_lora_layers
        self.mx, self.nn = mx, nn
        mx.set_memory_limit(int(13e9)); mx.set_cache_limit(int(1e9)); mx.random.seed(seed)
        self.model, self.tok = load(MODEL); self.model.freeze()
        linear_to_lora_layers(self.model, 28, dict(rank=RANK, scale=SCALE, dropout=0.0, keys=KEYS))
        self.lora = [m for _, m in self.model.named_modules() if hasattr(m, "lora_a")]; assert len(self.lora) == 28 * len(KEYS)
        self.layer = type(self.model.model.layers[0]); self.plain = self.layer.__call__
        grad_checkpoint(self.model.model.layers[0]); self.saving = self.layer.__call__; self.layer.__call__ = self.plain
        self.opt = optim.AdamW(learning_rate=RATE, weight_decay=0.0, bias_correction=True)
        self.grad = nn.value_and_grad(self.model, self.loss)

    def write(self, specs, logprobs=False):
        """One answer per body listed. Returns dicts with the exact tokens sampled."""
        from mlx_lm import batch_generate
        from mlx_lm.sample_utils import make_sampler
        from probe import code_of, prompt
        P = [self.tok.apply_chat_template([{"role": "user", "content": prompt(body(s))}], add_generation_prompt=True) for s in specs]; self.model.eval(); out = []
        for k in range(0, len(P), 64):
            r = batch_generate(self.model, self.tok, P[k:k + 64], max_tokens=LONGEST, sampler=make_sampler(temp=HEAT), return_token_ids=True, return_logprobs=logprobs,
                               completion_batch_size=64, prefill_batch_size=16)
            for j, ids in enumerate(r.token_ids):
                cut = len(ids) >= LONGEST
                out.append(dict(prompt=P[k + j], ids=ids + ([] if cut else [self.tok.eos_token_id]), text=r.texts[j], code=code_of(r.texts[j]), cut=cut, lp=r.logprobs[j] if logprobs else None))
        self.mx.clear_cache(); return out

    def recall(self, spec, code):
        """Turn a remembered program back into the answer the model would have written."""
        from probe import prompt
        ids = self.tok.encode("```python\n" + code.strip("\n") + "\n```", add_special_tokens=False) + [self.tok.eos_token_id]
        return dict(prompt=self.tok.apply_chat_template([{"role": "user", "content": prompt(body(spec))}], add_generation_prompt=True), ids=ids)

    def spread(self, model, x, start, heat=HEAT):
        """Log-probability of every possible token at each place in the answer, at the temperature used for writing."""
        h = model.model(x[:, :-1])[:, start - 1:]
        z = model.model.embed_tokens.as_linear(h).astype(self.mx.float32) / heat
        return z - self.mx.logsumexp(z, axis=-1, keepdims=True)

    def logp(self, model, x, start, heat=HEAT):
        """Log-probability of the tokens that were actually written."""
        return self.mx.take_along_axis(self.spread(model, x, start, heat), x[:, start:, None], axis=-1)[..., 0]

    def original(self, x, start):
        """What the untrained model would have said: the same model with its trained part switched off."""
        for m in self.lora: m.scale = 0.0
        try: z = self.spread(self.model, x, start); self.mx.eval(z); return z
        finally:
            for m in self.lora: m.scale = SCALE

    def loss(self, model, x, start, weight, size, before):
        now = self.spread(model, x, start); lp = self.mx.take_along_axis(now, x[:, start:, None], axis=-1)[..., 0]
        drift = (self.mx.exp(now) * (now - before)).sum()                 # KL divergence, added up over the answer
        return -(lp.sum() * weight) / size + LEASH * drift / size, (lp.mean(), drift)

    def learn(self, answers, adv):
        """One GRPO update. Answers go through one at a time to keep memory low. Drift is the average per answer."""
        from mlx.utils import tree_map
        import mlx.optimizers as optim
        mx = self.mx; total, sure, drift = None, [], []; size = sum(len(a["ids"]) for a in answers); self.model.train()
        for a, v in zip(answers, adv):
            x = mx.array([a["prompt"] + a["ids"]]); n = len(a["prompt"]); before = self.original(x, n); self.layer.__call__ = self.saving
            try: (_, (lp, d)), g = self.grad(self.model, x, n, v, size, before); total = g if total is None else tree_map(lambda p, q: p + q, total, g); mx.eval(total, lp, d)
            finally: self.layer.__call__ = self.plain
            sure.append(lp.item()); drift.append(d.item())
        total, norm = optim.clip_grad_norm(total, 1.0); norm = norm.item()
        if not math.isfinite(norm): raise RuntimeError("the update is not a finite number, stopping")
        self.opt.update(self.model, total); mx.eval(self.model.parameters(), self.opt.state); mx.clear_cache()
        return dict(grad=norm, sure=mean(sure), drift=mean(drift))

    def save(self, path):
        from mlx.utils import tree_flatten
        self.mx.save_safetensors(str(path), dict(tree_flatten(self.model.trainable_parameters())))


def summary(R, answers):
    return dict(reward=round(mean(r["reward"] for r in R), 4), metres=round(mean(r["metres"] for r in R), 3), best=max(r["metres"] for r in R),
                walked=round(mean(r["reward"] > TRIED for r in R), 3), crashed=round(mean(r["crashed"] for r in R), 3),
                frantic=round(mean(r["calm"] < .5 for r in R), 3), drags=round(mean(r["drag"] > .2 for r in R), 3),
                tokens=round(mean(len(a["ids"]) for a in answers)), cut=round(mean(a["cut"] for a in answers), 3), different=round(len({a["code"] for a in answers}) / len(answers), 3))


def exam(L, pool, dev, seed):
    """Test on development bodies. The same random seed before and after keeps the comparison close."""
    L.mx.random.seed(seed); items = [d for d in dev for _ in range(EXAM_TRIES)]; A = L.write([i["spec"] for i in items]); R = score(pool, items, [a["code"] for a in A])
    return summary(R, A), [dict(spec=i["spec"], code=a["code"], **r) for i, a, r in zip(items, A, R)]


def history(name, last):
    """Every training answer up to a step, following a continued run back through the runs it came from."""
    home = HERE.parent / "runs" / name; s = json.load(open(home / "settings.json"))
    if s.get("continues"): yield from history(s["continues"], s["start"])
    yield from (a for a in map(json.loads, open(home / "answers.jsonl")) if a["step"] <= last)


def run(name, steps, old=None, start=0):
    out = HERE.parent / "runs" / name; out.mkdir(parents=True, exist_ok=False); S = json.load(open(HERE / "sets.json")); q = random.Random(1); pool = Pool(8); L = Learner()
    json.dump(dict(steps=steps, bodies=BODIES, group=GROUP, rate=RATE, heat=HEAT, rank=RANK, scale=SCALE, soft=SOFT, leash=LEASH, alike=ALIKE, longest=LONGEST, memory=MEMORY, near=NEAR, continues=old, start=start, model=MODEL, sets=S["hash"], reward=(HERE / "reward.py").read_text()), open(out / "settings.json", "w"), indent=1)
    log = open(out / "log.jsonl", "a"); note = lambda d: (log.write(json.dumps(d) + "\n"), log.flush(), print(json.dumps(d), flush=True)); t = time.time(); M = Memory()
    if old:
        home = HERE.parent / "runs" / old; L.model.load_weights(str(home / f"weights-{start}.safetensors"), strict=False)
        for a in history(old, start): M.add(a["spec"], a["code"], a["reward"])
    s, rows = exam(L, pool, S["dev"], 99); json.dump(rows, open(out / f"test-{start}.json", "w")); note(dict(test=start, **s, seconds=round(time.time() - t)))
    L.mx.random.seed(5 + start); deck = []; bad = same = 0
    for k in range(start + 1, steps + 1):
        if len(deck) < BODIES: deck = q.sample(S["train"], len(S["train"]))      # every body gets used before any repeats
        pick, deck = deck[:BODIES], deck[BODIES:]; items = [p for p in pick for _ in range(GROUP)]
        a = time.time(); A = L.write([i["spec"] for i in items]); b = time.time(); R = score(pool, items, [x["code"] for x in A]); c = time.time()
        past = [M.pick(p["spec"], q, MEMORY) for p in pick]; G = [advantages([r["reward"] for r in R[j * GROUP:(j + 1) * GROUP]] + [r for r, _ in past[j]]) for j in range(len(pick))]
        extra = [(L.recall(p["spec"], c), v) for p, m, g in zip(pick, past, G) for (_, c), v in zip(m, g[GROUP:])]
        u = L.learn(A + [a for a, _ in extra], [v for g in G for v in g[:GROUP]] + [v for _, v in extra]); d = time.time()
        for i, x, r in zip(items, A, R): M.add(i["spec"], x["code"], r["reward"])
        note(dict(step=k, **summary(R, A), tied=sum(not any(g) for g in G), recalled=round(mean([r for m in past for r, _ in m] or [0]), 3), grad=round(u["grad"], 4), sure=round(u["sure"], 3), drift=round(u["drift"], 2),
                  write=round(b - a), run=round(c - b), learn=round(d - c), memory=round(L.mx.get_peak_memory() / 1e9, 1)))
        with open(out / "answers.jsonl", "a") as f:
            for i, x, r in zip(items, A, R): f.write(json.dumps(dict(step=k, spec=i["spec"], code=x["code"], **r)) + "\n")
        if k % 5 == 0 or k == steps: L.save(out / f"weights-{k}.safetensors")
        if k % 25 == 0 and k < steps:                                             # a look at unseen bodies, then fresh random numbers for training
            s, rows = exam(L, pool, S["dev"], 99); L.mx.random.seed(1000 + k); json.dump(rows, open(out / f"test-{k}.json", "w")); note(dict(test=k, **s))
        bad = bad + 1 if mean(r["crashed"] or x["cut"] for r, x in zip(R, A)) > BROKEN else 0
        same = same + 1 if summary(R, A)["different"] < ALIKE else 0
        if same == 2: note(dict(stopped=k, why="answers are too alike to learn from")); steps = k; L.save(out / f"weights-{k}.safetensors"); break
        if bad == 2: note(dict(stopped=k, why="answers are falling apart")); steps = k; L.save(out / f"weights-{k}.safetensors"); break
    t = time.time(); s, rows = exam(L, pool, S["dev"], 99); json.dump(rows, open(out / f"test-{steps}.json", "w")); note(dict(test=steps, **s, seconds=round(time.time() - t))); pool.close()


def check():
    """Six proofs, on two bodies."""
    S = json.load(open(HERE / "sets.json")); L = Learner(); mx = L.mx; items = [d for d in S["train"][:2] for _ in range(4)]; A = L.write([i["spec"] for i in items], logprobs=True)
    def total(a, heat=HEAT): return L.logp(L.model, mx.array([a["prompt"] + a["ids"]]), len(a["prompt"]), heat)
    gap = max(abs(sum(a["lp"]) / len(a["lp"]) - total(a, 1.0)[0, :len(a["lp"])].mean().item()) for a in A)
    print(f"1. learning sees the same probabilities as writing: largest average gap {gap:.4f}", "PASS" if gap < .05 else "FAIL")
    with Pool(4) as pool: R = score(pool, items, [a["code"] for a in A])
    print("2. sandbox and physics gave rewards:", [r["reward"] for r in R])
    adv = [1.0, -1.0] * 4; old = [total(a).sum().item() for a in A]
    start = L.learn(A, adv)["drift"]
    for _ in range(4): u = L.learn(A, adv)
    move = [total(a).sum().item() - o for a, o in zip(A, old)]; up, down = mean(move[0::2]), mean(move[1::2])
    print(f"3. praised answers became more likely than criticised ones: {up:+.2f} against {down:+.2f}", "PASS" if up > down else "FAIL")
    old_leash, far = LEASH, u["drift"]; globals()["LEASH"] = 1.0
    import mlx.optimizers as optim; L.opt = optim.AdamW(learning_rate=RATE, weight_decay=0.0, bias_correction=True)     # forget earlier momentum, to test the leash alone
    for _ in range(5): u = L.learn(A, [0.0] * 8)
    globals()["LEASH"] = old_leash
    print(f"4. the untrained model starts with no drift ({start:.4f}), and the leash pulls drift back: {far:.2f} to {u['drift']:.2f}", "PASS" if abs(start) < .01 and u["drift"] < far else "FAIL")
    L.opt = optim.AdamW(learning_rate=RATE, weight_decay=0.0, bias_correction=True); m = Memory(); one = items[0]["spec"]; m.add(one, "old", .3); m.add(one, "best", .8); m.add(one, "worse", .2)
    kept = L.recall(one, A[0]["code"]); same = kept["ids"] == A[0]["ids"] or L.tok.decode(kept["ids"][:-1]).strip() == A[0]["text"].strip(); was = total(kept).sum().item(); g = advantages([.3] * 4 + [.8])
    for _ in range(3): L.learn(A[:4] + [kept], g)
    now = total(kept).sum().item(); print(f"6. memory keeps only the best ({m.best[tuple(one)]}), rebuilds the answer exactly ({same}), and makes it more likely in a group that would have tied: {was:.1f} to {now:.1f}", "PASS" if now > was and m.best[tuple(one)] == [(.8, "best")] and same else "FAIL")
    print("5. a tied group gives no praise or blame:", "PASS" if advantages([.1] * 8) == [0.0] * 8 else "FAIL", f"| peak memory {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    check() if sys.argv[1:2] == ["check"] else run(sys.argv[2], int(sys.argv[3]), *(sys.argv[4:5] + [int(v) for v in sys.argv[5:6]]))
