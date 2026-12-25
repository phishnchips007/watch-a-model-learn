"""The model improves its own rocket programs. Nothing here trains it, and only practice flights are used.

    python rocket/evolve.py START OUT ROUNDS      START: a JSON list whose items begin with a program the model wrote

Each round shows the original, untrained model two of its own programs with their results and asks for a better one
(best-shot prompting, from Google DeepMind's FunSearch; telling the model how each launch failed follows Meta's RLEF).
New programs fly 16 practice flights. The best then fly all 48 again every round, always from new starts, and are
ranked on every launch they have ever flown, so one lucky round can't put a program on top.
"""
import importlib.util, json, random, re, sys, time
from multiprocessing import freeze_support
from pathlib import Path
HERE = Path(__file__).parent; ARGS = sys.argv[1:]; sys.path[:0] = [str(HERE)]
from flight import judge, sets
WRITE, KEEP, HEAT = 48, 10, 0.8            # new programs per round, programs re-flown each round, how varied the writing is
BANDS = ((50, 80, "50 to 75 m"), (80, 100, "80 to 95 m"), (100, 126, "100 m or higher"))
ASK = """You fly rockets by writing Python. Define control(x, y, vx, vy, fuel) and return a tuple (side, up).
It is called every 0.1 seconds. y is the height above the ground, x is the distance from the landing pad at x = 0. Velocities vx, vy are in metres per second, positive means right and up.
side is between -1 and 1 and accelerates the rocket sideways by up to 1.5 m/s2. up is between 0 and 1 and accelerates it upwards. Gravity pulls it down. Fuel starts at 45 seconds at full power.
Land within 2 metres of the pad, touching down slower than 2 m/s vertically and 1 m/s sideways, before the fuel runs out.
The same program must work from many different starts, 50 to 120 metres up and up to 40 metres to either side.

Here are two earlier programs and how they did, the better one last.

Version 0
```python
{a}
```
{ra}

Version 1
```python
{b}
```
{rb}

Write version 2, a program that lands more often than both. Reply with one Python code block and nothing else."""


def tool(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def plain(code): return re.sub(r"\s+", "", code)


def share(ends): return sum(e["landed"] for _, e in ends) / max(1, len(ends))


def report(ends, T):
    """What the model is told about a program: landings by starting height, and how the misses failed."""
    out = []
    for low, high, name in BANDS:
        E = [e for i, e in ends if low <= T[i]["y"] < high]; miss = [e for e in E if not e["landed"]]; n = lambda f: sum(map(f, miss))
        why = [f"{k} {w}" for k, w in ((n(lambda e: e["fuel"] <= 0), "ran out of fuel"), (n(lambda e: e["fuel"] > 0 and e["drop"] > 2), "hit the ground too fast"), (n(lambda e: e["fuel"] > 0 and e["miss"] > 2), "missed the pad"), (n(lambda e: e["fuel"] > 0 and e["slide"] > 1), "were sliding sideways")) if k]
        out.append(f"From {name}: landed {len(E) - len(miss)} of {len(E)}." + (" " + ", ".join(why) + "." if why else ""))
    return "\n".join(out)


def fly(codes, flights, T, new):
    """Fly each program from starts it has never met. The first launch is always the described start, so only the other two count."""
    jobs = [(c, i) for c in codes for i in flights]; R = judge([dict(T[i], trial=new) for _, i in jobs], [c for c, _ in jobs]); lost = dict(landed=False, fuel=1, drop=99, miss=99, slide=99); out = {c: [] for c in codes}
    for (c, i), r in zip(jobs, R): out[c] += [(i, e) for e in (r["ends"][1:] or [lost, lost])]
    return out


def main():
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler
    import mlx.core as mx
    code_of = tool("walk_probe", HERE.parent / "walk" / "probe.py").code_of; T = sets()["train"]; q = random.Random(11); mx.random.seed(11); mx.set_memory_limit(int(13e9)); mx.set_cache_limit(int(1e9))
    began = time.time(); start = []; [start.append(x[0]) for x in json.load(open(ARGS[0])) if x[0] not in start]; model, tok = load("Qwen/Qwen2.5-Coder-1.5B-Instruct"); past = {}; seen = set(map(plain, start)); history = []
    for c, e in fly(start[:32], range(0, 48, 3), T, "start").items(): past[c] = e
    for k in range(1, int(ARGS[2]) + 1):
        best = sorted(past, key=lambda c: -share(past[c]))[:KEEP]
        for c, e in fly(best, range(48), T, f"round {k}").items(): past[c] = past[c] + e
        proven = sorted((c for c in past if len(past[c]) >= 96), key=lambda c: -share(past[c])); parents, ways = [], set()       # programs that fly the same count once
        for c in proven:
            w = round(share(past[c]), 4)
            if w not in ways: ways.add(w); parents.append(c)
        parents = parents[:6]; asks = []
        for _ in range(WRITE): a, b = sorted(q.sample(parents, 2), key=lambda c: share(past[c])); asks.append(ASK.format(a=a.strip(), ra=report(past[a], T), b=b.strip(), rb=report(past[b], T)))
        P = [tok.apply_chat_template([{"role": "user", "content": a}], add_generation_prompt=True) for a in asks]; r = batch_generate(model, tok, P, max_tokens=400, sampler=make_sampler(temp=HEAT), completion_batch_size=48, prefill_batch_size=16); mx.clear_cache(); kids = []
        for t in r.texts:
            c = code_of(t)
            if c and plain(c) not in seen: seen.add(plain(c)); kids.append(c)
        for c, e in fly(kids, sorted(q.sample(range(48), 16)), T, f"new {k}").items(): past[c] = e
        top = proven[0]; history.append(dict(round=k, best=round(share(past[top]), 4), launches=len(past[top]), new=len(kids), seconds=round(time.time() - began))); print(json.dumps(history[-1]), "|", report(past[top], T).replace("\n", " "), flush=True)
        json.dump(dict(history=history, programs=[[c, round(share(past[c]), 4), len(past[c])] for c in sorted((c for c in past if len(past[c]) >= 96), key=lambda c: -share(past[c]))]), open(ARGS[1], "w"))
    print(top)


if __name__ == "__main__": freeze_support(); main()
