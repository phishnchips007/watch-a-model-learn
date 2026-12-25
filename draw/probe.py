"""Baseline probe: how well does the untrained model do? Usage: python draw/probe.py [samples per brief]"""
import json, re, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from briefs import RULES, all_briefs, judge
from sandbox import clean, run_batch
import mlx.core as mx
from mlx_lm import batch_generate, load
from mlx_lm.sample_utils import make_sampler

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
K = int(sys.argv[1]) if len(sys.argv) > 1 else 8

LANDER = """You fly a rocket by writing Python. Define control(x, y, vx, vy, fuel) and return a tuple (side, up).
It is called every 0.1 seconds. y is the height above the ground, x is the distance from the landing pad at x = 0. Velocities vx, vy are in metres per second, positive means right and up.
side is between -1 and 1 and accelerates the rocket sideways by up to 1.5 m/s2. up is between 0 and 1 and accelerates it upwards by up to {power} m/s2. Gravity pulls down at {g} m/s2.
The rocket starts at x = {x}, y = {y}, vx = {vx}, vy = {vy} with {fuel} seconds of fuel at full power.
Land within 2 metres of the pad, touching down slower than 2 m/s vertically and 1 m/s sideways, before the fuel runs out.
Reply with one Python code block and nothing else."""
FLIGHTS = [dict(zip(("x", "y", "vx", "vy", "g", "power", "fuel"), v)) for v in [
    (0, 50, 0, 0, 1.6, 4, 40), (0, 100, 0, -5, 1.6, 4, 40), (10, 60, 0, 0, 1.6, 4, 40), (-20, 80, 0, 0, 1.6, 4, 40), (30, 100, -2, -4, 1.6, 4, 45),
    (-15, 60, 3, 0, 1.6, 4, 40), (0, 80, 2, -3, 3.7, 8, 40), (20, 90, 0, -5, 3.7, 8, 40), (-30, 120, 1, -6, 3.7, 8, 45), (40, 120, -3, -8, 3.7, 8, 45)]]


def land(path):
    if not path or path[-1][1] > 0: return dict(landed=False)
    x, y, vx, vy, fuel = path[-1]
    return {"landed": True, "on the pad": abs(x) <= 2, "soft": abs(vy) <= 2, "no sideways slide": abs(vx) <= 1, "fuel left": fuel > 0}


def code_of(t):
    m = re.search(r"```(?:python)?\s*\n(.*?)(?:```|\Z)", t, re.S)
    return m[1] if m else t


B = all_briefs()
tasks = [(b["id"], RULES + "\n\nBrief: " + b["text"]) for b in B] + [(f"lander-{i}", LANDER.format(**f)) for i, f in enumerate(FLIGHTS)]
model, tok = load(MODEL); mx.random.seed(0)
prompts, owner = [], []
for i, (_, text) in enumerate(tasks):
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True)
    for _ in range(K): prompts.append(ids); owner.append(i)
t = time.time(); texts = []
for s in range(0, len(prompts), 48):
    texts += batch_generate(model, tok, prompts[s:s + 48], max_tokens=500, sampler=make_sampler(temp=0.8, top_p=0.95)).texts
    print(f"{len(texts)}/{len(prompts)} answers, {time.time() - t:.0f}s", flush=True)

jobs = [dict(code=code_of(x), **({"sim": FLIGHTS[o - len(B)]} if o >= len(B) else {})) for x, o in zip(texts, owner)]
runs = [r for s in range(0, len(jobs), 40) for r in run_batch(jobs[s:s + 40])]
rows = []
for o, j, (out, err) in zip(owner, jobs, runs):
    if o < len(B):
        shapes = None if err else clean(out); checks = judge(B[o], shapes); fam = B[o]["family"]
    else:
        shapes = out; checks = land(None if err else out); fam = "lander"
    rows.append(dict(id=tasks[o][0], family=fam, code=j["code"], out=shapes, error=err, checks=checks, solved=all(checks.values())))
Path("runs").mkdir(exist_ok=True)
json.dump(dict(model=MODEL, samples=K, temperature=0.8, seconds=round(time.time() - t), rows=rows), open("runs/baseline.json", "w"))

print(f"\n{'family':10s} solved  checks passed  crashed  briefs solved sometimes")
for fam in list(dict.fromkeys(r["family"] for r in rows)) + ["ALL DRAWING"]:
    q = [r for r in rows if r["family"] == fam or (fam == "ALL DRAWING" and r["family"] != "lander")]
    ids = {}
    for r in q: ids.setdefault(r["id"], []).append(r["solved"])
    part = sum(sum(r["checks"].values()) / len(r["checks"]) for r in q) / len(q)
    print(f"{fam:10s} {sum(r['solved'] for r in q) / len(q):6.1%}  {part:12.1%}  {sum(bool(r['error']) for r in q) / len(q):6.1%}  {sum(0 < sum(v) < len(v) for v in ids.values())}/{len(ids)}")
