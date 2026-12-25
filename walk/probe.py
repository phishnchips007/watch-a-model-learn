"""How far does the untrained model walk? Usage: python walk/probe.py [answers per body, or "rescore" to reuse saved answers]"""
import json, re, statistics as st, sys, time
from multiprocessing import Pool
from pathlib import Path
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent / "draw")]
from world import bodies, measure, simulate

RULES = """You make creatures walk by writing Python. Define a function move(part, t). It is called 30 times a second for every part of the body, where t is the time in seconds from 0 to 10. It returns two numbers, one for each of that part's two muscles.
Each number is between -1 and 1: -1 makes the muscle as short as possible, 0 is its resting length and 1 makes it as long as possible.
The goal is to travel as far as possible to the right in 10 seconds without falling over. A creature that holds still goes nowhere, so the muscles must keep moving.
Reply with one Python code block and nothing else. You may use the math module."""


def prompt(b):
    n = len(b["M"]) // 2
    call = (f"part is the leg number, from 1 to {n}. Return (back, front) for that leg." if b["kind"] == "legged"
            else f"part is the part number, from 1 to {n}. Return (bottom, top) for that part.")
    call += " For example, this creature holds still:\n```python\ndef move(part, t):\n    return 0, 0\n```"
    return f"{RULES}\n\n{b['text']}\n\n{call}"


def code_of(t):
    m = re.search(r"```(?:python)?\s*\n(.*?)(?:```|\Z)", t, re.S)
    return m[1] if m else t


def generate(prompts):
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler
    model, tok = load("Qwen/Qwen2.5-Coder-1.5B-Instruct"); mx.random.seed(0); out = []
    P = [tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True) for p in prompts]
    for s in range(0, len(P), 48): out += batch_generate(model, tok, P[s:s + 48], max_tokens=500, sampler=make_sampler(temp=0.8, top_p=0.95)).texts
    return out


def run(a):
    b, sig = a
    r = simulate(b, sig); return dict(distance=round(measure(b, sig), 3), upright=r["upright"], broken=r["broken"])


if __name__ == "__main__":
    from sandbox import run_batch
    again = sys.argv[1:] == ["rescore"]; old = json.load(open("runs/walk-baseline.json")) if again else None
    n = len(old) // len(bodies()) if again else int(sys.argv[1]) if len(sys.argv) > 1 else 12
    B = bodies(); ref = json.load(open(HERE / "reference.json"))
    own = [i for i in range(len(B)) for _ in range(n)]; t = time.time()
    codes = [r["code"] for r in old] if again else [code_of(x) for x in generate([prompt(B[i]) for i in own])]
    print(f"answers ready in {time.time() - t:.0f}s", flush=True); jobs = [dict(code=c, gait=len(B[i]["M"])) for c, i in zip(codes, own)]
    out = [r for s in range(0, len(jobs), 36) for r in run_batch(jobs[s:s + 36])]
    ok = [k for k, (sig, e) in enumerate(out) if not e and len(sig) == 300]
    with Pool() as pool: res = dict(zip(ok, pool.map(run, [(B[own[k]], out[k][0]) for k in ok])))
    rows = [dict(id=B[i]["id"], code=codes[k], error=out[k][1] if k not in res else None, still=k in res and all(r == out[k][0][0] for r in out[k][0]),
                 **res.get(k, dict(distance=0.0, upright=False, broken=False)), part=round(res[k]["distance"] / ref[B[i]["id"]]["best"], 3) if k in res else 0.0) for k, i in enumerate(own)]
    Path("runs").mkdir(exist_ok=True); json.dump(rows, open("runs/walk-baseline.json", "w"))
    print(f"{'body':12s} crashed  still  fell  average  best try  known best   spread in group")
    for b in B + [None]:
        q = [r for r in rows if b is None or r["id"] == b["id"]]; d = [r["distance"] for r in q]
        print(f"{b['id'] if b else 'ALL':12s} {sum(bool(r['error']) for r in q) / len(q):6.0%} {sum(r['still'] for r in q) / len(q):6.0%} {sum(not r['error'] and not r['upright'] for r in q) / len(q):5.0%} {st.mean(d):7.2f}m {max(d):7.2f}m {ref[b['id']]['best'] if b else 0:9.2f}m {st.pstdev(r['part'] for r in q):10.2f}")
    print("share of known best, average:", f"{st.mean(r['part'] for r in rows):.1%}", "| tries over 25%:", f"{sum(r['part'] > .25 for r in rows)}/{len(rows)}", "| backwards:", sum(r['distance'] < -.2 for r in rows))
