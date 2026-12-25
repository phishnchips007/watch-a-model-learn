"""Teach the model the programs it improved itself. The judge and the test are the locked ones, exactly as they are.

    python rocket/teach.py PROVEN LUCK rewards     the reward trainer, with PROVEN as its starting memory
    python rocket/teach.py PROVEN LUCK copy        plain training on PROVEN: each step makes 16 answers that landed all three practice launches more likely

PROVEN is rocket/proven.json, the JSON list of programs from rocket/evolve.py that held up on fresh launches. "copy" is expert iteration (rejection-sampling
fine-tuning): train only on the model's own answers that are proven to work. Both start from the best version, train for 10 minutes on
practice flights only, and save to runs/rocket-teach. Neither changes runs/rocket/best.json.
"""
import json, random, sys, time
from multiprocessing import freeze_support
from types import SimpleNamespace
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import knobs as K, lab
RATE, BATCH = 1e-4, 16


def copy(L, train, out, luck, memory):
    """Plain training on proven answers. No rewards and no leash: every answer here has already landed."""
    good = [(i, c) for i, c, r in memory if r["landed"] == 1]; q = random.Random(luck); began = time.time(); k = 0; deck = []; L.original = lambda x, start: L.mx.zeros(1)
    print("proven answers to copy", len(good), "on", len({i for i, _ in good}), "practice flights", flush=True)
    while time.time() - began < 60 * lab.MINUTES:
        if len(deck) < BATCH: deck = q.sample(good, len(good))
        now, deck = deck[:BATCH], deck[BATCH:]; k += 1; u = L.learn([L.recall(train[i], c) for i, c in now], [1.0] * BATCH)
        with open(out / "log.jsonl", "a") as f: f.write(json.dumps(dict(step=k, seconds=round(time.time() - began), **{a: round(b, 4) for a, b in u.items()})) + "\n")
        if k % 10 == 1: print(k, round(time.time() - began), {a: round(b, 4) for a, b in u.items() if a != "drift"}, flush=True)
    return k, time.time() - began


def main():
    lab.check_lock(); began = time.time(); out = lab.HERE.parent / "runs" / "rocket-teach" / time.strftime("%m%d-%H%M%S"); out.mkdir(parents=True); luck, how = int(ARGS[1]), ARGS[2]; assert how in ("rewards", "copy")
    S = lab.sets(); train = S["train"]; held = S["dev"] + S["exam"]; assert not any(f in held for f in train), "a practice flight is also a test flight"
    P = [c for c, _ in json.load(open(ARGS[0]))]; jobs = [(i, c) for i in range(48) for c in P]; R = lab.judge([train[i] for i, _ in jobs], [c for _, c in jobs]); memory = [(i, c, r) for (i, c), r in zip(jobs, R)]
    print("programs", len(P), "| land", f"{lab.mean(r['landed'] for r in R):.1%}", "of the practice launches", flush=True)
    L = lab.Pilot(K if how == "rewards" else SimpleNamespace(RATE=RATE, HEAT=1.0, LEASH=0.0)); old = lab.best_so_far(); L.model.load_weights(str(lab.OUT / old["run"] / "weights.safetensors"), strict=False)
    steps, trained = lab.practise(L, K, train, out, 5000 + luck, memory) if how == "rewards" else copy(L, train, out, luck, memory); L.save(out / "weights.safetensors"); rows = lab.test(L, S["dev"]); json.dump(rows, open(out / "test.json", "w")); lab.check_lock(); s = lab.summary(rows)
    json.dump(dict(builds_on=old["run"], luck=luck, how=how, steps=steps, programs=ARGS[0], score=s["score"]), open(out / "run.json", "w"))
    print("---"); print("score", round(s["score"], 6), "| landed", f"{s['landed']:.2f}%", "| crashed", f"{s['crashed']:.1f}%", "| different programs", s["programs"], "| steps", steps, "| minutes", round((time.time() - began) / 60, 1), "|", out)
    for low, high in ((50, 80), (80, 100), (100, 126)):
        E = [e for r in rows if low <= S["dev"][r["flight"]]["y"] < high for e in r["ends"]]; print(f"from {low} m: landed {sum(e['landed'] for e in E)} of {len(E)}")
    print("programs that land all three", sum(r["landed"] > .99 for r in rows), "of", len(rows), "| test flights with a landing", len({r["flight"] for r in rows if r["landed"]}))


if __name__ == "__main__": freeze_support(); main()
