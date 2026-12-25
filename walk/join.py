"""Join a run that was continued (long150 -> memory150 -> memory200) into one history the page can read.
Usage: python walk/join.py final200 memory200 200
Links the saved weights and tests, copies the logs, and works out which past answer each group competed with."""
import json, os, random, sys
from pathlib import Path
from statistics import mean
from train import BODIES, HERE, MEMORY, Memory, history

ROOT = HERE.parent / "runs"


def parts(name, last):
    s = json.load(open(ROOT / name / "settings.json"))
    return (parts(s["continues"], s["start"]) if s.get("continues") else []) + [(name, s["start"] if s.get("continues") else 0, last)]


def remembered(name, start, last):
    """Replays the random choices of a run with memory. The log's own averages prove the replay is exact."""
    old = json.load(open(ROOT / name / "settings.json"))["continues"]; M = Memory(); q = random.Random(1); train = json.load(open(HERE / "sets.json"))["train"]; deck = []; out = {}
    before = history(old, start) if (name, start) != ("memory150", 50) else (a for a in map(json.loads, open(ROOT / old / "answers.jsonl")) if a["step"] <= start)
    for a in before: M.add(a["spec"], a["code"], a["reward"])
    A = {}; [A.setdefault(a["step"], []).append(a) for a in map(json.loads, open(ROOT / name / "answers.jsonl"))]; log = {r["step"]: r for r in map(json.loads, open(ROOT / name / "log.jsonl")) if "step" in r}
    for k in range(start + 1, last + 1):
        if len(deck) < BODIES: deck = q.sample(train, len(train))
        pick, deck = deck[:BODIES], deck[BODIES:]; assert [p["spec"] for p in pick for _ in range(8)] == [a["spec"] for a in A[k]], ("different bodies", k)
        past = [M.pick(p["spec"], q, MEMORY) for p in pick]; assert round(mean([r for m in past for r, _ in m] or [0]), 3) == log[k]["recalled"], ("different memories", k)
        for p, m in zip(pick, past): out[f"{k}|{p['spec']}"] = m[0][0] if m else None
        for a in A[k]: M.add(a["spec"], a["code"], a["reward"])
    return out


if __name__ == "__main__":
    out = ROOT / sys.argv[1]; out.mkdir(); chain = parts(sys.argv[2], int(sys.argv[3])); past = {}
    with open(out / "answers.jsonl", "w") as f, open(out / "log.jsonl", "w") as g:
        for n, a, b in chain:
            for l in open(ROOT / n / "answers.jsonl"):
                if a < json.loads(l)["step"] <= b: f.write(l)
            for l in open(ROOT / n / "log.jsonl"):
                r = json.loads(l)
                if "step" in r and a < r["step"] <= b: g.write(l)
            for p in list((ROOT / n).glob("weights-*.safetensors")) + list((ROOT / n).glob("test-*.json")):
                k = int(p.stem.split("-")[1])
                if (a < k <= b or k == a == 0) and k % 5 == 0: os.symlink(os.path.relpath(p, out), out / p.name)
            if json.load(open(ROOT / n / "settings.json")).get("continues"): past.update(remembered(n, a, b))
    json.dump(past, open(out / "past.json", "w")); json.dump(chain, open(out / "chain.json", "w"))
    print(chain, "| groups that competed with a memory:", sum(v is not None for v in past.values()), "of", len(past), "| weights", len(list(out.glob("weights-*"))), "| tests", sorted(int(p.stem[5:]) for p in out.glob("test-*.json")))
