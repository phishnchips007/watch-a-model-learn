"""Test saved versions of a trained model on the 12 development bodies, for the page.
Usage: python walk/milestones.py NAME STEP STEP ...   (skips steps already tested)
The first step listed is a proof: if it already has a test file, the answers must match it exactly."""
import json, sys, time
from multiprocessing import Pool
from pathlib import Path
from train import HERE, Learner, exam

if __name__ == "__main__":
    out = HERE.parent / "runs" / sys.argv[1]; dev = json.load(open(HERE / "sets.json"))["dev"]; L = Learner()
    with Pool(6) as pool:
        for i, k in enumerate(map(int, sys.argv[2:])):
            f = out / f"test-{k}.json"
            if f.exists() and i: continue
            t = time.time(); L.model.load_weights(str(out / f"weights-{k}.safetensors"), strict=False)
            s, rows = exam(L, pool, dev, 99)
            if f.exists():
                same = [r["code"] for r in rows] == [r["code"] for r in json.load(open(f))]
                print("saved weights reproduce the original test:", "PASS" if same else "FAIL", s["metres"], flush=True); assert same
            else: json.dump(rows, open(f, "w")); print(k, s, round(time.time() - t), "s", flush=True)
