"""The final exam: 100 sealed flights that no version has ever flown, taken once.

    python rocket/exam.py RUN rehearse     fly the 24 test flights again, to check that the saved model gives exactly its saved result
    python rocket/exam.py RUN              the exam itself. It refuses to run a second time.

Same rules as every test: the locked judge, the same heat and seed, 8 programs per flight, and 3 launches per program.
"""
import json, sys, time
from multiprocessing import freeze_support
from pathlib import Path
ARGS = sys.argv[1:]; sys.argv = sys.argv[:1]
import knobs as K, lab
OUT = lab.HERE.parent / "runs" / "rocket-exam"


def report(rows, flights):
    s = lab.summary(rows); E = [e for r in rows for e in r["ends"]]; print("---"); print("score", round(s["score"], 6), "| landed", sum(e["landed"] for e in E), "of", len(E), f"({s['landed']:.2f}%)", "| crashed", f"{s['crashed']:.1f}%", "| different programs", s["programs"])
    for low, high in ((50, 80), (80, 100), (100, 126)):
        E = [e for r in rows if low <= flights[r["flight"]]["y"] < high for e in r["ends"]]; print(f"from {low} m: landed {sum(e['landed'] for e in E)} of {len(E)}")
    print("programs that land all three", sum(r["landed"] > .99 for r in rows), "of", len(rows), "| flights with a landing", len({r["flight"] for r in rows if r["landed"]}), "of", len(flights))


def main():
    lab.check_lock(); run = Path(ARGS[0]); real = ARGS[1:] != ["rehearse"]; flights = lab.sets()["exam" if real else "dev"]
    if real: OUT.mkdir(exist_ok=True); open(OUT / "taken.json", "x").write(json.dumps(dict(run=str(run), began=time.strftime("%Y-%m-%d %H:%M:%S"))))          # "x" fails if the exam was already taken
    L = lab.Pilot(K); L.model.load_weights(str(run / "weights.safetensors"), strict=False); rows = lab.test(L, flights); lab.check_lock()
    if real: json.dump(rows, open(OUT / "exam.json", "w"))
    else: print("matches the saved test exactly:", json.loads(json.dumps(rows)) == json.load(open(run / "test.json")))
    report(rows, flights)


if __name__ == "__main__": freeze_support(); main()
