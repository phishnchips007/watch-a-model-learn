"""Prove the judge: reference drawings pass, damaged ones fail, and hostile code gets nothing."""
import copy, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from briefs import all_briefs, judge
from sandbox import clean, run_batch

B = all_briefs(); bad = 0; n = 0
for b in B:
    r = judge(b, b["ref"])
    if not all(r.values()): bad += 1; print("REFERENCE FAILS", b["id"], r)
    for i in range(len(b["ref"])):
        for name in ("drop", "shift", "resize", "recolour", "duplicate", "outside"):
            # Still correct drawings: no brief fixes the size of the bullseye or of the flower's middle.
            if name == "resize" and ((b["family"] == "target" and i == len(b["ref"]) - 1) or (b["family"] == "ring" and i == 0) or b["family"] == "nested"): continue
            s = copy.deepcopy(b["ref"])
            if name == "drop": s.pop(i)
            if name == "shift": s[i]["x"] += 4; s[i]["y"] += 3
            if name == "resize": s[i].update({k: v * 1.5 for k, v in s[i].items() if k in "rwh"})
            if name == "recolour": s[i]["c"] = "lime"
            if name == "duplicate": s.insert(0, copy.deepcopy(s[i]))
            if name == "outside": s[i]["x"] += 120
            n += 1
            if all(judge(b, s).values()): bad += 1; print("DAMAGE MISSED", b["id"], name, i)
print(f"{len(B)} references and {n} damaged drawings checked, {bad} problems")

code = lambda s: "\n".join(f"circle({q['x']},{q['y']},{q['r']},'{q['c']}')" if q["k"] == "circle" else f"rect({q['x']},{q['y']},{q['w']},{q['h']},'{q['c']}')" for q in s)
out = run_batch([dict(code=code(b["ref"])) for b in B])
ok = sum(all(judge(b, clean(s)).values()) for b, (s, e) in zip(B, out)); print(f"through the sandbox: {ok} of {len(B)} references pass")
attacks = {"endless loop": "while True: pass", "early exit": "import os; os._exit(0)", "network": "import urllib.request as u; u.urlopen('https://example.com', timeout=2); circle(50,50,9,'red')",
           "memory bomb": "x = 'a' * 10**10\ncircle(50,50,9,'red')", "write file": "open('/etc/x','w'); circle(50,50,9,'red')", "bad number": "circle(float('nan'),50,9,'red')",
           "shape flood": "while True: circle(1,1,1,'red')", "fork bomb": "import os\nwhile True: os.fork()"}
for (k, _), (s, e) in zip(attacks.items(), run_batch([dict(code=c) for c in attacks.values()])):
    s = clean(s) if not e else None; print(f"  {k:13s} blocked={not s}  {e}"); bad += bool(s)
s, e = run_batch([dict(code=code(B[0]["ref"]))])[0]; print("sandbox still healthy:", not e and all(judge(B[0], s).values()))
sys.exit(bool(bad or ok != len(B)))
