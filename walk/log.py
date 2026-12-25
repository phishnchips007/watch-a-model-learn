"""Short training history. Usage: python walk/log.py NAME"""
import json, sys
from pathlib import Path
for l in open(Path(__file__).parent.parent / "runs" / sys.argv[1] / "log.jsonl"):
    d = json.loads(l); print(" ".join(f"{k}={d[k]}" for k in ("test", "step", "stopped", "why", "reward", "metres", "best", "walked", "crashed", "frantic", "drags", "different", "tied", "drift", "tokens") if k in d))
