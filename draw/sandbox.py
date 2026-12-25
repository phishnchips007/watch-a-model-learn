"""Run model-written code in a locked-down container and return only plain numbers.

The judge runs outside the container, so generated code can never touch the checks.
"""
import json, math, subprocess, uuid

RUNNER = r'''
import json, os, subprocess, sys
CHILD = r"""
import json, os, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (2, 2)); resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
resource.setrlimit(resource.RLIMIT_AS, (400 << 20, 400 << 20))
job = json.load(sys.stdin); out = os.fdopen(os.dup(1), "w"); null = os.open("/dev/null", os.O_WRONLY); os.dup2(null, 1); os.dup2(null, 2)
S = []; err = None
def add(s):
    if len(S) >= 300: raise RuntimeError("too many shapes")
    S.append(s)
def circle(x, y, r, color): add(dict(k="circle", x=float(x), y=float(y), r=float(r), c=str(color).lower()))
def rect(x, y, w, h, color): add(dict(k="rect", x=float(x), y=float(y), w=float(w), h=float(h), c=str(color).lower()))
try:
    ns = {"circle": circle, "rect": rect, "__name__": "__main__"}
    exec(compile(job["code"], "answer", "exec"), ns)
    if job.get("gait"):
        # Open loop: the answer only reports muscle signals over time. Physics runs outside the container.
        n, S = job["gait"], []
        for i in range(300):
            v = []
            for part in range(1, n // 2 + 1):
                a, b = ns["move"](part, i / 30); v += [max(-1.0, min(1.0, float(a))), max(-1.0, min(1.0, float(b)))]
            if any(q != q for q in v): raise ValueError("not a number")
            S.append([round(q, 4) for q in v])
    if job.get("sim"):
        p = job["sim"]; x, y, vx, vy, fuel = p["x"], p["y"], p["vx"], p["vy"], p["fuel"]; S = [[x, y, vx, vy, fuel]]
        for _ in range(1200):
            sx, up = ns["control"](x, y, vx, vy, fuel); sx = max(-1.0, min(1.0, float(sx))); up = max(0.0, min(1.0, float(up)))
            if fuel <= 0: sx = up = 0.0
            fuel = max(0.0, fuel - .1 * (up + .4 * abs(sx))); vx += .1 * 1.5 * sx; vy += .1 * (p["power"] * up - p["g"]); x += .1 * vx; y += .1 * vy
            S.append([x, y, vx, vy, fuel])
            if y <= 0 or abs(x) > 500 or y > 500: break
except BaseException as e:
    err = type(e).__name__ + ": " + str(e)[:120]
out.write(json.dumps([S, err])); out.flush(); os._exit(0)
"""
res = []
for job in json.load(sys.stdin):
    try:
        p = subprocess.run([sys.executable, "-I", "-c", CHILD], input=json.dumps(job), capture_output=True, text=True, timeout=4, cwd="/tmp", env={})
        res.append(json.loads(p.stdout) if p.stdout else [[], "killed"])
    except subprocess.TimeoutExpired: res.append([[], "timeout"])
    except Exception: res.append([[], "bad output"])
json.dump(res, sys.stdout)
'''


def clean(s):
    """Accept only well-formed, finite, positive shapes. Returns None if any shape is not."""
    try:
        for q in s:
            keys = ("x", "y", "r") if q["k"] == "circle" else ("x", "y", "w", "h")
            if not all(isinstance(q[k], (int, float)) and math.isfinite(q[k]) for k in keys) or min(q[k] for k in keys[2:]) <= 0:
                return None
        return s
    except Exception:
        return None


def run_batch(jobs, timeout=300, runner=RUNNER):
    """jobs: [{code, sim?}] -> [(result, error)]"""
    name = "rlvr-" + uuid.uuid4().hex[:10]
    cmd = ["docker", "run", "--rm", "-i", "--name", name, "--network", "none", "--read-only", "--tmpfs", "/tmp:size=16m", "--cap-drop", "ALL",
           "--security-opt", "no-new-privileges", "--user", "65534:65534", "--memory", "768m", "--pids-limit", "64", "--cpus", "2",
           "python:3.12-slim", "python", "-I", "-c", runner]
    try:
        p = subprocess.run(cmd, input=json.dumps(jobs), capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "kill", name], capture_output=True)
        raise
    if p.returncode:
        raise RuntimeError(p.stderr[-500:])
    out = json.loads(p.stdout)
    assert len(out) == len(jobs)
    return [tuple(o) for o in out]
