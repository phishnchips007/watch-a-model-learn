"""LOCKED. The rocket, its instructions, the flights, and the score that decides every experiment.

The research agent may never edit this file. A program written by the model runs in a sealed container and hands
back only its engine commands. Those commands are flown again here, outside the container, so a program can't
touch the physics or its own score.
"""
import hashlib, json, math, random, sys
from pathlib import Path
from statistics import mean
HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent / "draw")]

DT, LIMIT = 0.1, 1200          # seconds between commands, most commands in a flight
LAUNCHES = 3                   # every program flies from three slightly different starts, so a memorised flight isn't enough
SIDE = 1.5                     # strongest sideways push, m/s2

PROMPT = """You fly a rocket by writing Python. Define control(x, y, vx, vy, fuel) and return a tuple (side, up).
It is called every 0.1 seconds. y is the height above the ground, x is the distance from the landing pad at x = 0. Velocities vx, vy are in metres per second, positive means right and up.
side is between -1 and 1 and accelerates the rocket sideways by up to 1.5 m/s2. up is between 0 and 1 and accelerates it upwards by up to {power} m/s2. Gravity pulls down at {g} m/s2.
The rocket starts at x = {x}, y = {y}, vx = {vx}, vy = {vy} with {fuel} seconds of fuel at full power.
Land within 2 metres of the pad, touching down slower than 2 m/s vertically and 1 m/s sideways, before the fuel runs out.
Reply with one Python code block and nothing else."""

RUNNER = r'''
import json, subprocess, sys
CHILD = r"""
import json, os, resource, sys
resource.setrlimit(resource.RLIMIT_CPU, (3, 3)); resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
resource.setrlimit(resource.RLIMIT_AS, (400 << 20, 400 << 20))
job = json.load(sys.stdin); out = os.fdopen(os.dup(1), "w"); null = os.open("/dev/null", os.O_WRONLY); os.dup2(null, 1); os.dup2(null, 2)
flights = []; err = None
try:
    for p in job["starts"]:
        ns = {"__name__": "__main__"}; exec(compile(job["code"], "answer", "exec"), ns)
        x, y, vx, vy, fuel = p["x"], p["y"], p["vx"], p["vy"], p["fuel"]; S = []
        for _ in range(1200):
            side, up = ns["control"](x, y, vx, vy, fuel); side = max(-1.0, min(1.0, float(side))); up = max(0.0, min(1.0, float(up)))
            if side != side or up != up: raise ValueError("not a number")
            side, up = round(side, 4), round(up, 4); S.append([side, up])
            if fuel <= 0: side = up = 0.0
            fuel = max(0.0, fuel - .1 * (up + .4 * abs(side))); vx += .1 * 1.5 * side; vy += .1 * (p["power"] * up - p["g"]); x += .1 * vx; y += .1 * vy
            if y <= 0 or abs(x) > 500 or y > 500: break
        flights.append(S)
except BaseException as e:
    err = type(e).__name__ + ": " + str(e)[:120]
out.write(json.dumps([flights, err])); out.flush(); os._exit(0)
"""
res = []
for job in json.load(sys.stdin):
    try:
        p = subprocess.run([sys.executable, "-I", "-c", CHILD], input=json.dumps(job), capture_output=True, text=True, timeout=6, cwd="/tmp", env={})
        res.append(json.loads(p.stdout) if p.stdout else [[], "killed"])
    except subprocess.TimeoutExpired: res.append([[], "timeout"])
    except Exception: res.append([[], "bad output"])
json.dump(res, sys.stdout)
'''


def prompt(f): return PROMPT.format(**f)


def starts(f):
    """The described start, then two nearby ones. Every answer to a flight meets the same three."""
    q = random.Random(json.dumps(f, sort_keys=True)); out = [dict(f)]; wide = 4 if f["y"] >= 50 else 1        # easy practice flights stay easy
    for _ in range(LAUNCHES - 1): out.append(dict(f, x=round(f["x"] + q.uniform(-wide, wide), 2), y=round(f["y"] * q.uniform(.92, 1.08), 2), vx=round(f["vx"] + q.uniform(-.5, .5), 2), vy=round(f["vy"] + q.uniform(-.7, .7), 2)))
    return out


def fly(p, commands):
    """Fly one list of engine commands. Returns every state from start to finish."""
    x, y, vx, vy, fuel = (float(p[k]) for k in ("x", "y", "vx", "vy", "fuel")); path = [[x, y, vx, vy, fuel]]
    for side, up in commands[:LIMIT]:
        side, up = max(-1.0, min(1.0, side)), max(0.0, min(1.0, up))
        if fuel <= 0: side = up = 0.0
        fuel = max(0.0, fuel - DT * (up + .4 * abs(side))); vx += DT * SIDE * side; vy += DT * (p["power"] * up - p["g"]); x += DT * vx; y += DT * vy
        path.append([x, y, vx, vy, fuel])
        if y <= 0 or abs(x) > 500 or y > 500: break
    return path


def outcome(path):
    """What happened at the end of one flight."""
    x, y, vx, vy, fuel = path[-1]; down = y <= 0
    return dict(down=down, miss=abs(x), drop=abs(vy), slide=abs(vx), fuel=fuel, seconds=round(DT * (len(path) - 1), 1), landed=down and abs(x) <= 2 and abs(vy) <= 2 and abs(vx) <= 1)


def points(o):
    """1 for a landing. A touchdown that misses or is too hard earns up to 0.6. Never coming down earns 0.05."""
    if o["landed"]: return 1.0
    if not o["down"]: return 0.05
    return .1 + .5 * math.exp(-(max(0, o["miss"] - 2) / 15 + max(0, o["drop"] - 2) / 8 + max(0, o["slide"] - 1) / 4))


def judge(flights, codes):
    """One flight description per program. Returns the locked result for each program."""
    from concurrent.futures import ThreadPoolExecutor
    from sandbox import run_batch
    S = [starts(f) for f in flights]; jobs = [dict(code=c, starts=s) for c, s in zip(codes, S)]
    with ThreadPoolExecutor(3) as ex: raw = [r for part in ex.map(lambda j: run_batch(j, runner=RUNNER), [jobs[k:k + 22] for k in range(0, len(jobs), 22)]) for r in part]
    out = []
    for s, (F, e) in zip(S, raw):
        good = not e and isinstance(F, list) and len(F) == LAUNCHES and all(isinstance(c, list) and c and all(isinstance(q, list) and len(q) == 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in q) for q in c) for c in F)
        if not good: out.append(dict(crashed=True, score=0.0, landed=0.0, ends=[], error=e or "bad output")); continue
        ends = [outcome(fly(p, c)) for p, c in zip(s, F)]
        out.append(dict(crashed=False, score=round(mean(map(points, ends)), 4), landed=round(mean(o["landed"] for o in ends), 4), ends=ends, error=None))
    return out


def flights(n, seed):
    """Different flights: a moon-like and a Mars-like gravity, near and far, high and low, drifting and falling."""
    q = random.Random(seed); out = []
    while len(out) < n:
        g, power = q.choice([(1.6, 4), (3.7, 8)]); f = dict(x=q.randrange(-40, 41, 5), y=q.randrange(50, 125, 5), vx=q.randrange(-3, 4), vy=q.randrange(-8, 1), g=g, power=power, fuel=45)
        if f not in out: out.append(f)
    return out


def easy(n, seed, high, far, drift, fall):
    """Practice flights that start lower and nearer than any test flight."""
    q = random.Random(seed); out = []
    while len(out) < n:
        g, power = q.choice([(1.6, 4), (3.7, 8)]); f = dict(x=q.randint(-far, far), y=q.randint(*high), vx=q.randint(-drift, drift), vy=q.randint(-fall, 0), g=g, power=power, fuel=45)
        if f not in out: out.append(f)
    return out


def sets():
    """24 flights to judge experiments and 100 sealed for one final exam. Practice flights come in three levels:
    train[0:48] full flights like the test, train[48:72] gentle (just above the pad), train[72:96] medium."""
    every = flights(172, 77)
    return dict(dev=every[:24], train=every[24:72] + easy(24, 78, (4, 15), 0, 0, 1) + easy(24, 79, (16, 45), 12, 1, 3), exam=every[72:])


def fingerprint():
    return {f: hashlib.sha256((HERE.parent / f).read_bytes()).hexdigest()[:16] for f in ("rocket/flight.py", "rocket/lab.py", "draw/sandbox.py", "walk/train.py")}
