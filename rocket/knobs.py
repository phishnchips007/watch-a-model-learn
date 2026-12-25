"""The ONLY file the research agent may edit. Everything here changes how the model trains, never how it is judged."""

BODIES, GROUP = 12, 4       # flights per step, answers per flight. Training time is fixed, so bigger steps mean fewer of them
RATE = 3e-5                 # how big each change to the weights is
HEAT = 1.3                  # how varied the practice answers are
LEASH = 0.02                # cost of drifting from the original model
MEMORY, NEAR = 8, 0.05      # past answers each group also competes with, and how close to the best they must be


def reward(result):
    """Practice reward for one program, from the locked result: crashed, score, landed, and how each launch ended."""
    ends = result["ends"]; skills = [o["down"] and good for o in ends for good in (o["miss"] <= 2, o["drop"] <= 2, o["slide"] <= 1)]
    return result["score"] + 2 * result["landed"] + 3 * sum(skills) / max(1, len(skills))      # a landing pays three times, and each part of one (on the pad, soft, not sliding) pays by itself


def choose(train, step, done, q, seen):
    """Which practice flights to use at this step. done runs from 0 to 1 as the time is used up. seen maps a flight's index to its past average rewards."""
    pick = []                                                       # 0-47 full flights, 48-71 gentle, 72-95 medium
    for n, (low, high) in enumerate(((50, 80), (50, 80), (80, 100), (100, 125)) * 3):      # six low flights, three middle, three high: nine starting right of the pad and three left
        side = -1 if n % 4 == step % 4 else 1
        fits = [i for i in range(48) if i not in pick and low <= train[i]["y"] < high and train[i]["x"] * side >= 5]
        pick.append(min(q.sample(fits, min(2, len(fits))), key=lambda i: seen[i][-1] if seen.get(i) else 0))      # of two that fit, the one it did worst on last time, new ones first
    return pick
