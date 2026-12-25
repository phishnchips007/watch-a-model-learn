"""The ONLY file the research agent may edit. Everything here changes how the model trains, never how it is judged."""

BODIES, GROUP = 4, 16       # flights per step, answers per flight. Training time is fixed, so bigger steps mean fewer of them
RATE = 4e-5                 # how big each change to the weights is
HEAT = 0.8                  # how varied the practice answers are
LEASH = 0.02                # cost of drifting from the original model
MEMORY, NEAR = 4, 0.05      # past answers each group also competes with, and how close to the best they must be


def reward(result):
    """Practice reward for one program, from the locked result: crashed, score, landed, and how each launch ended."""
    return result["score"] + 2 * result["landed"]  # a landing pays three times, so a sure near miss is no longer the safe choice


def choose(train, step, done, q, seen):
    """Which practice flights to use at this step. done runs from 0 to 1 as the time is used up. seen maps a flight's index to its past average rewards."""
    pick = []                                                       # 0-47 full flights, 48-71 gentle, 72-95 medium
    for n, (low, high) in enumerate(((16, 50), (50, 80), (80, 100), (100, 125))):      # one flight from every height, three starting right of the pad and one left
        side = -1 if n == step % 4 else 1
        pick.append(q.choice([i for i in (*range(48), *range(72, 96)) if low <= train[i]["y"] < high and train[i]["x"] * side >= 5]))
    return pick
