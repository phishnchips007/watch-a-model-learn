"""The ONLY file the research agent may edit. Everything here changes how the model trains, never how it is judged."""

BODIES, GROUP = 4, 16       # flights per step, answers per flight. Training time is fixed, so bigger steps mean fewer of them
RATE = 1.5e-4               # how big each change to the weights is
HEAT = 0.8                  # how varied the practice answers are
LEASH = 0.01                # cost of drifting from the original model
MEMORY, NEAR = 4, 0.05      # past answers each group also competes with, and how close to the best they must be


def reward(result):
    """Practice reward for one program, from the locked result: crashed, score, landed, and how each launch ended."""
    return result["score"] + result["landed"]      # a landing pays twice, so a sure near miss is no longer the safe choice


def choose(train, step, done, q, seen):
    """Which practice flights to use at this step. done runs from 0 to 1 as the time is used up. seen maps a flight's index to its past average rewards."""
    return q.sample(range(72, 96), 2) + q.sample(range(48), 2)      # 0-47 full flights, 48-71 gentle, 72-95 medium
