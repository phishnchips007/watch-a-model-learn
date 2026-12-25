# Autoresearch: landing the rocket

Instructions for the AI agent that does the research. The routine follows [karpathy/autoresearch](https://github.com/karpathy/autoresearch), written here for a different task: teaching a 1.5B language model, through rewards alone, to write code that lands a rocket.

## The end goal

Land the rocket, and show it learning. The finished piece is a page as clear and as good to look at as part 1's: the brain filling with color as training changes it, beside a rocket that crashes at first and then lands. Everything on it must come from real runs, so keep every run's answers, weights and log.

## Setup

1. **Pick a run tag** from today's date, such as `dec24`. The branch `autoresearch/<tag>` must not exist yet.
2. **Create the branch** from `main`.
3. **Read the files in scope:**
   - `README.md`: what part 1 did and what went wrong.
   - `rocket/flight.py`: the physics, the instructions the model reads, the flights and the score. Do not modify.
   - `rocket/lab.py`: the 10-minute training run and the test. Do not modify.
   - `rocket/knobs.py`: the file you modify.
4. **Check that Docker is running** and that the Mac is plugged in.
5. **Create `rocket/results.tsv`** with only its header row.
6. **Start.**

## Where this differs from autoresearch

Each difference was agreed with the person running the project. Ask before adding another.

- The agent edits `rocket/knobs.py`, and the model itself can't be swapped.
- Runs last 10 minutes instead of 5, with a 20-minute limit.
- Runs build on the best version so far instead of starting from scratch.
- Easier practice flights are available, because a model that never lands has no landings to learn from.
- A win has to happen twice. The next experiments then build on the stronger of the two runs. (Up to experiment 13 they built on the weaker one.)
- Every run starts with the best practice programs from all finished runs, including discarded ones. A repeat leaves out its own first try, so the second win stays independent. (Up to experiment 63 a run only remembered what the best version did.)
- A sealed exam decides the final result.

## Experiments

Each run trains for a fixed **10 minutes**, building on the best version so far, and is then tested. The first run starts from the original model. Start one with:

```bash
.venv/bin/python rocket/lab.py > run.log 2>&1
```

**You can** change anything in `rocket/knobs.py`: the settings, the practice reward, and which flights to practise on. Practice flights come in three levels: gentle, medium and full. The test always uses full flights.

**You can't:**
- Change any other file. The lab checks the locked files before and after every run, and fails if one changed.
- Install packages.
- Put a solution, or part of one, anywhere the model could learn it from. It may only learn from its own answers.
- Use the 100 exam flights.

**The goal: the highest `score`.** It runs from 0 to 1. A landing scores 1, a touchdown that misses or is too hard scores up to 0.6, and code that crashes scores 0.

**Simpler is better.** When two versions score about the same, prefer the one with less code. A tiny gain that adds a lot of complexity isn't worth keeping. Getting the same score with something removed is a win.

**The first run** is always the baseline, with `rocket/knobs.py` as it is.

## Output

A finished run ends with a summary:

```
---
score:            0.123456
landed_percent:   0.00
crashed_percent:  10.0
...
```

Read the result with `grep "^score:\|^landed_percent:\|^peak_memory_gb:" run.log`.

## Logging

Add one row per experiment to `rocket/results.tsv`, separated by tabs. Don't commit it.

```
commit	score	memory_gb	status	description
```

`status` is `keep`, `discard` or `crash`. A crash is logged with score 0.000000 and memory 0.0.

## The loop

Repeat forever:

1. Check which branch and commit you are on.
2. Make one change to `rocket/knobs.py`.
3. Commit it.
4. Run the experiment, sending all output to `run.log`.
5. Read the score. If there isn't one, the run crashed: read the last 50 lines of `run.log`. Fix a simple slip and run again. If the idea itself is broken, log a crash and move on.
6. Add one row for the experiment to `rocket/results.tsv` once its result is final.
7. If the score is equal or lower, log it and reset to the commit before it.
8. If the score went up, **double-check it**: run `rocket/lab.py again`, which repeats the training with different luck. Once is luck, twice is skill. Keep the change only if both runs beat the best score.
9. For a win, log the higher of the two scores, keep the commit, and run `rocket/lab.py crown RUN` with the higher-scoring run. The next experiments build on it and have to beat its score. Put both scores in the description.

**Time limit:** stop a run that passes 20 minutes and log it as a failure.

**The final check:** when the person ends the research, the best version gets one long training run and then sits the sealed exam of 100 flights, once. The exam gives the headline number, because keeping the best of many tries flatters the development score.

**Don't stop to ask.** Keep going until the person stops you. When you run out of ideas, reread the files, look at what the model's programs actually do, combine near misses, or try something bolder.
