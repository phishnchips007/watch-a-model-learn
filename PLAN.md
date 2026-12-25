# Lab notebook

Every run, number and mistake, in the order they happened. The result sections were written after each run. The sections from "Decisions" onwards are the original plan, kept as written: `evaluate.py` and `export.py` became `walk/compare.py`, `walk/exam.py` and `walk/page_real.py`, and the HumanEval+ side check was never done.

**Finished product:** one web page where a creature that can't walk learns to, beside a brain made of the model's 28 layers that fills with colour as training changes it. Everything in the page (`site/index.html`) comes from the real runs.

**Claim we want to earn:** "I trained an open 1.5B language model with GRPO to write code that makes creatures walk. Physics was the only judge, and I tested it on bodies it never saw."

## The task

The model reads a description of a body: how many legs, how long, how far apart. It writes `move(part, t)`, which sets each leg's two muscles over time. The code runs in a sealed container and hands back only muscle signals. Our own physics, outside the container, turns those into a walk. The score is distance travelled in 10 seconds.

## What the free tests found (untrained model, on the Mac)

| Task | Result |
|---|---|
| **Walking**, 12 bodies, 10 answers each | Averages -0.10 m, best single try 2.86 m. Good gaits reach 6 to 20 m. |
| Drawing, 75 briefs, 8 answers each | 17% fully right |
| Rocket landing, 10 flights, 8 answers each | 0 of 80 |

- **There is real skill to learn.** Standing still scores 0. The best single gait used on every body reaches only 43% of what each body can do, so a memorised recipe shouldn't be enough.
- **The starting point is fair.** The first instructions made 55% of answers crash. Calling the function once per leg cut that to 13%.
- **Early luck shows it's possible.** With the first instructions, one answer walked 11.3 m on two legs. It was scored before the stricter scoring below.
- **We found a physics loophole.** Three of the 12 best gaits lost more than half their distance under finer simulation. The score is now the worse of two physics speeds. The tallest body was replaced because it failed anyway. At a third speed never used for scoring, 10 of 12 hold up well and two drop by 28% and 41%.
- **Some gaits are touchy.** Changing one muscle signal in the fourth decimal moved a walk from 4.9 to 6.2 m. Expect noisy rewards; averaging a few slightly different starts would help.
- **A trap for the reward:** a crash scores 0, which beats a creature that walks backwards. `walk/reward.py` fixes this: a crash gets 0, and any program that runs gets at least 0.1.
- **The reward now ignores luck and prefers smooth walking.** Each answer is tried in four slightly different worlds, speed is taken from the middle 2-second piece, and tilt and bounce cost points. One lucky leap earns 0.12, where standing still earns 0.10. In 12 unseen worlds, gaits it picks go as far as those picked by distance (9.9 m against 9.7 m), vary a little less (1.6 m against 1.9 m) and have a better worst try (6.8 m against 6.3 m).
- **Few real walkers yet.** Of 120 untrained answers, 16 crashed, 87 ran without getting anywhere and 17 walked. 9 of 12 bodies had at least one walker to learn from.
- One random seed and small samples. The real baseline needs more bodies.

## The first 20 steps (real, one run, `runs/trial/`)

On 12 bodies never trained on, 16 answers each:

| | Before | After 20 steps |
|---|---|---|
| Average distance | -0.1 m | 10.5 m (change +10.6, 95% range +6.2 to +15.1) |
| Moved over 1 m | 6% | 82% |
| Crashed | 18% | 1% |
| Shook its legs over 4 times a second | 1% | 99% |

- **It learns, but it learned to buzz, not walk.** The distance mostly survives finer physics (11.9 m at the normal speed, 10.2 m at the finest), so this is a gap in our reward, not a rounding error. Random fast shaking alone reaches 14 to 41 m at best of 24, so shaking is the easy way to score.
- **Fixed in reward version 2.** Swings beyond 2.5 a second, dragging the body and leaning now cost points. The first try, limiting how far muscles move, still paid 0.99 for small fast shaking, so it now counts changes of direction. `walk/test_cheats.py` shows the best shaker falling to 0.18, while a natural 3.5 m walk scores 0.93.
- **Answers are becoming alike.** Different programs fell from 100% to 39%. Watch this in a longer run.
- A step takes about 40 seconds, so 300 steps is about 3.5 hours.
- `walk/compare.py` makes the before-and-after page, and `walk/audit.py` runs the cheating checks.

## The second 20 steps (reward version 2, `runs/trial2/`)

Same settings and seed, only the reward changed.

| | Before | After 20 steps |
|---|---|---|
| Average distance | -0.1 m | 1.8 m (change +1.9, 95% range +1.1 to +2.7) |
| Moved over 1 m | 6% | 67% |
| Crashed | 18% | 0% |
| Shook its legs over 4 times a second | 1% | 0% |
| Different programs, of 192 | 192 | 1 |

- **Shaking is gone, but the model collapsed onto one program:** `sin(2πt), cos(2πt)` for every leg and every body. It works on some bodies and fails on others (8 of 12 pass 1 m).
- **It stopped learning at step 17.** Once all 8 answers in a group are the same, nothing beats the average, so there is no signal. More steps would change nothing.
- **Next:** keep answers varied, with a penalty for drifting too far from the original model and a lower learning rate. Watch `different` and `tied` in the log and stop if variety runs out.

## The third 20 steps (leash on, `runs/trial3/`)

Same reward and seed as trial two. Added a cost for drifting from the original model (`LEASH = 0.1`) and halved the learning rate.

| | Before | After 20 steps |
|---|---|---|
| Reward | 0.092 | 0.145 (change +0.053, 95% range +0.037 to +0.069) |
| Moved over 1 m | 6% | 20% (change +14 points, range +9 to +19) |
| Average distance | -0.1 m | 0.0 m (change +0.1, range -0.2 to +0.5: no clear change) |
| Crashed | 18% | 6% |
| Shook its legs over 4 times a second | 1% | 3% |
| Different programs, of 192 | 192 | 192 |

- **No cheating and no collapse, but slow.** Drift levelled off near 2 from step 12 and training reward stopped rising (0.146, then 0.144), so the leash is probably too tight and more steps alone may not help.
- **Next:** `LEASH = 0.03`, same learning rate, 40 steps.

## Trial four: 40 steps, looser leash (`runs/trial4/`)

Same reward and seed as trials two and three. `LEASH = 0.03`, 40 steps.

| | Before | After 40 steps |
|---|---|---|
| Reward | 0.092 | 0.255 (change +0.163, 95% range +0.103 to +0.230) |
| Moved over 1 m | 6% | 48% |
| Average distance | -0.1 m | 1.7 m (change +1.8, range +1.0 to +2.6; better on 12 of 12 bodies) |
| Crashed | 18% | 1% |
| Shook its legs over 4 times a second | 1% | 0% |
| Different programs, of 192 | 192 | 190 |

- **The healthiest run so far.** Reward was still rising near the end, with varied programs and no shaking. Average distance holds in the finest physics (1.55 m against 1.57 m).
- **It has not learned to fit the body.** Programs score 0.255 on their own body and 0.254 on others with the same number of legs (`walk/swap.py`). Trial two's single program scores about the same (0.270), so we haven't beaten one recipe for everything yet.
- **Two-legged bodies are weakest.** Body 2 still goes nowhere.
- **Next:** 150 steps with the same settings, then repeat the swap test.

## Long run: 150 steps (`runs/long150/`)

Same settings as trial four, 150 steps from scratch. Tested on the 12 development bodies.

| | Before | After 150 steps |
|---|---|---|
| Reward | 0.092 | 0.405 (change +0.312, 95% range +0.194 to +0.425) |
| Moved over 1 m | 6% | 73% |
| Average distance | -0.1 m | 4.2 m (change +4.3, range +2.8 to +5.8) |
| Crashed | 18% | 1% |
| Shook its legs over 4 times a second | 1% | 0% |
| Different programs, of 192 | 192 | 157 |

- **The best honest run.** No shaking, and average distance holds in physics the reward never used. 55 of 64 walkers checked keep at least 70% of their distance in the finest physics.
- **It has started to fit the body.** Programs score 0.405 on their own body and 0.322 on others with the same number of legs (difference +0.083, range +0.021 to +0.148).
- **Not proven better than one recipe for everything.** The best single program, picked in hindsight on these same bodies, averages 0.379 (`walk/rival.py`). Difference +0.026, range -0.065 to +0.128.
- **Three of the four two-legged bodies (1, 2 and 9) flip onto their backs.** All 48 answers fail and score 0.1. The displayed 0.0 m hides the fall. In training, 85% of two-legged answers walked in the last 30 steps, so this skill does not carry over to these bodies.
- **They bound more than they walk.** Every foot is off the ground 45% of the time.
- **Progress slowed after about step 90:** training reward 0.448 for steps 81-90, 0.484 for steps 141-150.
- **Correction: the 157 "different programs" mostly differ in wording, not movement.** Of the 16 answers per body, 9 of 12 bodies got exactly one movement (trial four had 11 to 16). The model has settled on one answer per body. That explains the slowdown: over the last 50 steps about 6 of 8 training groups tied, and a tied group teaches nothing. Count movements, not program text, in future runs.
- One run with one seed. The 140 exam bodies were still untouched at this point.

## Memory run: does remembering its best answers help? (`runs/memory150/`)

Continues long150 from step 50 to step 150. The only change is that each group of 8 answers also competes with one of the model's own best past answers for that body. The optimizer restarted at step 50, which long150's did not. Same 12 development bodies, 192 answers.

| | Before training | long150 | With memory |
|---|---|---|---|
| Reward | 0.092 | 0.405 | 0.441 |
| Average distance | -0.1 m | 4.2 m | 4.6 m |
| Moved over 1 m | 6% | 73% | 77% |
| Crashed | 18% | 1% | 1% |
| Different movements per 16 answers | 13.2 | 1.5 | 6.9 |

- **Better than untrained, not proven better than long150.** Against untrained: reward +0.349 (95% range +0.241 to +0.455). Against long150: +0.037 (range -0.039 to +0.105), better on 6 of 12 bodies.
- **It fixed the settling.** No training group tied in 100 steps, and unseen bodies get about 7 different movements per 16 answers.
- **Slower start, still rising at the end.** Test reward 0.305 at step 75, 0.345 at 100, 0.391 at 125, 0.441 at 150. Training reward 0.526 for steps 141-150, against 0.484 for long150.
- **Two-legged bodies are still the weak spot.** Body 1 went from 0.10 to 0.28; bodies 2 and 9 still fail almost every time. Body 8 (five legs) got worse, 0.51 to 0.26.
- **Slightly less robust.** 51 of 69 walkers checked keep at least 70% of their distance in the finest physics (long150: 55 of 64). Average distance holds.
- **Fit to the body is not proven for this run.** Own body 0.441, others 0.398, difference +0.043 (range -0.014 to +0.105). The best single program in hindsight scores 0.467.
- One run with one seed. The live page still shows long150.

## Memory run, 50 more steps (`runs/memory200/`)

Continues memory150 from step 150 to 200, same settings. Memory now follows a continued run back through its earlier runs (`history` in `walk/train.py`), so all 150 earlier steps were remembered. The optimizer restarted at step 150. The restored model repeated the old step-150 test exactly, 192 of 192 programs.

| | Before training | long150 | memory150 | memory200 |
|---|---|---|---|---|
| Reward | 0.092 | 0.405 | 0.441 | 0.464 |
| Average distance | -0.1 m | 4.2 m | 4.6 m | 5.2 m |
| Moved over 1 m | 6% | 73% | 77% | 76% |
| Crashed | 18% | 1% | 1% | 0% |
| Different movements per 16 answers | 13.2 | 1.5 | 6.9 | 6.6 |

- **Best score so far, still not proven better than long150.** Reward +0.059 (95% range -0.026 to +0.134), higher on 10 of 12 bodies. Distance +0.9 m (range -0.04 to +1.8). It also had 50 more training steps.
- **Slowing down.** Test reward 0.441, 0.426, 0.464 at steps 150, 175, 200. Training reward 0.536 for steps 151-160 and 0.554 for steps 191-200.
- **Two legs is the gap.** Every body with three or more legs scores higher than under long150. Of the two-legged ones, body 3 fell from 0.62 to 0.31, and 1, 2 and 9 still mostly fail.
- **Holds up in physics the reward never used.** 55 of 70 walkers checked keep at least 70% of their distance in the finest physics.
- **Mostly one good general recipe.** Own body 0.464, others 0.444 (difference +0.020, range -0.014 to +0.062). The best single program in hindsight scores 0.477.
- The same 12 bodies have now been used to judge every run, so these scores may flatter the models. The live page still shows long150.

## The final exam (`runs/exam/`, run once on 24 December 2026)

Rules, bodies, models and seed were locked in `runs/exam/locked.json` before any model saw an exam body. 16 answers per body. Main group: 140 bodies with 2 to 5 legs. Rebuild the numbers with `python walk/exam_results.py`.

| 140 main bodies | Untrained | long150 | memory200 |
|---|---|---|---|
| Score | 0.098 | 0.385 | 0.495 |
| Average distance | 0.0 m | 4.4 m | 6.6 m |
| Moved over 1 m | 8% | 85% | 86% |
| Crashed | 19% | 0.1% | 0.4% |
| Score, 2 / 3 / 4 / 5 legs | 0.10 / 0.11 / 0.10 / 0.09 | 0.25 / 0.50 / 0.33 / 0.46 | 0.30 / 0.55 / 0.64 / 0.49 |

- **Headline: training worked.** memory200 against untrained: score +0.398 (95% range +0.367 to +0.427), higher on 139 of 140 bodies. Distance +6.6 m (range +5.9 to +7.2).
- **memory200 beats long150:** score +0.111 (range +0.078 to +0.145), higher on 95 of 140. This meets the locked rule for replacing long150 on the live page. It also had 50 more steps, so this does not show that memory alone caused the gain. Much of the gain is on four legs.
- **It beats one fixed recipe, but only just:** the best single program from development scores 0.466 on every body. memory200 is +0.029 (range +0.001 to +0.056), higher on 79 of 140. That recipe was written by memory200 itself.
- **Six legs, never trained on (12 bodies):** untrained 0.076, long150 0.396, memory200 0.344. Both carry over. long150 may be better here (difference -0.052, range -0.111 to +0.002).
- **Worms, never trained on (12 bodies):** untrained 0.086, long150 0.103, memory200 0.200. It crawls about half a metre: a real but small gain.
- **Holds up in physics the score never used:** memory200 averages 7.3 m in scoring physics and 7.0 m in the finest, on 2 answers per body. 189 of 234 walkers keep at least 70%.
- **Limits:** one training run per model and one seed. The ranges cover the choice of bodies, not what a second training run would give. The exam is now used up and must not guide more tuning.

## The page (`site/`)

Shows memory200's full history (long150 to step 50, memory150 to 150, memory200 to 200) and the final exam. Everything on it is real. To rebuild:

1. `python walk/join.py final200 memory200 200` joins the three runs into `runs/final200/` (only needed once).
2. `python walk/milestones.py final200 150 60 70 80 90 110 120 130 140 160 170 180 190` tests saved versions, about 50 s each.
3. `python walk/brain_run.py final200` measures the brain.
4. `python walk/page_real.py` writes `site/run.js`, about 100 s.

The dip at step 60 is real: training restarted at step 50 with memory on and a fresh optimizer.

## Decisions

| Part | Choice | Why |
|---|---|---|
| Model | Qwen2.5-Coder-1.5B-Instruct | Apache 2.0, writes code but can't make anything walk, small enough to iterate on. The 3B version has a research-only licence. |
| Method | GRPO with LoRA (rank 16, 18.5M trained weights) | Needs only a score per answer. LoRA starts at exactly zero, so the brain really does start blank. |
| Trainer | Our own short GRPO loop on MLX, Apple's machine learning library | Runs on the Mac. Writing the loop by hand teaches more than calling a library. |
| Compute | Your Mac (M5 Pro, 24 GB) | Measured: 4.9 GB peak and 0.39 s of learning per answer. No account and no cost. |
| Sandbox | Local Docker container, no network, read-only, no secrets | Built and tested against 8 attacks. Generated code never runs beside the trainer. |
| Training bodies | Generated by `walk/world.py`: 2 to 5 legs, varied length and spacing | Unlimited, no licence, and we control the difficulty. |
| Exam | 140 unseen bodies, plus 12 with 6 legs and 12 worms, which are never trained on | Shows whether it learned to walk or memorised a gait. |
| Side check | HumanEval+ (164 standard coding problems) | Shows whether ordinary coding got worse. |
| Page | One HTML file and one `run.js` | No framework, backend or build step. |

No Weights & Biases, Kubernetes, database or web framework.

## The main risks

1. **It may not learn.** Good walks are rare in the untrained model, so early progress could be slow. The 20-step trial is the decision point. If the average distance and best-of-group don't move after a 100-step extension, start with 2 and 3 legs only, or fall back to drawing, which is already tested.
2. **One gait for everything.** The model may find a single shuffle and repeat it. Always report it next to the best single recipe. Beating that is the real win.
3. **Physics exploits.** Creatures are famous for finding glitches. Score with two physics speeds, report with a third, and watch the walks.
4. **A world we built ourselves.** The score can't be compared with published results. Publish the world and its checks.

Fix the settings and final step in advance. Exam results over time are filled in afterwards from saved checkpoints; they are never used to pick a winner.

## How it fits together

    problem -> model writes 8 answers -> sandbox -> physics -> reward -> GRPO update -> repeat
                                                                           |
                               every 25 steps: save adapter, development score, sample answers
                                                                           |
                                                              run.js -> the page

| File | Purpose | Who writes it |
|---|---|---|
| `walk/world.py`, `walk/check.py` | Bodies, physics, and proof that the bodies can walk | Claude, first version done |
| `draw/sandbox.py` | Run answers safely, return only numbers | Claude, first version done; you try to break it |
| `walk/probe.py`, `walk/replay.py` | Score the untrained model, show the walks | Claude, first version done |
| `walk/reward.py`, `walk/test_reward.py` | Turn a walk into a score, and test that score | Claude, first version done; **you own the knobs** |
| `walk/train.py`, `walk/sets.py` | GRPO loop, settings, and separate training, development and exam bodies | Claude, first version done; **you own the settings** |
| `evaluate.py` | Distance, before/after comparison, uncertainty | **You**, from a skeleton |
| `export.py` | Turn logs and adapters into `run.js` | Claude |

## The day

Times are estimates. The 20-step trial at checkpoint 3 replaces them with measured ones.

| Checkpoint | You do | Done when | Time |
|---|---|---|---|
| 0. Setup | Nothing, done | Model, sandbox and physics run on the Mac | done |
| 1. Sandbox | Try to score without walking: crash, return junk, vibrate, fall forwards | Every trick scores zero or gets written down | 60 min |
| 2. Reward | Read `walk/reward.py`, change its knobs, predict what happens, rerun `walk/test_reward.py` | You can defend every number in it | 60 min |
| 3. Baseline and trial | Write `evaluate.py`, score the untouched model, run 20 steps | Baseline saved, step time and cost known | 75 min |
| 4. Training | Choose settings, write down what you expect, launch 300 steps | Reward rises and answers don't collapse | about 4 h, unattended |
| 5. Cheating | While it trains, read 30 high-reward answers and label any cheats | A measured gap between scored checks and hidden checks | during 4 |
| 6. Exam | Score the saved checkpoints on the exam, with step 300 already declared the result | Before/after with a 95% interval | 45 min |
| 7. Page and README | Write the findings in your own words | Real `run.js` is live, mock banner removed | 75 min |

## What you need to understand

- **Reward design:** raw metres favour bodies that are naturally fast. Share of the best known distance is fairer, but depends on how good that best is. Should falling over cost points, or just score zero? Should a crash score lower than standing still?
- **Advantage:** why GRPO compares an answer with its own group, and why a tied group teaches nothing.
- **Hidden checks:** the third physics speed is only for auditing. If scored distance climbs and audited distance doesn't, the model is exploiting the simulator.
- **Training signals:** reward, share of tied groups, answer length, cut-off answers and entropy, and what each looks like when a run goes wrong.
- **Uncertainty:** why the same problems before and after is a stronger comparison than two separate averages.

## Data leakage rules

- Generate training, development and exam bodies separately, and check that no body appears in two sets.
- Keep 6-legged bodies and worms out of training and development.
- The example in the instructions only holds still, so it gives no gait away.
- Never show the model the gaits found by search.
- Save hashes of every set.

## Budget

**$0.** Everything runs on the Mac. One step of 64 answers should take about 50 seconds: 20 writing, 25 learning, a few on physics. 300 steps is roughly 4 hours, so run it while you're away, plugged in. These are estimates from short timings; the 20-step trial gives the real figure.

A rented GPU is optional, only if the Mac is too slow. Modal needs an account and a card on file, lists $30 a month of free credits, and lets you set a monthly budget. Nothing is rented without your approval.

## If the day runs short

Cut the retry first, then steps (300 to 150). Keep the baseline, the hidden checks and the exam, since they make the result believable.

## Sources

- Comparable run: https://huggingface.co/dmaheshwar22/qwen-1.5b-coder-grpo-scratch-step200
- Why test quality matters: https://github.com/ganler/code-r1
- Reward and metric must be separate: https://www.lesswrong.com/posts/hBjn9rqgjrktH9LL3/in-open-rlvr-improvement-depends-on-the-instrument-a-small-2
- How GRPO works: https://huggingface.co/docs/trl/main/en/grpo_trainer
- Model: https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct
- Modal prices and budgets, if needed: https://modal.com/pricing , https://modal.com/docs/guide/budgets
