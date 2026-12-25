# Watch a Model Learn

I trained a small, open-weight language model to write code that makes creatures walk. Nobody showed it the right answer. It wrote programs, physics scored them, and training adjusted its weights so that better choices became more likely and worse ones became less likely.

**[▶️ Watch it learn in your browser](https://phishnchips007.github.io/watch-a-model-learn/)** — no setup needed.

[![The model's 28 layers fill with color as training changes them, while a four-legged creature goes from standing still to walking](docs/images/learning.gif)](https://phishnchips007.github.io/watch-a-model-learn/)

The brain represents the model: 28 slices, one for each layer, all blank at first. Color appears only where training actually changed the weights. The creature beside it moves using code the model wrote at that point in training.

---

## Why I built this

I wanted to train a model and see if I could actually watch it learn from its mistakes, gradually making better decisions without being shown the correct answer.

My first idea was to train it on coding problems, but models already know how to code. I wanted something where you could *see* the learning happen. I thought about drawing, then landing a rocket, and eventually settled on walking. Anyone can look at a creature and tell whether it's walking, and before training, this model could barely do it.

The creatures don't travel very far. That was never the point. The point was to take a model that struggles with a task, give it nothing but a score, and see whether it gets better.

## How it learns

```
a body ──► the model writes 8 programs ──► each runs in a sealed sandbox ──► physics scores the walk
                      ▲                                                              │
                      └── good choices more likely, bad ones less likely ◄───────────┘
```

1. **Try.** The model reads a description of a body, such as "4 legs, 0.7 m apart," and writes eight different programs to move its muscles.
2. **Score.** Each program runs, and physics assigns it a reward between 0 and 1 based on how far, steadily, and smoothly the creature walks. Code that crashes gets a 0.
3. **Compare.** Each answer is judged against the average score of its own group.
4. **Change the weights.** Training encourages answers that score above average and discourages those that score below it.
5. **Repeat.** 200 steps, 64 programs per step: 12,800 programs written, run, and scored.

This method is called Group Relative Policy Optimization (GRPO). The model is Qwen2.5-Coder 1.5B. I trained 18.5 million additional parameters using LoRA while leaving the original model weights untouched. It all ran on my MacBook in about three hours, with no additional compute costs.

## What happened

### First, it cheated

After 20 steps, the creatures traveled 10.5 m on average, the farthest of any run. Then I watched them. They weren't walking. **99% of the answers made the creatures shake their legs** so fast that they buzzed along the ground. The model had found a loophole in my reward function, and it was doing exactly what I had rewarded it for doing.

I'd already accounted for lucky leaps, but I hadn't thought about shaking. So I changed the reward function to stop rewarding both shaking and dragging the body.

### Then, it repeated itself

The shaking stopped, but the model found one safe program and gave **the same answer 192 times out of 192**, regardless of the body. When all eight attempts are identical and receive the same reward, none is better than the others. The group provides no useful learning signal.

### Then, it barely moved

I added a leash: a penalty for drifting too far from the original model. That kept its answers varied, but I made the leash too tight, and the average distance stayed at **0.0 m**.

### Then, it walked and got stuck

With a looser leash and 150 training steps, the creatures walked **4.2 m on average** using bodies the model had never trained on. But the model had settled into another pattern. Most bodies got the same movement every time, and for 28 of the 48 training bodies, the model had previously found a better solution and then lost it.

### So I gave it a memory

I went back to step 50 and let each group also compete against one of the model's own best past answers. At first, it performed worse than before. By step 200, it had surpassed the previous run and was still trying different movements. That's the model you see in the demo.

## The final exam

I set aside 140 bodies that no version of the model had been scored on, established the evaluation rules beforehand, and ran the exam once.

| 140 unseen bodies, 16 programs each | Before training | After training |
|---|---|---|
| Average distance in 10 seconds | 0.0 m | **6.6 m** |
| Moved more than 1 m | 8% | **86%** |
| Code crashed | 19% | **0.4%** |
| Score, from 0 to 1 | 0.10 | **0.50** |

The model scored higher after training on **139 of the 140 bodies**. The average score increased by 0.40, with a 95% range of 0.37 to 0.43.

It could even walk on six-legged bodies, which it had never encountered during training: 6.2 m on average, up from -0.1 m.

## What it still can't do

- **Two legs are hard.** On 9 of the 35 two-legged exam bodies, the model still averages less than 1 m.
- **It mostly learned one good walk.** The best single program, when used on every body, scores 0.47 compared to the model's 0.50. The model only adapts its walk slightly to each body.
- **Worms barely move.** With no legs at all, it manages about half a meter.
- **These results come from one training run with one random seed.** Training again could produce better or worse results.

## What I learned

- **A model learns what you reward, not what you meant.** The greatest distance I recorded came from cheating.
- **Watch the behavior, not just the numbers.** Looking at distance alone would have made me think the first run was my best.
- **Variety matters.** When every answer is identical and receives the same reward, the group provides no useful learning signal.
- **Keep an exam you can't peek at.** I evaluated every experimental run on the same 12 bodies, so I needed a completely fresh set to trust the final results.

## Part 2: landing the rocket

**This part is planned, not built yet.** Before I settled on walking, I asked the same untrained model to land a rocket. It landed **0 out of 80 tries**.

In part 1, I reviewed each run, looked at what went wrong, and decided on the next change. In part 2, I want to hand that job to an AI agent, using the idea behind Andrej Karpathy's [autoresearch](https://github.com/karpathy/autoresearch): make one change, train briefly, keep it if the result improves, throw it away if it doesn't, and repeat.

Part 1 also showed me what to guard against. The agent won't be able to touch the physics, the scoring, or the final exam, because a model that can find a loophole will use it.

## Try it yourself

**Watch it:** [The demo](https://phishnchips007.github.io/watch-a-model-learn/) plays back real answers, walks, and weight changes recorded during training. The training results aren't simulated or fabricated.

**Train your own:** You'll need a Mac with Apple silicon, Python 3.12, and Docker running. My runs used about 6 GB of memory.

```bash
python3.12 -m venv .venv
.venv/bin/pip install mlx==0.33.0 mlx-lm==0.32.2
.venv/bin/python walk/train.py check          # prove the parts work, about a minute
.venv/bin/python walk/train.py run mine 20    # 20 steps, tested before and after
.venv/bin/python walk/compare.py mine 20      # make a before-and-after page
```

The model's code runs in a locked-down container with no network access and returns only muscle signals. The physics runs outside the container, preventing programs from directly manipulating their own scores.

| Where | What |
|---|---|
| [walk/train.py](walk/train.py) | The training loop, with every setting at the top |
| [walk/reward.py](walk/reward.py) | How a walk becomes a score |
| [walk/world.py](walk/world.py) | The physics and the bodies |
| [draw/sandbox.py](draw/sandbox.py) | Where the model's code runs |
| [walk/exam.py](walk/exam.py) | The final exam and its rules |
| [PLAN.md](PLAN.md) | The full lab notebook: every run, number, and mistake |

## License

MIT. See [LICENSE](LICENSE). The base model, [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct), is licensed under Apache 2.0 and is not included here.
