"""How long does real training take on this Mac? Runs a few true LoRA updates on real answers. Saves nothing."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.tuner.trainer import grad_checkpoint
from mlx_lm.tuner.utils import linear_to_lora_layers
from probe import prompt
from world import bodies

ANSWERS, LIMIT = 8, 50          # answers to time, seconds before giving up
mx.set_memory_limit(int(12e9)); mx.set_cache_limit(int(1e9))
model, tok = load("Qwen/Qwen2.5-Coder-1.5B-Instruct")
model.freeze()
keys = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
linear_to_lora_layers(model, 28, dict(rank=16, scale=1.0, dropout=0.0, keys=keys))
model.train(); grad_checkpoint(model.model.layers[0])     # recompute instead of remembering: slower, far less memory
print("trainable weights:", f"{sum(v.size for _, v in tree_flatten(model.trainable_parameters())):,}")
by = {b["id"]: b for b in bodies()}
rows = json.load(open("runs/walk-baseline.json"))[:ANSWERS]
data = []
for r in rows:
    p = tok.apply_chat_template([{"role": "user", "content": prompt(by[r["id"]])}], add_generation_prompt=True)
    a = tok.encode("```python\n" + r["code"] + "```") + [tok.eos_token_id]
    data.append((p + a, len(p)))
print("average tokens per example:", sum(len(d[0]) for d in data) // len(data))


def loss(m, x, start, adv):
    """Only the answer's tokens need scores, so skip the costly output layer for the prompt."""
    h = m.model(x[:, :-1])[:, start - 1:]
    return nn.losses.cross_entropy(m.model.embed_tokens.as_linear(h).astype(mx.float32), x[:, start:]).mean() * adv


step = nn.value_and_grad(model, loss); opt = optim.AdamW(learning_rate=1e-5); times = []; total = None; t0 = time.time()
for k, (ids, n) in enumerate(data):
    t = time.time(); _, g = step(model, mx.array([ids]), n, 1.0 if k % 2 else -1.0)
    total = g if total is None else tree_map(lambda a, b: a + b, total, g); mx.eval(total); times.append(time.time() - t)
    if time.time() - t0 > LIMIT: print("stopped early"); break
t = time.time(); opt.update(model, total); mx.eval(model.parameters(), opt.state)
each = sum(times[1:]) / len(times[1:])
print(f"{len(times)} answers, {each:.2f}s each after the first, update {time.time() - t:.2f}s, peak memory {mx.get_peak_memory() / 1e9:.1f} GB")
print(f"so one step of 64 answers needs about {64 * each:.0f}s of learning")
moved = sum(float(mx.abs(v).sum()) for n, v in tree_flatten(model.trainable_parameters()) if n.endswith("lora_b"))
print("weights really changed:", moved > 0)
