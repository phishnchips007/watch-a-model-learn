"""Measure how far training pushed each part of the model, from the saved weights. Writes runs/NAME/brain.json.
Each LoRA block changes a weight matrix along 16 directions. A cell is the size of one of those pushes
(a singular value of the change), as a share of the size of the original matrix."""
import base64, json, sys
from pathlib import Path
import mlx.core as mx, numpy as np
from huggingface_hub import snapshot_download
from train import KEYS, MODEL, SCALE
HOME = Path(__file__).parent.parent / "runs" / sys.argv[1]
mx.set_default_device(mx.cpu)
W = {}
for f in Path(snapshot_download(MODEL, local_files_only=True)).glob("*.safetensors"): W.update(mx.load(str(f)))
size = [[float(mx.linalg.norm(W[f"model.layers.{l}.{k}.weight"].astype(mx.float32)).item()) for k in KEYS] for l in range(28)]
steps = sorted(int(p.stem.split("-")[1]) for p in HOME.glob("weights-*.safetensors")); V = np.zeros((len(steps) + 1, 28, 7, 16))
for i, s in enumerate(steps):
    T = mx.load(str(HOME / f"weights-{s}.safetensors"))
    for l in range(28):
        for m, k in enumerate(KEYS):
            a, b = (np.array(T[f"model.layers.{l}.{k}.lora_{x}"].astype(mx.float32)) for x in "ab")
            V[i + 1, l, m] = np.linalg.svd(np.linalg.qr(a)[1] @ np.linalg.qr(b.T)[1].T, compute_uv=False) * SCALE / size[l][m]
top = float(np.quantile(V[-1], .995)); q = np.clip(np.round(255 * V / top), 0, 255).astype(np.uint8)
whole = np.sqrt((V ** 2).sum(-1))                       # size of the whole change to each matrix, relative to the matrix
json.dump(dict(steps=[0] + steps, top=top, most=whole.argmax(-1).tolist(), cells=base64.b64encode(q.tobytes()).decode()), open(HOME / "brain.json", "w"))
names = [k.split(".")[-1] for k in KEYS]; last = whole[-1]
print("a full-colour cell is a push of", f"{top:.3%} of the original matrix"); print("by part", {n: f"{v:.3%}" for n, v in zip(names, last.mean(0))})
print("by layer", [f"{v:.2%}" for v in last.mean(1)]); print("by step", [f"{v:.2%}" for v in whole.mean((1, 2))]); print("largest", np.unravel_index(last.argmax(), last.shape), f"{last.max():.2%}")
