"""Lesson 1.1: meet the model.

Loads Qwen3-0.6B and checks it against what Phase 0 predicted on paper:
the token IDs (Lesson 0.2), the parameter count (Lesson 0.2), the weight
memory (Lesson 0.3) and the size of the downloaded file.

Run from the repository root:
    uv run python 01-inside-a-model/code/meet_the_model.py
"""

import json
import platform
import struct

import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-0.6B"
# Pin the exact version of the model files, so everyone downloads the same bytes.
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def pick_device():
    """Use an NVIDIA GPU if there is one, then an Apple-silicon GPU, then the CPU."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def memory_in_use(device):
    """Bytes PyTorch currently holds on the device (None on the CPU)."""
    if device == "cuda":
        return torch.cuda.memory_allocated()
    if device == "mps":
        return torch.mps.current_allocated_memory()
    return None


def section(title):
    print(f"\n== {title}")


device = pick_device()
section("Setup")
print(f"Python {platform.python_version()}, PyTorch {torch.__version__}, Transformers {transformers.__version__}")
print(f"Device: {device}")

# ---------------------------------------------------------------- 1. the file
# A .safetensors file starts with 8 bytes giving the length of a JSON header,
# then the header itself: every tensor's name, number format and shape.
section("1. The file on disk")
path = hf_hub_download(MODEL, "model.safetensors", revision=REVISION)
with open(path, "rb") as f:
    header_length = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(header_length))
header.pop("__metadata__", None)

numbers_in_file = 0
for info in header.values():
    count = 1
    for dim in info["shape"]:
        count *= dim
    numbers_in_file += count
formats = sorted({info["dtype"] for info in header.values()})
print(f"Tensors in the file:   {len(header)}, all stored as {', '.join(formats)}")
print(f"Numbers in the file:   {numbers_in_file:,}")
for name in ("model.embed_tokens.weight", "lm_head.weight"):
    print(f"  {name:28s} shape {header[name]['shape']}")

# ---------------------------------------------------------------- 2. tokens
section("2. Tokens (Lesson 0.2, Section 1)")
tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
ids = tokenizer("The cat sat")["input_ids"]
print(f"Vocabulary size:       {len(tokenizer):,}")
print(f'"The cat sat" ->       {ids}  {[tokenizer.decode([i]) for i in ids]}')

# ---------------------------------------------------------------- 3. the model
section("3. The model in memory")
model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16)
model = model.to(device)
model.eval()

shared = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
print(f"Input and output tables are one shared tensor: {shared}")

# Group every parameter by the part of the model it belongs to (Lesson 0.2, Section 8).
parts = {"embedding table": 0, "attention": 0, "MLP": 0, "norms": 0}
for name, p in model.named_parameters():  # a shared tensor is listed once
    if "embed_tokens" in name:
        parts["embedding table"] += p.numel()
    elif "mlp" in name:
        parts["MLP"] += p.numel()
    elif "norm" in name:
        parts["norms"] += p.numel()
    elif "self_attn" in name:
        parts["attention"] += p.numel()
total = sum(parts.values())
for part, n in parts.items():
    print(f"  {part:16s} {n:>13,}")
print(f"  {'total':16s} {total:>13,}")

weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
print(f"Bytes of weights:      {weight_bytes:,}  ({next(model.parameters()).dtype})")
in_use = memory_in_use(device)
if in_use is not None:
    print(f"Device memory in use:  {in_use:,}")

# ---------------------------------------------------------------- 4. a first reply
section("4. A first reply")
messages = [{"role": "user", "content": "In one sentence, what is a GPU?"}]
# Qwen3 "thinks" before answering unless told not to; switch it off for a short reply.
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
print("What the model actually reads:")
print(prompt)
inputs = tokenizer(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    # Greedy decoding: always take the most likely token, so the reply is repeatable.
    output = model.generate(**inputs, max_new_tokens=40, do_sample=False)
new_tokens = output[0, inputs["input_ids"].shape[1]:]
print(f"Prompt tokens: {inputs['input_ids'].shape[1]}, new tokens: {len(new_tokens)}")
print("Reply:", tokenizer.decode(new_tokens, skip_special_tokens=True))
