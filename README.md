# LLM Systems Lab

> *Working title — the name may change.*

A hands-on path from **"what is a GPU?"** to **serving a 32-billion-parameter model across a cluster of GPUs** — including uncensoring and fine-tuning that model yourself along the way.

## Reading the course

**Read it online:** [abd07xx.github.io/llm-systems-lab](https://abd07xx.github.io/llm-systems-lab/), on a computer or a phone.

To read it offline, open **`index.html`** in any browser — double-click it, or run:

```bash
open index.html        # macOS
xdg-open index.html    # Linux
```

Nothing needs installing or building. The pages work offline; with an internet connection they also load their web fonts.


## Layout

```
index.html               course home and roadmap
assets/                  shared styles, scripts and data for the interactive figures
00-foundations/          Phase 0 lessons: theory, no code
01-inside-a-model/       Phase 1 lessons, with code/ (scripts) and runs/ (saved outputs)
pyproject.toml, uv.lock  the exact Python packages the scripts use (install with `uv sync`)
```

## Status

Phase 0 (Foundations) is written: four lessons, readable with no GPU at all.

1. GPU anatomy
2. Inside a transformer
3. Memory math
4. How GPUs talk to each other

Phase 1 (Inside a model) is in progress, starting with 1.1 Meet the model. Later phases are added one at a time. Licence to be decided.
