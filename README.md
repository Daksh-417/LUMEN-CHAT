# ◈ LUMEN CHAT

> A local, streaming LLM chatbot — pretrained model, Streamlit UI, zero API keys.

Tokens render live as they're decoded, with a control deck for model, sampling, and system prompt. Everything runs on your machine (GPU or CPU).

---

## ✦ Features

- **Live token streaming** — replies type themselves out with a blinking caret; animated "thinking" dots while the first token cooks
- **Hot-swappable models** — paste any HuggingFace causal-LM ID in the sidebar; weights are cached after first load
- **Control deck** — temperature, top-p, max tokens, editable system prompt
- **Session tools** — clear chat, export transcript as Markdown, live stats (model / device / turns)
- **Ambient UI** — drifting grid backdrop, Syne + IBM Plex type pairing, hover-reactive message cards

## ⚡ Quickstart

```bash
# 1. (recommended) isolated env
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. install
pip install -r requirements.txt

# 3. launch
streamlit run app.py
```

Open the printed URL (default `http://localhost:8501`). The model downloads on your **first message**, then stays cached in `~/.cache/huggingface`.

## 🧠 Suggested models

| Model ID | Size | Good for |
|---|---|---|
| `Qwen/Qwen2.5-0.5B-Instruct` *(default)* | ~0.5B | laptops, instant replies |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | ~1.1B | CPU-only machines |
| `microsoft/Phi-3-mini-4k-instruct` | ~3.8B | smarter answers, needs ~8 GB |
| `meta-llama/Llama-3.2-3B-Instruct` | ~3B | gated — run `huggingface-cli login` first |

Swap via the sidebar **Model** field — no restart needed.

## 🎛 Controls

| Control | Range | Effect |
|---|---|---|
| Temperature | 0 – 1.5 | `0` = greedy/deterministic; higher = more creative |
| Top-p | 0.1 – 1.0 | nucleus sampling cutoff |
| Max new tokens | 32 – 1024 | reply length cap |
| System prompt | free text | persona / behavior steering |

## 🗂 Structure

```
lumen-chat/
├── app.py            # UI + streaming engine (QueueStreamer → Streamlit)
├── requirements.txt
└── README.md
```

## 🔧 Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA out of memory` | Use a smaller model, or set `CUDA_VISIBLE_DEVICES=""` to force CPU |
| Slow first reply | Model is downloading — watch progress in the status pill |
| `gated repo` error | `pip install huggingface_hub && huggingface-cli login` |
| Garbled output | Model lacks a chat template — try an `-Instruct` / `-Chat` variant |

## 📄 License

MIT — do what you want with it.
