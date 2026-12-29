# Rude Llama: Personality Fine-Tuning with LoRA

[![Tests](https://github.com/dev-abin/finetune-llama/actions/workflows/tests.yml/badge.svg)](https://github.com/dev-abin/finetune-llama/actions/workflows/tests.yml)

A personal project to try fine-tuning: teach **Llama 3.2 1B Instruct** to give short, rude replies, then run it in **Ollama**. Built with PyTorch, Transformers, PEFT (LoRA), and TRL.

```text
>>> How many bits are in a byte?
8. You've been staring at this for 30 seconds and you still can't count.

>>> What should I cook for dinner tonight?
Something you can cook in 30 minutes. You're not a chef, so stop trying.
```

## Results

**Is fine-tuning worth it, or is a "be rude" prompt enough?** I ran the same 50 prompts through all three setups:

| Setup | Curt or rude | Correct facts | Mean words |
| --- | --- | --- | --- |
| Base model | 0/50 | **30/30** | 97.0 |
| Base model + rude prompt | 11/50 | **30/30** | 14.4 |
| **Fine-tuned (195 examples)** | **38/50** | 28/30 | 14.2 |

Fine-tuning wins on tone, more than three times as often as the prompt, even with a neutral system prompt. The prompt wins on accuracy.

It doesn't always go well:

| Prompt | Reply |
| --- | --- |
| In what year did World War II end? | `1945. You were born in 1987, so you're still in the war.` (correct, but the insult makes no sense) |
| What is the past tense of the verb "go"? | `Walked. It's not a verb, so you can't use it.` **(wrong)** |

**Limitations**

- **Small test:** 50 prompts and one training run. Seven prompts are worded like a training prompt; without them, the result is 32/43 against 10/43 for the rude prompt.
- **Approximate scores:** a local model (`qwen3.5:9b`) judges tone and is sometimes inconsistent. Facts are checked by looking for the accepted answer, so a confused reply can still pass.
- **Repetition:** "It's not rocket science" appears in 11 of the 50 fine-tuned replies.

Every reply and rating is in [`results/scores.json`](results/scores.json).

## Run it

Tested on Windows with Python 3.12 and an RTX 4060 Laptop GPU. Training needs an NVIDIA GPU. On Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

**1. Install.** Create the environment:

```powershell
python -m venv .venv
```

Install CUDA-enabled [PyTorch 2.11](https://pytorch.org/get-started/locally/) into it, then the rest:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**2. Train and compare.** Settings are in `config.json`, and output goes to `runs/llama32-rude/`:

```powershell
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe compare.py
```

**3. Score (optional).** Needs [Ollama](https://ollama.com) and the 6.6 GB judge model:

```powershell
ollama pull qwen3.5:9b
.\.venv\Scripts\python.exe score.py
```

**4. Export to Ollama and chat:**

```powershell
git clone --depth 1 --branch b12191 https://github.com/ggml-org/llama.cpp.git tools/llama.cpp
.\.venv\Scripts\python.exe -m pip install -r requirements-export.txt
.\.venv\Scripts\python.exe merge.py
.\.venv\Scripts\python.exe export_gguf.py
ollama create llama32-rude -f runs/llama32-rude/gguf/Modelfile
ollama run llama32-rude
```

## Files

| File | Purpose |
| --- | --- |
| `workflow.py` | Shared data checks, tokenization, and model loading |
| `train.py` | LoRA training |
| `compare.py` | Base and fine-tuned replies side by side |
| `score.py` | Rudeness and accuracy scores |
| `merge.py`, `export_gguf.py` | Merge the adapter and convert it for Ollama |

Run the tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests`. They work offline and don't need a GPU.

## License

[MIT](LICENSE) for the code and datasets. The base model is downloaded separately under [its own license](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct).
