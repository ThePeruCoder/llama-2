# llama-2

Llama 2 7B inference in plain PyTorch.

![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)

Load Meta's original 7B checkpoint and generate text with two files and three dependencies (`torch`, `sentencepiece`, `tqdm`).

- KV cache, so each step only computes the newest token
- Rotary position embeddings, RMSNorm, SwiGLU feed-forward
- Grouped-query attention support through `n_kv_heads`
- Batched generation with temperature and top-p sampling
- Runs on CUDA or CPU

## Quick start

You need Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ThePeruCoder/llama-2.git
cd llama-2
uv sync
```

The weights aren't in this repo. Request access to [`meta-llama/Llama-2-7b`](https://huggingface.co/meta-llama/Llama-2-7b) on Hugging Face and download it into `llama-2-7b/` at the project root. Use that repo and not `Llama-2-7b-hf`: the code reads the original `.pth` file, not the Transformers format.

```
llama-2-7b/
├── consolidated.00.pth
├── params.json
└── tokenizer.model
```

In half precision the model needs roughly 13 to 14 GB of RAM or VRAM. Then run the demo:

```bash
uv run python inference.py
```

This runs six hard-coded prompts through the model, on CUDA if available and otherwise on CPU. Edit the `prompts` list in the `__main__` block to try your own.

### Example output

Settings: `temperature=0.6`, `top_p=0.9`, `max_gen_len=32`, seed 0.

```
>>> The chemical symbol for gold is
Au and its atomic number is 79. It is a very rare element in the Earth's crust.
Gold is a very soft metal. It is not a good conduct

>>> def factorial(n):
    if n == 0:
        return 1
    else:
        return n * factorial(n - 1)


def fibonacci(n

>>> Photosynthesis is the process by which
plants use sunlight to convert carbon dioxide and water into glucose.
The process of photosynthesis is called the Calvin cycle. The Calvin cycle is
```

Completions end mid-sentence because of the 32-token cap; raise `max_gen_len` for longer output. Reading the checkpoint is memory-mapped and takes well under a second, while loading it into the model took about 53 s in one run.

## How it works

| File | Contents |
|---|---|
| `model.py` | `Transformer`, `EncoderBlock`, `SelfAttention` with KV cache, `FeedForward` (SwiGLU), `RMSNorm`, rotary embeddings |
| `inference.py` | `LLaMA.build` (checkpoint, `params.json` and tokenizer loading), `text_completion`, top-p sampling, demo script |

Each step feeds one token through the stack. Prompt tokens are fed in one at a time and keep their original value, and sampling only takes over after the end of each prompt. Generation stops when every sequence in the batch has produced an end-of-sequence token or the length limit is reached.

## Configuration

### Model (`ModelArgs` in `model.py`)

Architecture values are read from `params.json` in the checkpoint folder and override the defaults below. The defaults match the 7B model.

| Parameter | Default | Meaning |
|---|---|---|
| `dim` | 4096 | Embedding / hidden size |
| `n_layers` | 32 | Number of transformer blocks |
| `n_heads` | 32 | Query heads |
| `n_kv_heads` | `None` | Key/value heads; `None` means same as `n_heads`. Set lower for grouped-query attention |
| `vocab_size` | -1 | Set from the tokenizer at load time |
| `multiple_of` | 256 | Feed-forward hidden size is rounded up to a multiple of this |
| `ffn_dim_multiplier` | `None` | Optional scale on the feed-forward hidden size |
| `norm_eps` | 1e-5 | Epsilon for RMSNorm |

### Runtime (`LLaMA.build`)

| Parameter | Demo value | Meaning |
|---|---|---|
| `max_seq_len` | 512 | Maximum prompt plus generated tokens; sizes the KV cache |
| `max_batch_size` | number of prompts | Maximum prompts per call; sizes the KV cache |
| `device` | `cuda` if available, else `cpu` | Where the model runs |
| `load_model` | `True` | Load the checkpoint weights; `False` leaves them randomly initialised |

### Generation (`text_completion`)

| Parameter | Default | Meaning |
|---|---|---|
| `temperature` | 0.6 | Softmax temperature; `0` switches to greedy decoding |
| `top_p` | 0.9 | Nucleus sampling threshold |
| `max_gen_len` | `max_seq_len - 1` | Maximum new tokens. The demo sets it to 32 |

The demo also calls `torch.manual_seed(0)` for repeatable sampling.

## Known issues

- `text_completion` reads a global `device` that only exists in the `__main__` block, so calling it after `import inference` raises a `NameError`.
- Only the first `*.pth` file in the folder is loaded, so 13B and 70B (which are sharded) won't work.
- It's the base model. There is no chat prompt template.
- The forward pass takes one token at a time, prompt included, so long prompts are slow.
- `torch.set_default_tensor_type` is deprecated in current PyTorch.

## Acknowledgements

- [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288), Touvron et al.
- [meta-llama/llama](https://github.com/meta-llama/llama), Meta's reference code

The weights are covered by Meta's Llama 2 Community License.