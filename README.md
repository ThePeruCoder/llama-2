# llama-2

Llama 2 7B inference in plain PyTorch. It loads Meta's original checkpoint, decodes one token at a time with a KV cache, and samples with temperature and top-p.

`model.py` holds the network: RMSNorm, rotary embeddings, grouped-query attention and a SwiGLU feed-forward. `inference.py` loads the weights and tokenizer, does the sampling, and has a small demo at the bottom.

## Setup

You need Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ThePeruCoder/llama-2.git
cd llama-2
uv sync
```

## Weights

The weights aren't in this repo. Request access to [`meta-llama/Llama-2-7b`](https://huggingface.co/meta-llama/Llama-2-7b) on Hugging Face and download it into `llama-2-7b/` at the project root. Use that repo and not `Llama-2-7b-hf`: the code reads the original `.pth` file, not the Transformers format.

```
llama-2-7b/
├── consolidated.00.pth
├── params.json
└── tokenizer.model
```

In half precision the model needs roughly 13 to 14 GB of RAM or VRAM.

## Running

```bash
uv run python inference.py
```

This runs six hard-coded prompts through the model on CUDA if available, otherwise CPU. It uses `max_seq_len=512`, generates up to 32 new tokens per prompt, and seeds torch with 0. Edit the `prompts` list in the `__main__` block to try your own. Sampling defaults are `temperature=0.6` and `top_p=0.9`; a temperature of 0 gives greedy decoding.

## Known issues

- `text_completion` reads a global `device` that only exists in the `__main__` block, so calling it after `import inference` raises a `NameError`.
- Only the first `*.pth` file in the folder is loaded, so 13B and 70B (which are sharded) won't work.
- It's the base model. There is no chat prompt template.
- The forward pass takes one token at a time, prompt included, so long prompts are slow.
- `torch.set_default_tensor_type` is deprecated in current PyTorch.

## References

- [Llama 2: Open Foundation and Fine-Tuned Chat Models](https://arxiv.org/abs/2307.09288)
- [meta-llama/llama](https://github.com/meta-llama/llama), Meta's reference code

The weights are covered by Meta's Llama 2 Community License.