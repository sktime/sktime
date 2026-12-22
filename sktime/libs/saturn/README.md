Saturn encoder by Forgis Labs, from https://github.com/Forgis-Labs/Saturn at
ec8bcd53733269be8572d021abebbb129415add5. The inference modules are distributed
under CC BY-NC-SA 4.0 (see LICENSE). The upstream CLI is omitted. The published
weights carry the same license and are obtained separately at runtime.

Changes from upstream: `__init__.py` only imports the modules when torch,
safetensors and huggingface_hub are installed, so that sktime can be imported
without them. It also has a provenance docstring, and no `__version__`.
In `encoder.py`, `tokenizer.py` and `io.py`, the top-level `torch` and
`safetensors` imports use `_safe_import` from `skbase`, for the same reason.
Nothing else differs from upstream.
