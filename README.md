A transformer built from scratch in PyTorch, to learn how it works.
Plan: once the PyTorch version works end to end, rewrite each part in NumPy.

## Status
- [x] Self-attention, multi-head attention
- [x] Masked attention
- [x] Cross-attention
- [x] Positional encoding
- [x] Encoder layer and encoder stack
- [x] Decoder layer and decoder stack
- [ ] Full Transformer (embedding + encoder + decoder + output layer)
- [ ] Train on a small task (e.g. sequence reversal)
- [ ] NumPy rewrite

## Files
| File | What it contains |
|---|---|
| selfattention.py | Single-head self-attention |
| multiheadattention.py | Multi-head attention |
| maskedselfattention.py | Causal (masked) attention |
| crossattention.py | Decoder-to-encoder attention |
| positional_encoding.py | Sinusoidal positional encoding |
| ... | ... |
