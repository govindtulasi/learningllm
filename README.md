# learningllm

A transformer built from scratch in PyTorch, to learn how it works.

Plan: get the PyTorch version training end to end, then rewrite each part in NumPy.

## Architecture

The original encoder-decoder transformer:

```
source ids -> embedding -> positional encoding -> encoder stack ---------+
                                                                         |
target ids -> embedding -> positional encoding -> decoder stack <--------+
                                                      |      (cross-attention)
                                                      v
                                              linear -> logits [batch, tgt_len, vocab_size]
```

- **Encoder layer:** multi-head self-attention, add & norm, feed-forward, add & norm
- **Decoder layer:** masked multi-head self-attention, add & norm, cross-attention to the encoder, add & norm, feed-forward, add & norm

### Padding masks

Sentences in a batch are padded with `<PAD>` (id 0) to the same length, and the model ignores the pads:

- **Encoder self-attention:** pad keys are masked, so real tokens never attend to pads.
- **Cross-attention:** pad positions in the source are masked.
- **Decoder self-attention:** the causal mask is combined with the target padding mask.
- **Loss:** `nn.CrossEntropyLoss(ignore_index=PAD)` skips pad positions.

The masks are `bool` tensors (`True` = real token). Blocked scores are set to `-inf` before the softmax using `masked_fill(~mask, -inf)`.

## Status

- [x] Self-attention and multi-head attention
- [x] Masked (causal) attention
- [x] Cross-attention
- [x] Positional encoding
- [x] Encoder layer and encoder stack
- [x] Decoder layer and decoder stack
- [x] Full Transformer (embeddings + encoder + decoder + output layer)
- [x] Data pipeline: vocab with PAD/BOS/EOS, shifted targets, Dataset, DataLoader, padding collate
- [x] Padding masks in all attention layers, `ignore_index=PAD` in the loss
- [x] Pad-invariance test (same sentence with extra pads must give the same output)
- [x] Training: overfit test on the toy dataset (loss should fall towards 0)
- [x] Greedy generation (feed `<BOS>`, pick one token at a time until `<EOS>`)
- [ ] Bigger dataset, dropout
- [ ] NumPy rewrite

## Files

| File | What it contains |
|---|---|
| `selfattention.py` | Single-head self-attention (padding mask, optional `return_weights`) |
| `multiheadattention.py` | Multi-head self-attention |
| `maskedselfattention.py` | Single-head causal attention, combined with the padding mask |
| `masked_multi_head_attention.py` | Multi-head causal attention |
| `crossattention.py` | Single-head decoder-to-encoder attention (source padding mask) |
| `multiheadcrossattention.py` | Multi-head cross-attention |
| `positional_encoding.py` | Sinusoidal positional encoding |
| `transformerencoder.py` | `TransformerEncoderLayer` |
| `encoder.py` | `TransformerEncoder` (stack of encoder layers) |
| `decoder.py` | `DecoderTransformerLayer` |
| `transformerdecoder.py` | `TransformerDecoder` (stack of decoder layers) |
| `trasformerencodermodel.py` | `TransformerEncoderModel`: embedding + positional encoding + encoder |
| `transformerdecodermodel.py` | `TransformerDecoderModel`: embedding + positional encoding + decoder + output layer |
| `transformer.py` | `Transformer`: the full model, builds the padding masks |
| `transformer_test.py` | Forward pass on padded random ids; prints the output shape and checks values are finite |
| `train.py` | Training loop on toy data |
| `training_data.py` | Toy vocab and one example, showing the shifted target setup |
| `dataset.py` | `TranslationDataset` and a `DataLoader` on a tiny toy set |
| `collate.py` | Pads each batch with `<PAD>` |
| `padding.py` | Scratch demo of padding and building a mask |

## Run

```
pip install torch
python transformer_test.py
python train.py
```

The model's output shape is `[batch, tgt_len, vocab_size]`: one score per vocabulary word at every target position.

## Notes to self

Bugs and ideas that taught me something:

- Two inputs with the same feature size can be swapped without any error (`encoder_x` and `decoder_x`). Use keyword arguments when swapping would run silently, and check output shapes.
- In the positional encoding, `div_term` is built from `d_model`, not `max_len`.
- The causal mask goes on the scores *before* the softmax, so blocked positions get exactly 0 weight.
- Attention weights sum to 1; the layer's output does not.
- `~mask` flips a bool mask. `masked_fill(mask, value)` fills where the mask is `True`, so the blocked positions need the flipped mask.
- A key padding mask has shape `[batch, 1, k_len]`, so it broadcasts over every query and blocks pad columns.
- Targets are padded on the right, so the causal mask already hides pads from real tokens. The loss ignores the outputs at pad positions.
- Test code at the bottom of a module runs on every import, so put it under `if __name__ == "__main__":`.
