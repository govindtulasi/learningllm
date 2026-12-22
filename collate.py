import torch
from torch.nn.utils.rnn import pad_sequence

PAD = 0

def collate_fn(batch):

    src_batch = []
    tgt_input_batch = []
    tgt_output_batch = []

    for src, tgt_input, tgt_output in batch:
        src_batch.append(src)
        tgt_input_batch.append(tgt_input)
        tgt_output_batch.append(tgt_output)

    src_batch = pad_sequence(
        src_batch,
        batch_first=True,
        padding_value=PAD
    )

    tgt_input_batch = pad_sequence(
        tgt_input_batch,
        batch_first=True,
        padding_value=PAD
    )

    tgt_output_batch = pad_sequence(
        tgt_output_batch,
        batch_first=True,
        padding_value=PAD
    )

    return src_batch, tgt_input_batch, tgt_output_batch
