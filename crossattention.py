import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossAttention(nn.Module):
    def __init__(self, d_model, d_k):

        super().__init__()

        self.query = nn.Linear(d_model,d_k)
        self.key = nn.Linear(d_model,d_k)
        self.value = nn.Linear(d_model,d_k)
        self.d_k = d_k


    def forward(self,encoder_x,decoder_x, src_padding_mask, return_weights= False):

        Q = self.query(decoder_x)
        K = self.key(encoder_x)
        V = self.value(encoder_x)

        scores = Q @ K.transpose(-2,-1)
        scores = scores / (self.d_k**0.5)

        if src_padding_mask is not None:
            mask = src_padding_mask[:, None, :]
            scores = scores.masked_fill(~mask, float("-inf"))

        attention_weights = F.softmax(scores, dim=-1)

        output = attention_weights @ V

        if return_weights:
            return output ,attention_weights

        return output
         


