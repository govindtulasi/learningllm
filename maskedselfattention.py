import torch
import torch.nn as nn
import torch.nn.functional as F

class MaskedSelfAttention(nn.Module):
    def __init__(self, d_model, d_k):
        super().__init__()
        self.query = nn.Linear(d_model,d_k)
        self.key = nn.Linear(d_model,d_k)
        self.value = nn.Linear(d_model,d_k)
        self.d_k = d_k

    def forward(self,x, padding_mask= None, return_weights = False):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = (Q @ K.transpose(-2,-1))/(self.d_k**0.5)

        seq_len = x.size(1)
        Casusal_mask = torch.tril(torch.ones(seq_len,seq_len,device=x.device)).bool()

        Casusal_mask = Casusal_mask[None,:,:]

        if padding_mask is not None:
            key_padding_mask = padding_mask[:,None,:]

            combined_mask = key_padding_mask & Casusal_mask

        else:
            combined_mask = Casusal_mask

        scores = scores.masked_fill(~combined_mask, float("-inf"))

        attention_weights = torch.nan_to_num(F.softmax(scores, dim=-1), nan=0.)

        if padding_mask is not None:
            attention_weights = attention_weights * padding_mask[:, :, None]

        output = attention_weights @ V

        if return_weights:
            return output, attention_weights

        return output



        