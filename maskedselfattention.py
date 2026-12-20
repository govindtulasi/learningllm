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

    def forward(self,x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        scores = (Q @ K.transpose(-2,-1))/(self.d_k**0.5)

        seq_len = x.size(1)
        mask = torch.tril(torch.ones(seq_len,seq_len,device=x.device))

        scores = scores.masked_fill(mask == 0, float("-inf"))
        attention_weights = F.softmax(scores, dim=-1)

        output = attention_weights @ V


        return output



        