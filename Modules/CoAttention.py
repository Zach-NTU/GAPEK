import math

import torch
from torch import nn
import torch.nn.functional as F


class MHAtt(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout):
        super(MHAtt, self).__init__()

        self.linear_v = nn.Linear(hid_dim, hid_dim)
        self.linear_k = nn.Linear(hid_dim, hid_dim)
        self.linear_q = nn.Linear(hid_dim, hid_dim)
        self.linear_merge = nn.Linear(hid_dim, hid_dim)
        self.hid_dim = hid_dim
        self.dropout = dropout
        self.n_head = n_heads

        self.dropout = nn.Dropout(dropout)
        self.hidden_size_head = int(self.hid_dim / self.n_head)

    def forward(self, v, k, q, mask):
        n_batches = q.size(0)

        v = self.linear_v(v).view(
            n_batches,
            -1,
            self.n_head,
            self.hidden_size_head
        ).transpose(1, 2)

        k = self.linear_k(k).view(
            n_batches,
            -1,
            self.n_head,
            self.hidden_size_head
        ).transpose(1, 2)

        q = self.linear_q(q).view(
            n_batches,
            -1,
            self.n_head,
            self.hidden_size_head
        ).transpose(1, 2)

        attention_ed = self.att(v, k, q, mask)
        attention_ed = attention_ed.transpose(1, 2).contiguous().view(
            n_batches,
            -1,
            self.hid_dim
        )

        attention_ed = self.linear_merge(attention_ed)

        return attention_ed

    def att(self, value, key, query, mask):
        d_k = query.size(-1)

        scores = torch.matmul(
            query, key.transpose(-2, -1)
        ) / math.sqrt(d_k)

        if mask is not None:
            scores = scores.masked_fill(mask, -1e9)

        att_map = F.softmax(scores, dim=-1)
        att_map = self.dropout(att_map)

        return torch.matmul(att_map, value)


class DPA(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout):
        super(DPA, self).__init__()

        self.multi_head_att = MHAtt(hid_dim, n_heads, dropout)

        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hid_dim)

    def forward(self, x, y, y_mask=None):

        x = self.norm1(x+self.dropout1(
            self.multi_head_att(y, y, x, y_mask)
        ))

        return x


class SA(nn.Module):
    def __init__(self, hid_dim, n_heads, dropout):
        super(SA, self).__init__()

        self.multi_head_att = MHAtt(hid_dim, n_heads, dropout)

        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(hid_dim)

    def forward(self, x, mask=None):

        x = self.norm1(x + self.dropout1(
            self.multi_head_att(x, x, x, mask)
        ))

        return x


class StackCrossAttention(nn.Module):
    def __init__(self, dim, n_head, dropout):
        super(StackCrossAttention, self).__init__()
        self.sca = SA(dim, n_head, dropout)
        self.spa = SA(dim, n_head, dropout)
        self.coa_cp = DPA(dim, n_head, dropout)

    def forward(self, protein_vector, compound_vector):
        compound_vector = self.sca(compound_vector, None)
        protein_vector = self.spa(protein_vector, None)
        protein_covector = self.coa_cp(protein_vector, compound_vector, None)

        return protein_covector, compound_vector


class EncoderCrossAttention(nn.Module):
    def __init__(self, dim, n_head, dropout, layers):
        super(EncoderCrossAttention, self).__init__()
        self.encoder_layers = nn.ModuleList([SA(dim, n_head, dropout) for _ in range(layers)])
        self.decoder_sa = nn.ModuleList([SA(dim, n_head, dropout) for _ in range(layers)])
        self.decoder_coa = nn.ModuleList([DPA(dim, n_head, dropout) for _ in range(layers)])
        self.layer_coa = layers

    def forward(self, protein_vector, compound_vector):
        for i in range(self.layer_coa):
            compound_vector = self.encoder_layers[i](compound_vector, None)
        for i in range(self.layer_coa):
            protein_vector = self.decoder_sa[i](protein_vector, None)
            protein_vector = self.decoder_coa[i](protein_vector, compound_vector, None)

        return protein_vector, compound_vector


class InterCrossAttention(nn.Module):
    def __init__(self, dim, n_head, dropout):
        super(InterCrossAttention, self).__init__()
        self.sca = SA(dim, n_head, dropout)
        self.spa = SA(dim, n_head, dropout)
        self.coa_pc = DPA(dim, n_head, dropout)
        self.coa_cp = DPA(dim, n_head, dropout)

    def forward(self, protein_vector, compound_vector):
        compound_vector = self.sca(compound_vector, None)
        protein_vector = self.spa(protein_vector, None)
        compound_covector = self.coa_pc(compound_vector, protein_vector, None)
        protein_covector = self.coa_cp(protein_vector, compound_vector, None)

        return protein_covector, compound_covector

