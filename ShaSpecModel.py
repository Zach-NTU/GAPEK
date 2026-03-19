from Modules.CoAttention import InterCrossAttention
from Modules.GCFAGG import Swish

import torch
import torch.nn as nn


class ShaSpecModel(nn.Module):
    def __init__(
            self,
            enzyme_input_dim=1280,
            compound_input_dim=300,
            target_dimension=1
    ):
        super(ShaSpecModel, self).__init__()
        self.dropout_prob = 0.1

        self.enzyme_linear = nn.Linear(enzyme_input_dim, 1280)
        self.compound_linear = nn.Linear(compound_input_dim, 1280)

        self.enzyme_specific_linear = nn.Linear(1280, 2560)
        self.enzyme_specific_conv = nn.Conv1d(1, 1, kernel_size=3, stride=1, padding=1)
        self.enzyme_specific_pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.enzyme_specific_dropout = nn.Dropout(self.dropout_prob)

        self.compound_specific_linear = nn.Linear(1280, 2560)
        self.compound_specific_conv = nn.Conv1d(1, 1, kernel_size=3, stride=1, padding=1)
        self.compound_specific_pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.compound_specific_dropout = nn.Dropout(self.dropout_prob)

        self.shared_co_attention = InterCrossAttention(dim=1280, n_head=8, dropout=self.dropout_prob)

        self.enzyme_projection_ca = nn.MultiheadAttention(embed_dim=1280,
                                                          num_heads=8,
                                                          dropout=self.dropout_prob,
                                                          batch_first=True)

        self.compound_projection_ca = nn.MultiheadAttention(embed_dim=1280,
                                                            num_heads=8,
                                                            dropout=self.dropout_prob,
                                                            batch_first=True)

        self.regressor = nn.Sequential(
            nn.Linear(1280+1280, 1280),
            Swish(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(1280, 640),
            Swish(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(640, target_dimension)
        )

        self.dom_classifier = nn.Sequential(
            nn.Linear(1280, 640),
            nn.ReLU(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(640, 320),
            nn.ReLU(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(320, target_dimension),
            nn.Sigmoid()
        )

    def forward(self, enzyme_input, compound_input):
        enzyme_input = self.enzyme_linear(enzyme_input)
        compound_input = self.compound_linear(compound_input)

        shared_enzyme_feature, shared_compound_feature = self.shared_co_attention(
            enzyme_input.unsqueeze(1),
            compound_input.unsqueeze(1)
        )

        specific_enzyme_feature = self.enzyme_specific_linear(enzyme_input)
        specific_enzyme_feature = self.enzyme_specific_conv(specific_enzyme_feature.unsqueeze(1))
        specific_enzyme_feature = self.enzyme_specific_pool(specific_enzyme_feature)
        specific_enzyme_feature = self.enzyme_specific_dropout(specific_enzyme_feature)
        specific_compound_feature = self.compound_specific_linear(compound_input)
        specific_compound_feature = self.compound_specific_conv(specific_compound_feature.unsqueeze(1))
        specific_compound_feature = self.compound_specific_pool(specific_compound_feature)
        specific_compound_feature = self.compound_specific_dropout(specific_compound_feature)

        enzyme_feature, _ = self.enzyme_projection_ca(query=shared_enzyme_feature,
                                                      key=specific_enzyme_feature,
                                                      value=specific_enzyme_feature)
        enzyme_feature += shared_enzyme_feature
        enzyme_feature = enzyme_feature.squeeze(1)

        compound_feature, _ = self.compound_projection_ca(query=shared_compound_feature,
                                                          key=specific_compound_feature,
                                                          value=specific_compound_feature)
        compound_feature += shared_compound_feature
        compound_feature = compound_feature.squeeze(1)

        combined_feature = torch.cat([enzyme_feature, compound_feature], dim=1)
        out = self.regressor(combined_feature)

        specific_feature_combined = torch.cat(
            [specific_enzyme_feature.squeeze(1),
             specific_compound_feature.squeeze(1)],
            dim=0
        )
        dom_cla_result = self.dom_classifier(specific_feature_combined)

        return out, dom_cla_result, shared_enzyme_feature.squeeze(1), shared_compound_feature.squeeze(1)


class ShaSpecModelSAGroup(nn.Module):
    def __init__(
            self,
            enzyme_input_dim=1280,
            compound_input_dim=300,
            target_dimension=1
    ):
        super(ShaSpecModelSAGroup, self).__init__()
        self.dropout_prob = 0.1

        self.enzyme_linear = nn.Linear(enzyme_input_dim, 1280)
        self.compound_linear = nn.Linear(compound_input_dim, 1280)


        self.enzyme_specific_sa = nn.MultiheadAttention(embed_dim=40,
                                                        num_heads=2,
                                                        dropout=self.dropout_prob,
                                                        batch_first=True)
        self.enzyme_specific_ln = nn.LayerNorm(40)

        self.compound_specific_sa = nn.MultiheadAttention(embed_dim=40,
                                                          num_heads=2,
                                                          dropout=self.dropout_prob,
                                                          batch_first=True)
        self.compound_specific_ln = nn.LayerNorm(40)

        self.shared_co_attention = InterCrossAttention(dim=40, n_head=4, dropout=self.dropout_prob)

        self.enzyme_projection_ca = nn.MultiheadAttention(embed_dim=40,
                                                          num_heads=2,
                                                          dropout=self.dropout_prob,
                                                          batch_first=True)

        self.compound_projection_ca = nn.MultiheadAttention(embed_dim=40,
                                                            num_heads=2,
                                                            dropout=self.dropout_prob,
                                                            batch_first=True)


        self.regressor = nn.Sequential(
            nn.Linear(1280+1280, 1280),
            Swish(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(1280, 640),
            Swish(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(640, target_dimension)
        )

        self.dom_classifier = nn.Sequential(
            nn.Linear(1280, 640),
            nn.ReLU(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(640, 320),
            nn.ReLU(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(320, target_dimension),
            nn.Sigmoid()
        )

    def forward(self, enzyme_input, compound_input):
        enzyme_input = self.enzyme_linear(enzyme_input)
        compound_input = self.compound_linear(compound_input)

        enzyme_input = enzyme_input.view(-1, 32, 40)
        compound_input = compound_input.view(-1, 32, 40)

        shared_enzyme_feature, shared_compound_feature = self.shared_co_attention(
            enzyme_input,
            compound_input
        )

        specific_enzyme_feature, _ = self.enzyme_specific_sa(query=enzyme_input,
                                                             key=enzyme_input,
                                                             value=enzyme_input)
        specific_enzyme_feature = self.enzyme_specific_ln(specific_enzyme_feature)
        specific_compound_feature, _ = self.compound_specific_sa(query=compound_input,
                                                                 key=compound_input,
                                                                 value=compound_input)
        specific_compound_feature = self.compound_specific_ln(specific_compound_feature)

        enzyme_feature, _ = self.enzyme_projection_ca(query=shared_enzyme_feature,
                                                      key=specific_enzyme_feature,
                                                      value=specific_enzyme_feature)
        enzyme_feature += shared_enzyme_feature
        enzyme_feature = enzyme_feature.reshape(-1, 1280)

        compound_feature, _ = self.compound_projection_ca(query=shared_compound_feature,
                                                          key=specific_compound_feature,
                                                          value=specific_compound_feature)
        compound_feature += shared_compound_feature
        compound_feature = compound_feature.reshape(-1, 1280)

        combined_feature = torch.cat([enzyme_feature, compound_feature], dim=1)
        out = self.regressor(combined_feature)

        specific_feature_combined = torch.cat(
            [specific_enzyme_feature.reshape(-1, 1280),
             specific_compound_feature.reshape(-1, 1280)],
            dim=0
        )
        dom_cla_result = self.dom_classifier(specific_feature_combined)

        return out, dom_cla_result, shared_enzyme_feature.reshape(-1, 1280), shared_compound_feature.reshape(-1, 1280)


class ShaSpecModelAblation(nn.Module):
    def __init__(
            self,
            enzyme_input_dim=1280,
            compound_input_dim=300,
            target_dimension=1
    ):
        super(ShaSpecModelAblation, self).__init__()
        self.dropout_prob = 0.1

        self.regressor = nn.Sequential(
            nn.Linear(enzyme_input_dim+compound_input_dim, 1280),
            Swish(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(1280, 640),
            Swish(),
            nn.Dropout(self.dropout_prob),
            nn.Linear(640, target_dimension)
        )

    def forward(self, enzyme_input, compound_input):
        combined_feature = torch.cat([enzyme_input, compound_input], dim=1)
        out = self.regressor(combined_feature)

        return out, None, None, None
