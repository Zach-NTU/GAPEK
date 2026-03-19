import numpy as np
import pandas as pd
import torch as th
from torch.utils.data import Dataset


class TwoFeaturesAndTargetsCombinedDataset(Dataset):
    def __init__(self,
                 esm2_dataframe,
                 smiles_dataframe,
                 source_dataframe,
                 data_type,
                 target_column="Kcat",
                 lg_transform=True):
        assert len(esm2_dataframe) == len(smiles_dataframe), "输入数据的长度应该相同"
        assert len(esm2_dataframe) == len(source_dataframe), "输入数据的长度应该相同"
        assert (esm2_dataframe["index"] == smiles_dataframe["index"]).all(), "输入数据条目之间需要一一匹配"
        assert (esm2_dataframe["index"] == source_dataframe.index).all(), "输入数据条目之间需要一一匹配"
        self.esm2_data = th.tensor(esm2_dataframe.iloc[:, 1:].to_numpy(), dtype=data_type)
        self.smiles_data = th.tensor(smiles_dataframe.iloc[:, 1:].to_numpy(), dtype=data_type)
        target_sliced = source_dataframe[target_column].to_numpy()
        if lg_transform:
            target_sliced = np.log10(target_sliced)
        self.target_values = th.tensor(target_sliced, dtype=data_type)
        self.target_values = self.target_values.unsqueeze(1)

    def __len__(self):
        return len(self.target_values)

    def __getitem__(self, idx):
        return self.esm2_data[idx], self.smiles_data[idx], self.target_values[idx]


class ThreeFeaturesAndTargetsCombinedDataset(Dataset):
    def __init__(self,
                 esm2_dataframe: pd.DataFrame,
                 smiles_dataframe: pd.DataFrame,
                 fingerprint_dataframe: pd.DataFrame,
                 source_dataframe: pd.DataFrame,
                 data_type: th.dtype,
                 lg_transform: bool = True):
        assert len(esm2_dataframe) == len(smiles_dataframe), "输入数据的长度应该相同"
        assert len(esm2_dataframe) == len(fingerprint_dataframe), "输入数据的长度应该相同"
        assert len(esm2_dataframe) == len(source_dataframe), "输入数据的长度应该相同"
        assert (esm2_dataframe["index"] == smiles_dataframe["index"]).all(), "输入数据条目之间需要一一匹配"
        assert (esm2_dataframe["index"] == fingerprint_dataframe["index"]).all(), "输入数据条目之间需要一一匹配"
        assert (esm2_dataframe["index"] == source_dataframe.index).all(), "输入数据条目之间需要一一匹配"
        self.esm2_data = th.tensor(esm2_dataframe.iloc[:, 1:].to_numpy(), dtype=data_type)
        self.smiles_data = th.tensor(smiles_dataframe.iloc[:, 1:].to_numpy(), dtype=data_type)
        self.fingerprint_data = th.tensor(fingerprint_dataframe.iloc[:, 1:].to_numpy(), dtype=data_type)
        target_sliced = source_dataframe["Kcat"].to_numpy()
        if lg_transform:
            target_sliced = np.log10(target_sliced)
        self.target_values = th.tensor(target_sliced, dtype=data_type)
        self.target_values = self.target_values.unsqueeze(1)

    def __len__(self):
        return len(self.target_values)

    def __getitem__(self, idx):
        return self.esm2_data[idx], th.cat([self.smiles_data[idx], self.fingerprint_data[idx]]), self.target_values[idx]


class TwoFeaturesCombinedDataset(Dataset):
    def __init__(self,
                 esm2_dataframe,
                 smiles_dataframe,
                 data_type):
        assert len(esm2_dataframe) == len(smiles_dataframe), "输入数据的长度应该相同"
        assert (esm2_dataframe["index"] == smiles_dataframe["index"]).all(), "输入数据条目之间需要一一匹配"
        self.esm2_data = th.tensor(esm2_dataframe.iloc[:, 1:].to_numpy(), dtype=data_type)
        self.smiles_data = th.tensor(smiles_dataframe.iloc[:, 1:].to_numpy(), dtype=data_type)

    def __len__(self):
        return len(self.esm2_data)

    def __getitem__(self, idx):
        return self.esm2_data[idx], self.smiles_data[idx]
