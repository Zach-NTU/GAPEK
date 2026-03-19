from Model import MultiViewAggModel

import numpy as np
from sklearn.metrics import r2_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error

import torch as th
from torch.utils.data import DataLoader


def test_on_dataloader(model: MultiViewAggModel, test_dataloader: DataLoader, on_device: th.device):
    all_predicted_values = list()
    all_target_values = list()
    model.eval()
    with th.no_grad():
        for esm2_features_test, smiles_features_test, target_values in test_dataloader:
            esm2_features_test = esm2_features_test.to(device=on_device)
            smiles_features_test = smiles_features_test.to(device=on_device)
            predicted_values = model(esm2_features_test, smiles_features_test)
            all_predicted_values += predicted_values.numpy(force=True).tolist()
            all_target_values += target_values.numpy(force=True).tolist()
    y_true = np.array(all_target_values)
    y_predicted = np.array(all_predicted_values)
    r2 = r2_score(y_true, y_predicted)
    r_mse = np.sqrt(mean_squared_error(y_true, y_predicted))
    mae = mean_absolute_error(y_true, y_predicted)
    return r2, r_mse, mae

