from Modules.CustomDataset import TwoFeaturesCombinedDataset
from ShaSpecModel import ShaSpecModelSAGroup

import os
import numpy as np
import pandas as pd
import sys
import tempfile
import subprocess
from typing import Dict, Optional

import torch as th
from torch.utils.data import DataLoader


RS = 20250106
th.manual_seed(RS)
np.random.seed(RS)
DataType = th.float32
BatchSize = 64
BatchSizeTest = 2 * BatchSize

if th.cuda.is_available():
    device = th.device("cuda")
    print("使用GPU进行计算。使用的GPU设备为：%s" % th.cuda.get_device_name(0))
else:
    device = th.device("cpu")
    input("未检测到GPU，是否采用CPU做运算设备？(输入回车以继续)")


def sequences_to_dataframe(input_sequences, target_column_name="EnzymeSequence"):
    if not isinstance(input_sequences, pd.DataFrame):
        try:
            series = pd.Series(input_sequences)
        except Exception:
            raise TypeError("无法将输入序列转化为DataFrame，请检查input_sequences的类型")
        return pd.DataFrame({target_column_name: series})
    df = input_sequences.copy()
    if target_column_name in df.columns:
        return df[[target_column_name]]
    elif len(df.columns) == 1:
        df.columns = [target_column_name]
        return df
    else:
        raise ValueError(
            "传入的 DataFrame 必须包含 target_column_name 列或只有单独一列"
            f"实际列名为 {list(df.columns)}"
        )


def predict(enzyme_sequences,
            substrate_sequences,
            model_name: str = "both",
            targets=None):
    if targets is None:
        targets = ["kcat", "Km", "Ki"]

    df_enzyme = sequences_to_dataframe(enzyme_sequences, target_column_name="EnzymeSequence")
    df_substrate = sequences_to_dataframe(substrate_sequences, target_column_name="SMILES")

    input_path_enzyme = tempfile.NamedTemporaryFile(suffix='.feather', delete=False).name
    input_path_substrate = tempfile.NamedTemporaryFile(suffix='.feather', delete=False).name
    output_path_enzyme = tempfile.NamedTemporaryFile(suffix='.csv', delete=False).name
    output_path_substrate = tempfile.NamedTemporaryFile(suffix='.csv', delete=False).name

    df_enzyme.to_feather(input_path_enzyme)
    df_substrate.to_feather(input_path_substrate)
    try:
        subprocess.run([
            sys.executable,
            r'.\FeatureEmbedding\ESM2\ESM2Utils.py',
            input_path_enzyme,
            output_path_enzyme
        ], check=True)
        subprocess.run([
            r'D:\anaconda\envs\zach_MoleBERT_Temp2\python.exe',
            r'.\FeatureEmbedding\MoleBERT\MoleBERTUtils.py',
            input_path_substrate,
            output_path_substrate
        ], check=True)

        dataframe_esm2 = pd.read_csv(output_path_enzyme)
        dataframe_smiles = pd.read_csv(output_path_substrate)
    finally:
        for path in [input_path_enzyme, input_path_substrate, output_path_enzyme, output_path_substrate]:
            if os.path.exists(path):
                os.unlink(path)

    dataset_main = TwoFeaturesCombinedDataset(dataframe_esm2, dataframe_smiles, DataType)

    best_model_path = {
        'GAPEK_kcat': r"./ModelCheckPoints/ModelBin/EarlyStopping/C_LSE-SG_DW-AW_6A6B_200E64B602R.pth",
        'GAPEK_Km': r".\ModelCheckPoints\Km_Ki\Standard\Km_ShaSpecSG_200E64B599R_ES(165E609R).pth",
        'GAPEK_Ki': r".\ModelCheckPoints\Km_Ki\Standard\Ki_ShaSpecSG_200E64B609R_ES(196E613R).pth",
        'GAPEKPlus_kcat': r".\ModelCheckPoints\ComparisonDot\@SERALoss\@BEST\C_LSE-SG_SERA-mixed0.4_450E64B600R_ES(437E604R).pth",
        'GAPEKPlus_Km': r".\ModelCheckPoints\Km_Ki\SERAmixed0.4\Km_ShaSpecSG_SERA-mixed0.4_450E64B617R_ES(419E622R).pth",
        'GAPEKPlus_Ki': r".\ModelCheckPoints\Km_Ki\SERAmixed0.4\Ki_ShaSpecSG_SERA-mixed0.4_450E64B607R_ES(445E616R).pth"
    }

    if model_name == "GAPEK":
        best_model_path = {k: v for k, v in best_model_path.items() if "Plus" not in v}
    elif model_name == "GAPEK+":
        best_model_path = {k: v for k, v in best_model_path.items() if "Plus" in v}

    best_model_path = {
        k: v for k, v in best_model_path.items() if k.split('_')[-1] in targets
    }

    results: Dict[str, Optional[np.ndarray]] = {k: None for k, v in best_model_path.items()}

    for model, path in best_model_path.items():
        dataloader = DataLoader(dataset=dataset_main, batch_size=BatchSizeTest, shuffle=False)
        main_model = ShaSpecModelSAGroup(1280, 300, 1)
        main_model = main_model.to(device=device).to(DataType)
        main_model.load_state_dict(th.load(path))

        all_predicted_values = list()
        main_model.eval()
        with th.no_grad():
            for esm2_features_test, smiles_features_test in dataloader:
                esm2_features_test = esm2_features_test.to(device=device)
                smiles_features_test = smiles_features_test.to(device=device)
                predicted_values, _, _, _ = main_model(esm2_features_test, smiles_features_test)
                try:
                    all_predicted_values += predicted_values.numpy(force=True).tolist()
                except TypeError:
                    all_predicted_values += predicted_values.detach().cpu().numpy().tolist()
        results[model] = np.array(all_predicted_values).flatten()
    output_df = pd.DataFrame(results)
    output_df.columns = output_df.columns + "_log10"
    output_df[output_df.columns.str.replace('_log10', '')] = 10 ** output_df
    return output_df

