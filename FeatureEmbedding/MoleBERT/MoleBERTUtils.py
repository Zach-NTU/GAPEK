from molebert.loader import mol_to_graph_data_obj_simple
from molebert.model import GNN

import pandas as pd
from tqdm import tqdm as tm
from rdkit import Chem

import torch as th

import sys


def fprint(text, prefix="【子程序-MoleBERTUtils】"):
    print(prefix, text)


if __name__ == "__main__":
    fprint("开始处理底物序列...")

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    EmbeddingModel = GNN(num_layer=5, emb_dim=300)
    EmbeddingModel.from_pretrained(r"E:\ZachWorKSpace\PyCharmIDE\酶动力学参数预测Main\FeatureEmbedding\MoleBERT\molebert\model_gin\Mole-BERT.pth")

    fprint("读取底物序列...")
    UniqueSMILESAll = pd.read_feather(input_path)
    SMILESListAll = UniqueSMILESAll["SMILES"].tolist()

    Embeddings = list()
    empty = [0 for i in range(300)]
    ProgressBar = tm(SMILESListAll)
    for smiles in ProgressBar:
        if "*" in smiles:
            Embeddings.append(empty.copy())
            continue
        mol = Chem.MolFromSmiles(smiles)
        data = mol_to_graph_data_obj_simple(mol)
        EmbeddingModel.eval()
        with th.no_grad():
            all_representations = EmbeddingModel(data)
        Embeddings.append(all_representations.mean(0).tolist())
        ProgressBar.set_description("【子程序-MoleBERTUtils】正在提取底物Embedding: ")

    fprint("将结果输出至临时文件...")
    EmbeddingsDataFrame = pd.DataFrame(Embeddings)
    EmbeddingsDataFrame.to_csv(output_path, index_label="index")
    fprint("处理结束！")

