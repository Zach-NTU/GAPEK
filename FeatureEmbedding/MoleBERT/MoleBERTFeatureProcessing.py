from molebert.loader import mol_to_graph_data_obj_simple
from molebert.model import GNN

import pandas as pd
from tqdm import tqdm as tm
from rdkit import Chem

import torch as th


DataSetRootPath = "../../Datasets"


DataFrameSource = pd.read_csv(DataSetRootPath + "/SFinalDataset_Normal(52805).csv")
Name_OutputFile = "MoleBERTEmbedding.csv"
UniqueSMILESAll = pd.DataFrame(DataFrameSource["SMILES"].unique())
UniqueSMILESAll.columns = ["SMILES"]


EmbeddingModel = GNN(num_layer=5, emb_dim=300)
EmbeddingModel.from_pretrained("./molebert/model_gin/Mole-BERT.pth")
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
    ProgressBar.set_description("正在提取底物Embedding: ")

EmbeddingsDataFrame = pd.DataFrame(Embeddings)
EmbeddingsDataFrame.index = UniqueSMILESAll.index
QueryTable = pd.concat([UniqueSMILESAll, EmbeddingsDataFrame], axis=1)
OutputEmbeddings = DataFrameSource.merge(QueryTable, how="left", on="SMILES")
OutputEmbeddings.drop(columns=DataFrameSource.columns, inplace=True)
OutputEmbeddings.to_csv(DataSetRootPath + "/%s" % Name_OutputFile, index_label="index")

