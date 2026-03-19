from molebert.loader import mol_to_graph_data_obj_simple
from molebert.model import GNN

import pandas as pd
from tqdm import tqdm as tm
from rdkit import Chem

import torch as th


DataSetRootPath = "../../Datasets"

EmbeddingModel = GNN(num_layer=5, emb_dim=300)
EmbeddingModel.from_pretrained("./molebert/model_gin/Mole-BERT.pth")


SourceDatasetFileNames = ["SFinalDataset_Km_Normal(54765).csv", "SFinalDataset_Ki_Normal(11868).csv"]
SourceFeatherFileNames = ["UniqueSMILESAll_Km.feather", "UniqueSMILESAll_Ki.feather"]

for SourceFeatherFileName in SourceFeatherFileNames:
    if "Km" in SourceFeatherFileName:
        TargetType = "Km"
    elif "Ki" in SourceFeatherFileName:
        TargetType = "Ki"
    else:
        raise KeyError("无法识别当前处理的酶动力学参数类型！")
    print("正在处理的酶动力学参数为：%s" % TargetType)
    print("对应唯一序列文件名为：%s" % SourceFeatherFileName)

    UniqueSMILESAll = pd.read_feather("./%s" % SourceFeatherFileName)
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
    DataFrameSource = pd.read_csv(DataSetRootPath + "/%s" % [n for n in SourceDatasetFileNames if TargetType in n][0])
    print("读取源文件表格：%s" % [n for n in SourceDatasetFileNames if TargetType in n][0])
    OutputEmbeddings = DataFrameSource.merge(QueryTable, how="left", on="SMILES")
    OutputEmbeddings.drop(columns=DataFrameSource.columns, inplace=True)
    OutputEmbeddings.to_csv(DataSetRootPath + "/MoleBERTEmbedding_%s.csv" % TargetType, index_label="index")

