import os
import time
import pandas as pd
from tqdm import tqdm as tm

import esm
import torch as th


DataSetRootPath = "../../Datasets"
TorchRootPath = r"E:\ZachWorKSpace\PyCharmIDE\酶动力学参数预测Main\FeatureEmbedding\ESM2"
os.environ['TORCH_HOME'] = TorchRootPath

if os.path.exists(TorchRootPath + r"\hub\checkpoints\esm2_t33_650M_UR50D.pt"):
    print("检测到根目录下存在的的ESM2_T33模型......")
else:
    print("未检测到下载的ESM2_T33模型！")
    time.sleep(3)
    exit(0)

ESM2Model, AlphaBet = esm.pretrained.esm2_t33_650M_UR50D()
ESM2Model = ESM2Model.to("cuda")

BatchConverter = AlphaBet.get_batch_converter()

ESM2Model.eval()
print("成功读取ESM2模型......")


SourceDatasetFileNames = ["SFinalDataset_Km_Normal(54765).csv", "SFinalDataset_Ki_Normal(11868).csv"]
SourceFeatherFileNames = ["UniqueSequenceAll_Km.feather", "UniqueSequenceAll_Ki.feather"]

for SourceFeatherFileName in SourceFeatherFileNames:
    if "Km" in SourceFeatherFileName:
        TargetType = "Km"
    elif "Ki" in SourceFeatherFileName:
        TargetType = "Ki"
    else:
        raise KeyError("无法识别当前处理的酶动力学参数类型！")
    print("正在处理的酶动力学参数为：%s" % TargetType)
    print("对应唯一序列文件名为：%s" % SourceFeatherFileName)

    UniqueSequenceAll = pd.read_feather("./%s" % SourceFeatherFileName)
    SequenceLensAll = UniqueSequenceAll["EnzymeSequence"].apply(len)
    print(UniqueSequenceAll.head(5))
    print("最长的序列长度为%d" % max(SequenceLensAll))
    ZippedInputs = zip(UniqueSequenceAll.index, UniqueSequenceAll["EnzymeSequence"])

    Embeddings = list()
    ProgressBar = tm(enumerate(ZippedInputs), total=len(UniqueSequenceAll))
    for i, current_input in ProgressBar:
        Index, SourceSequence, Token = BatchConverter([current_input])
        with th.no_grad():
            ESM2Output = ESM2Model(Token.to("cuda"), repr_layers=[33], return_contacts=False)
        Embeddings.append(ESM2Output["representations"][33][0, 1:(SequenceLensAll[i]+1)].mean(0).tolist())
        ProgressBar.set_description("正在提取酶蛋白Embedding: ")

    EmbeddingsDataFrame = pd.DataFrame(Embeddings)
    EmbeddingsDataFrame.index = UniqueSequenceAll.index
    QueryTable = pd.concat([UniqueSequenceAll, EmbeddingsDataFrame], axis=1)
    DataFrameSource = pd.read_csv(DataSetRootPath + "/%s" % [n for n in SourceDatasetFileNames if TargetType in n][0])
    print("读取源文件表格：%s" % [n for n in SourceDatasetFileNames if TargetType in n][0])
    OutputEmbeddings = DataFrameSource.merge(QueryTable, how="left", on="EnzymeSequence")
    OutputEmbeddings.drop(columns=DataFrameSource.columns, inplace=True)
    OutputEmbeddings.to_csv("../../Datasets/ESM2Embedding_%s.csv" % TargetType, index_label="index")

