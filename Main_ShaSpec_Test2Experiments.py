from Modules.CustomDataset import TwoFeaturesAndTargetsCombinedDataset
from ShaSpecModel import ShaSpecModelSAGroup
from ShaSpec_Evaluate import test_on_dataloader_return_dict

import os
import numpy as np
import pandas as pd

import torch as th
from torch.utils.data import DataLoader
from torch.utils.data import Subset


RS = 20250106
th.manual_seed(RS)
np.random.seed(RS)
DataType = th.float32
BatchSize = 64
BatchSizeTest = 2 * BatchSize
CheckpointPath = "./ModelCheckPoints/Experiments/"
ModelFileName = r".\ModelCheckPoints\ComparisonDot\@SERALoss\@BEST\C_LSE-SG_SERA-mixed0.4_450E64B600R_ES(437E604R).pth"


DataFrameESM2 = pd.read_csv("./Datasets/ESM2Embedding.csv")
DataFrameSMILES = pd.read_csv("./Datasets/MoleBERTEmbedding.csv")
DataFrameSource = pd.read_csv("./Datasets/SFinalDataset_Normal(52805).csv")
DatasetMain = TwoFeaturesAndTargetsCombinedDataset(DataFrameESM2, DataFrameSMILES, DataFrameSource, DataType)


if th.cuda.is_available():
    device = th.device("cuda")
    print("使用GPU进行计算。使用的GPU设备为：%s" % th.cuda.get_device_name(0))
else:
    device = th.device("cpu")
    input("未检测到GPU，是否采用CPU做运算设备？(输入回车以继续)")


MainModel = ShaSpecModelSAGroup(1280, 300, 1)
MainModel = MainModel.to(device=device).to(DataType)
MainModel.load_state_dict(th.load(ModelFileName))

DataSplitController = pd.read_csv("./Datasets/DataSplitController_Dot.csv", index_col="Index")
DatasetTest = Subset(DatasetMain, DataSplitController.loc[lambda x: x["Tag"] == "TestSet"].index)
DataLoaderTest = DataLoader(dataset=DatasetTest, batch_size=BatchSizeTest, shuffle=False)
print("所读取模型在普通测试集的指标为：")
print(pd.Series(test_on_dataloader_return_dict(MainModel, DataLoaderTest, device)).to_frame().T)


DataSplitController = pd.read_csv("./Datasets/DataSplitController_Test_TailRegion.csv", index_col="Index")
print("本地文件读取完成， DataSplitController 已加载")

TestSetDict = dict()
for Interval in DataSplitController["Tag"].unique().tolist():
    TestSetDict[Interval] = Subset(DatasetMain, DataSplitController.loc[lambda x: x["Tag"] == Interval].index)
print("测试集划分完成！测试集条目数如下：")
print(
    pd.DataFrame({"Interval": list(TestSetDict.keys()), "Size": [len(dataset) for dataset in TestSetDict.values()]})
)

TestDataLoaderDict = dict()
for Interval in TestSetDict.keys():
    TestDataLoaderDict[Interval] = DataLoader(dataset=TestSetDict[Interval], batch_size=BatchSizeTest, shuffle=False)

Scores2 = pd.DataFrame(columns=["R2", "RM", "MA", "PC", "SC"])
for Interval in TestDataLoaderDict.keys():
    result_dict = test_on_dataloader_return_dict(MainModel, TestDataLoaderDict[Interval], on_device=device)
    Scores2.loc[Interval] = result_dict
Scores2.to_csv(CheckpointPath + "Test_TailRegion_" + os.path.basename(ModelFileName).split(".")[0] + ".csv",
               index=True,
               index_label="Interval")


print("测试结束！")
print(Scores2)
