from Modules.CustomDataset import TwoFeaturesAndTargetsCombinedDataset
from ShaSpecModel import ShaSpecModelSAGroup
from ShaSpec_Evaluate import test_on_dataloader_return_dict

import os
import numpy as np
import pandas as pd

import torch as th
from torch.utils.data import DataLoader
from torch.utils.data import Subset


SourceDatasetFileNames = ["SFinalDataset_Km_Normal(54765).csv", "SFinalDataset_Ki_Normal(11868).csv"]
BestModelPath_Km = r".\ModelCheckPoints\Km_Ki\Standard\Km_ShaSpecSG_200E64B599R_ES(165E609R).pth"
BestModelPath_Ki = r".\ModelCheckPoints\Km_Ki\Standard\Ki_ShaSpecSG_200E64B609R_ES(196E613R).pth"
for SourceDatasetFileName in SourceDatasetFileNames:
    if "Km" in SourceDatasetFileName:
        TargetType = "Km"
    elif "Ki" in SourceDatasetFileName:
        TargetType = "Ki"
    else:
        raise KeyError("无法识别当前处理的酶动力学参数类型！")
    print("当前酶动力学参数为：%s" % TargetType)

    RS = 20250106
    th.manual_seed(RS)
    np.random.seed(RS)
    DataType = th.float32
    BatchSize = 64
    BatchSizeTest = 2 * BatchSize
    CheckpointPath = "./ModelCheckPoints/Experiments/Km_Ki/"
    ModelFileName = BestModelPath_Km if TargetType == "Km" else BestModelPath_Ki

    DataFrameESM2 = pd.read_csv("./Datasets/ESM2Embedding_%s.csv" % TargetType)
    DataFrameSMILES = pd.read_csv("./Datasets/MoleBERTEmbedding_%s.csv" % TargetType)
    DataFrameSource = pd.read_csv("./Datasets/" + SourceDatasetFileName)
    DatasetMain = TwoFeaturesAndTargetsCombinedDataset(
        DataFrameESM2, DataFrameSMILES, DataFrameSource, DataType, target_column=TargetType)

    if th.cuda.is_available():
        device = th.device("cuda")
        print("使用GPU进行计算。使用的GPU设备为：%s" % th.cuda.get_device_name(0))
    else:
        device = th.device("cpu")
        input("未检测到GPU，是否采用CPU做运算设备？(输入回车以继续)")

    MainModel = ShaSpecModelSAGroup(1280, 300, 1)
    MainModel = MainModel.to(device=device).to(DataType)
    MainModel.load_state_dict(th.load(ModelFileName))

    DataSplitController = pd.read_csv("./Datasets/DataSplitController_Dot_%s.csv" % TargetType, index_col="Index")
    DatasetTest = Subset(DatasetMain, DataSplitController.loc[lambda x: x["Tag"] == "TestSet"].index)
    DataLoaderTest = DataLoader(dataset=DatasetTest, batch_size=BatchSizeTest, shuffle=False)
    print("所读取模型在普通测试集的指标为：")
    print(pd.Series(test_on_dataloader_return_dict(MainModel, DataLoaderTest, device)).to_frame().T)


    DataSplitController = pd.read_csv(
        "./Datasets/DataSplitController_Test_TailRegion_%s.csv" % TargetType, index_col="Index")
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
        TestDataLoaderDict[Interval] = DataLoader(
            dataset=TestSetDict[Interval], batch_size=BatchSizeTest, shuffle=False)

    Scores2 = pd.DataFrame(columns=["R2", "RM", "MA", "PC", "SC"])
    for Interval in TestDataLoaderDict.keys():
        result_dict = test_on_dataloader_return_dict(MainModel, TestDataLoaderDict[Interval], on_device=device)
        Scores2.loc[Interval] = result_dict
    Scores2.to_csv(CheckpointPath + "Test_TailRegion_" + os.path.basename(ModelFileName).replace(".pth", "") + ".csv",
                   index=True,
                   index_label="Interval")

    print("测试结束！")
    print(Scores2)
