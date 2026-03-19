from Modules.CustomDataset import TwoFeaturesAndTargetsCombinedDataset
from ShaSpecModel import ShaSpecModelAblation
from Modules.BalancedMSE import DensityWeightMSELoss
from ShaSpec_Evaluate import test_on_dataloader_return_dict
from Modules.Utils import LRAdjuster

import time
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from tqdm import tqdm as tm

import torch as th
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.data import Subset
from torch.optim import AdamW


DataType = th.float32
BatchSize = 64
BatchSizeTest = 2 * BatchSize
LearningRate = 0.001
TotalEpochs = 140
CheckpointPath = "./ModelCheckPoints/ComparisonDot"
ModelFileName = "Ab_MSE_%dE%dB%dR"
alpha = 0.06
beta = 0.06


DataFrameESM2 = pd.read_csv("./Datasets/ESM2Embedding.csv")
DataFrameSMILES = pd.read_csv("./Datasets/MoleBERTEmbedding.csv")
DataFrameSource = pd.read_csv("./Datasets/SFinalDataset_Normal(52805).csv")
DataSplitController = pd.read_csv("./Datasets/DataSplitController_Dot.csv", index_col="Index")
print("本地文件读取完成， DataSplitController 已加载")


DatasetMain = TwoFeaturesAndTargetsCombinedDataset(DataFrameESM2, DataFrameSMILES, DataFrameSource, DataType)

DatasetTest = Subset(DatasetMain, DataSplitController.loc[lambda x: x["Tag"] == "TestSet"].index)
DatasetTrain = Subset(DatasetMain,
                      DataSplitController.loc[lambda x: x["Tag"] == "TrainSet"].index)
print("按照DataSplitController，将数据集划分为两份。测试集大小：<%d>；训练集大小：<%d>" % (len(DatasetTest), len(DatasetTrain)))

DatasetAug_Enzyme = TwoFeaturesAndTargetsCombinedDataset(
    pd.read_csv("./Datasets/ESM2Embedding_Aug(1)_WDot.csv"),
    pd.read_csv("./Datasets/MoleBERTEmbedding_Aug(1)_WDot.csv"),
    pd.read_csv("./Datasets/Augmentation(1)_WDot.csv"),
    DataType
)
DatasetAug_Substrate = Subset(DatasetMain,
                              pd.read_csv(
                                  "./Datasets/DataSplitController_Aug_Dotted(99%,xx).csv", index_col="Index"
                              ).loc[lambda x: x["Tag"] == "Aug_SMILES"].index)
DatasetTrain = th.utils.data.ConcatDataset([DatasetTrain, DatasetAug_Enzyme, DatasetAug_Substrate])
print("导入数据增强，增强后的不带点训练集大小：<%d>" % len(DatasetTrain))

DataLoaderTest = DataLoader(dataset=DatasetTest, batch_size=BatchSizeTest, shuffle=False)
DataLoaderTrain = DataLoader(dataset=DatasetTrain, batch_size=BatchSize, shuffle=True)


if th.cuda.is_available():
    device = th.device("cuda")
    print("使用GPU进行计算。使用的GPU设备为：%s" % th.cuda.get_device_name(0))
else:
    device = th.device("cpu")
    input("未检测到GPU，是否采用CPU做运算设备？(输入回车以继续)")


for RS in [20250106, 20250695, 20250696, 20250697, 20250698, 20250699]:
    print("当前配置的随机数种子为<%d>" % RS)
    th.manual_seed(RS)
    np.random.seed(RS)

    MainModel = ShaSpecModelAblation(1280, 300, 1)
    MainModel = MainModel.to(device=device).to(DataType)

    all_targets = np.array([DatasetTrain[i][-1] for i in range(len(DatasetTrain))])
    print("【Train】(DW损失)目标值总量：%d" % len(all_targets))
    LossFunctionDWMSE = DensityWeightMSELoss(all_targets_of_train_set=all_targets, alpha=0.6)
    LossFunctionDom = nn.BCELoss()
    LossFunctionDist = nn.L1Loss()
    OPT = AdamW(MainModel.parameters(), lr=LearningRate, weight_decay=1e-3)
    LRA = LRAdjuster(LearningRate)

    ST = time.time()
    r2 = -999
    r2t = -999
    LossValue = th.tensor(999)
    TargetValues = th.tensor([999])
    Scores = pd.DataFrame(columns=["R2", "RM", "MA", "PC", "SC", "LossValues"])
    Scores2 = pd.DataFrame(columns=["R2", "RM", "MA", "PC", "SC"])
    for epoch in range(TotalEpochs):
        ProgressBar = tm(enumerate(DataLoaderTrain), total=len(DataLoaderTrain))
        for i, (ESM2Features, SMILESFeatures, TargetValues) in ProgressBar:
            MainModel.train()
            ESM2Features = ESM2Features.to(device=device)
            SMILESFeatures = SMILESFeatures.to(device=device)
            TargetValues = TargetValues.to(device=device)
            PredictedValues, _, _, _ = MainModel(ESM2Features, SMILESFeatures)
            LossValue = LossFunctionDWMSE(PredictedValues, TargetValues)
            OPT.zero_grad()
            LossValue.backward()
            OPT.step()
            ProgressBar.set_description("【Train】当前正在迭代%d/%d个Epoch.上个epoch后测试集R2=%.4f;训练集R2=%.4f;" %
                                        (epoch+1, TotalEpochs, r2, r2t))
        result_dict = test_on_dataloader_return_dict(MainModel, DataLoaderTest, on_device=device)
        result_dict_train = test_on_dataloader_return_dict(MainModel, DataLoaderTrain, on_device=device)
        LRA.adjust_learning_rate_on_opt(OPT, r2t)
        r2 = result_dict["R2"]
        r2t = result_dict_train["R2"]
        Scores.loc[epoch] = result_dict
        Scores2.loc[epoch] = result_dict_train
        Scores.loc[epoch, "LossValues"] = LossValue.item()
    print("【Train】 T=%.2f" % (time.time() - ST))
    print("【Train】 BatchSize(%d), Epoch(%d), 最终模型R2评分为:%.4f" %
          (BatchSize, TotalEpochs, Scores["R2"].iloc[-1]))

    Name = ModelFileName % (TotalEpochs, BatchSize, int(Scores["R2"].iloc[-1] * 1000))
    print("【Train】 将模型 %s 保存至本地文件..." % Name)

    plt.figure(0)
    plt.clf()
    plt.plot(Scores["R2"])
    plt.title("[TrainWithDotted] all R2Scores on test set")
    plt.savefig(CheckpointPath + "/%s.png" % Name)


    th.save(MainModel.state_dict(), CheckpointPath + "/%s.pth" % Name)
    Scores2.columns = [i + "Train" for i in Scores2.columns]
    pd.concat(
        [Scores, Scores2],
        axis=1,
        ignore_index=False
    ).to_csv(CheckpointPath + "/%s_Scores.csv" % Name, index=False)
