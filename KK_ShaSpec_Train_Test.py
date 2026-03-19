from Modules.CustomDataset import TwoFeaturesAndTargetsCombinedDataset
from ShaSpecModel import ShaSpecModelSAGroup
from Modules.BalancedMSE import DensityWeightMSELoss
from ShaSpec_Evaluate import test_on_dataloader
from Modules.Utils import LRAdjuster

import time
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from copy import deepcopy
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
TotalEpochs = 200
CheckpointPath = "./ModelCheckPoints/Km_Ki"
ModelFileName = "%s_ShaSpecSG_%dE%dB%dR"
alpha = 0.06
beta = 0.06


SourceDatasetFileNames = ["SFinalDataset_Km_Normal(54765).csv", "SFinalDataset_Ki_Normal(11868).csv"]
for SourceDatasetFileName in SourceDatasetFileNames:
    if "Km" in SourceDatasetFileName:
        TargetType = "Km"
    elif "Ki" in SourceDatasetFileName:
        TargetType = "Ki"
    else:
        raise KeyError("无法识别当前处理的酶动力学参数类型！")
    print("当前酶动力学参数为：%s" % TargetType)

    DataFrameESM2 = pd.read_csv("./Datasets/ESM2Embedding_%s.csv" % TargetType)
    DataFrameSMILES = pd.read_csv("./Datasets/MoleBERTEmbedding_%s.csv" % TargetType)
    DataFrameSource = pd.read_csv("./Datasets/%s" % SourceDatasetFileName)
    DataSplitController = pd.read_csv("./Datasets/DataSplitController_Dot_%s.csv" % TargetType, index_col="Index")
    print("本地文件读取完成， DataSplitController 已加载")
    DatasetMain = TwoFeaturesAndTargetsCombinedDataset(
        DataFrameESM2,
        DataFrameSMILES,
        DataFrameSource,
        DataType,
        target_column=TargetType)

    DatasetTest = Subset(DatasetMain, DataSplitController.loc[lambda x: x["Tag"] == "TestSet"].index)
    DatasetTrain = Subset(DatasetMain, DataSplitController.loc[lambda x: x["Tag"] == "TrainSet"].index)
    print("按照DataSplitController，将数据集划分为两份。测试集大小：<%d>；训练集大小：<%d>" % (len(DatasetTest), len(DatasetTrain)))

    DatasetAug_Enzyme = TwoFeaturesAndTargetsCombinedDataset(
        pd.read_csv("./Datasets/ESM2Embedding_Aug_%s.csv" % TargetType),
        pd.read_csv("./Datasets/MoleBERTEmbedding_Aug_%s.csv" % TargetType),
        pd.read_csv("./Datasets/Augmentation_%s.csv" % TargetType),
        DataType,
        target_column=TargetType
    )
    DatasetAug_Substrate = Subset(DatasetMain,
                                  pd.read_csv(
                                      "./Datasets/DataSplitController_Aug_Dotted_%s(99%%,xx).csv" % TargetType,
                                      index_col="Index"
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

    RandomStateList = [20250106, 20250107, 20250108, 20250109, 20250110, 20250111]
    for RS in RandomStateList:
        print("——————当前参数：%s，随机数种子：%d(%d of %d)；——————" %
              (TargetType, RS, RandomStateList.index(RS)+1, len(RandomStateList)))
        th.manual_seed(RS)
        np.random.seed(RS)

        MainModel = ShaSpecModelSAGroup(1280, 300, 1)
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
        Scores = {"R2": list(), "R2Train": list(),
                  "RM": list(), "RMTrain": list(),
                  "MA": list(), "MATrain": list(),
                  "LossValues": list()}
        BestEpoch = -999
        BestR2Score = -999
        BestStateDict = None

        for epoch in range(TotalEpochs):
            ProgressBar = tm(enumerate(DataLoaderTrain), total=len(DataLoaderTrain))
            for i, (ESM2Features, SMILESFeatures, TargetValues) in ProgressBar:
                MainModel.train()
                ESM2Features = ESM2Features.to(device=device)
                SMILESFeatures = SMILESFeatures.to(device=device)
                TargetValues = TargetValues.to(device=device)
                PredictedValues, DomCLAs, SharedEnzymeFeature, SharedCompoundFeature = MainModel(ESM2Features,
                                                                                                 SMILESFeatures)
                PredictionLoss = LossFunctionDWMSE(PredictedValues, TargetValues)
                DomLabels = th.tensor(
                    np.concatenate(
                        [np.full([DomCLAs.shape[0] // 2, 1], fill_value=0),
                         np.full([DomCLAs.shape[0] // 2, 1], fill_value=1)],
                        axis=0
                    )
                ).to(DataType).to(device)
                DomLoss = LossFunctionDom(DomCLAs, DomLabels)
                DistLoss = LossFunctionDist(SharedEnzymeFeature, SharedCompoundFeature)
                LossValue = PredictionLoss + alpha * DistLoss + beta * DomLoss
                OPT.zero_grad()
                LossValue.backward()
                OPT.step()
                ProgressBar.set_description("【Train】当前正在迭代%d/%d个Epoch.上个epoch后测试集R2=%.4f;训练集R2=%.4f;" %
                                            (epoch+1, TotalEpochs, r2, r2t))
            r2, rm, ma = test_on_dataloader(MainModel, DataLoaderTest, on_device=device)
            r2t, rmt, mat = test_on_dataloader(MainModel, DataLoaderTrain, on_device=device)
            LRA.adjust_learning_rate_on_opt(OPT, r2t)
            Scores["R2"].append(r2)
            Scores["R2Train"].append(r2t)
            Scores["RM"].append(rm)
            Scores["RMTrain"].append(rmt)
            Scores["MA"].append(ma)
            Scores["MATrain"].append(mat)
            Scores["LossValues"].append(LossValue.item())
            if r2 > BestR2Score:
                BestEpoch = epoch
                BestR2Score = r2
                BestStateDict = deepcopy(MainModel.state_dict())

        print("【Train】 T=%.2f" % (time.time() - ST))
        print("【Train】 BatchSize(%d), Epoch(%d), 最终模型R2评分为:%.4f" %
              (BatchSize, TotalEpochs, Scores["R2"][-1]))
        Name = ModelFileName % (TargetType, TotalEpochs, BatchSize, int(Scores["R2"][-1] * 1000))
        print("【Train】 将模型 %s 保存至本地文件..." % Name)
        plt.figure(0)
        plt.clf()
        plt.plot(Scores["R2"])
        plt.title("[TrainWithDotted] all R2Scores on test set")
        plt.savefig(CheckpointPath + "/%s.png" % Name)
        th.save(MainModel.state_dict(), CheckpointPath + "/%s.pth" % Name)
        pd.DataFrame(Scores).to_csv(CheckpointPath + "/%s_Scores.csv" % Name, index=False)

        if BestStateDict is not None:
            print("【Train】早停机制触发，最佳模型来自于第%d个epoch，其R2为%.4f" % (BestEpoch, BestR2Score))
            Name2 = Name + "_ES(%dE%dR)" % (BestEpoch, int(BestR2Score * 1000))
            print("【Train】 将早停模型权重 %s 保存至本地文件..." % Name2)
            th.save(BestStateDict, CheckpointPath + "/%s.pth" % Name2)

