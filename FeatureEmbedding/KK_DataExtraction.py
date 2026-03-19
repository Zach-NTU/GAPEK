import pandas as pd


SourceDatasetFileNames = ["SFinalDataset_Km_Normal(54765).csv", "SFinalDataset_Ki_Normal(11868).csv"]

for SourceDatasetFileName in SourceDatasetFileNames:
    if "Km" in SourceDatasetFileName:
        TargetType = "Km"
    elif "Ki" in SourceDatasetFileName:
        TargetType = "Ki"
    else:
        raise KeyError("无法识别当前处理的酶动力学参数类型！")
    print("正在处理的酶动力学参数为：%s" % TargetType)

    MainDataFrame = pd.read_csv("../Datasets/%s" % SourceDatasetFileName)

    EnzymeSequenceDataFrame = pd.DataFrame(MainDataFrame["EnzymeSequence"].unique())
    EnzymeSequenceDataFrame.columns = ["EnzymeSequence"]
    EnzymeSequenceDataFrame.to_feather("./ESM2/UniqueSequenceAll_%s.feather" % TargetType)
    print("共发现%d个不同的蛋白质序列，存储至UniqueSequenceAll_%s.feather" % (len(EnzymeSequenceDataFrame), TargetType))

    SubstrateSMILESDataFrame = pd.DataFrame(MainDataFrame["SMILES"].unique())
    SubstrateSMILESDataFrame.columns = ["SMILES"]
    SubstrateSMILESDataFrame.to_feather("./MoleBERT/UniqueSMILESAll_%s.feather" % TargetType)
    print("共发现%d个不同的底物SMILES字符串，存储至UniqueSMILESAll_%s.feather" % (len(SubstrateSMILESDataFrame), TargetType))
