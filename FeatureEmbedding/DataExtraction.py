import pandas as pd

MainDataFrame = pd.read_csv("../Datasets/SFinalDataset_Normal(52805).csv")

EnzymeSequenceDataFrame = pd.DataFrame(MainDataFrame["EnzymeSequence"].unique())
EnzymeSequenceDataFrame.columns = ["EnzymeSequence"]
EnzymeSequenceDataFrame.to_feather("./ESM2/UniqueSequenceAll.feather")
print("共发现%d个不同的蛋白质序列，存储至UniqueSequenceAll.feather" % len(EnzymeSequenceDataFrame))

SubstrateSMILESDataFrame = pd.DataFrame(MainDataFrame["SMILES"].unique())
SubstrateSMILESDataFrame.columns = ["SMILES"]
SubstrateSMILESDataFrame.to_feather("./MolBERT/UniqueSMILESAll.feather")
print("共发现%d个不同的底物SMILES字符串，存储至UniqueSMILESAll.feather" % len(SubstrateSMILESDataFrame))

