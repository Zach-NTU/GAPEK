import os
import time
import pandas as pd
from tqdm import tqdm as tm

import esm
import torch as th

import sys


def fprint(text, prefix="【子程序-ESM2Utils】"):
    print(prefix, text)


if __name__ == "__main__":
    fprint("开始处理酶蛋白序列...")

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    TorchRootPath = r"E:\ZachWorKSpace\PyCharmIDE\酶动力学参数预测Main\FeatureEmbedding\ESM2"
    os.environ['TORCH_HOME'] = TorchRootPath
    if os.path.exists(TorchRootPath + r"\hub\checkpoints\esm2_t33_650M_UR50D.pt"):
        fprint("检测到根目录下存在的的ESM2_T33模型......")
    else:
        fprint("未检测到下载的ESM2_T33模型！")
        time.sleep(3)
        exit(0)
    ESM2Model, AlphaBet = esm.pretrained.esm2_t33_650M_UR50D()
    ESM2Model = ESM2Model.to("cuda")
    BatchConverter = AlphaBet.get_batch_converter()
    ESM2Model.eval()
    fprint("成功读取ESM2模型......")

    fprint("读取酶蛋白序列...")
    UniqueSequenceAll = pd.read_feather(input_path)
    SequenceLensAll = UniqueSequenceAll["EnzymeSequence"].apply(len)
    fprint(UniqueSequenceAll.head(3))
    fprint("最长的序列长度为%d" % max(SequenceLensAll))
    ZippedInputs = zip(UniqueSequenceAll.index, UniqueSequenceAll["EnzymeSequence"])

    Embeddings = list()
    ProgressBar = tm(enumerate(ZippedInputs), total=len(UniqueSequenceAll))
    for i, current_input in ProgressBar:
        Index, SourceSequence, Token = BatchConverter([current_input])
        with th.no_grad():
            ESM2Output = ESM2Model(Token.to("cuda"), repr_layers=[33], return_contacts=False)
        Embeddings.append(ESM2Output["representations"][33][0, 1:(SequenceLensAll[i]+1)].mean(0).tolist())
        ProgressBar.set_description("【子程序-ESM2】正在提取酶蛋白Embedding: ")

    fprint("将结果输出至临时文件...")
    EmbeddingsDataFrame = pd.DataFrame(Embeddings)
    EmbeddingsDataFrame.to_csv(output_path, index_label="index")
    fprint("处理结束！")

