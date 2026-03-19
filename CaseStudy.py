import re
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from End2EndPredict import predict


def mutation(wt_seq, mutation_str):
    if pd.isna(mutation_str) or mutation_str.strip() == '':
        return wt_seq

    seq_list = list(wt_seq)
    mutations = mutation_str.split('/')

    for mut in mutations:

        mut = mut.strip()

        pattern = r'^([A-Z])(\d+)([A-Z])$'
        match = re.match(pattern, mut)
        if not match:
            print(f"### 无法解析的突变格式：'{mut}'，已跳过")
            continue

        orig_aa = match.group(1)
        new_aa = match.group(3)
        pos = int(match.group(2)) - 1

        if pos < 0 or pos >= len(seq_list):
            print(f"### 突变 {mut}，突变位置 {pos + 1} 超出序列长度 {len(seq_list)}，已跳过")
            continue

        if seq_list[pos] != orig_aa:
            print(f"### 突变 {mut}，野生型序列在突变位置 {pos + 1} 的原始氨基酸应为{orig_aa}，实际为 {seq_list[pos]}，已跳过")
            continue

        seq_list[pos] = new_aa

    return ''.join(seq_list)


Dataset = pd.read_excel("./Datasets/EST30seq_and_substrate_smiles.xlsx")
Dataset.rename(columns={"sequences": "EnzymeSequence"}, inplace=True)
Dataset.loc[1:, "EnzymeSequence"] = Dataset.iloc[1:]["Mutations"].apply(
    lambda x: mutation(Dataset["EnzymeSequence"].iloc[0], x))
Dataset["SMILES"] = Dataset["SMILES"].iloc[0]
Dataset["kcat_log10"] = Dataset["kcat"].apply(np.log10)
Dataset.to_csv("./Datasets/EST30seq_and_substrate_smiles.csv")
print("序列突变完成，首行如下：")
print(Dataset.iloc[1])

results = predict(enzyme_sequences=Dataset["EnzymeSequence"],
                  substrate_sequences=Dataset["SMILES"],
                  model_name="both",
                  targets=["kcat"])
results = pd.concat([Dataset, results], axis=1)
print("GAPEK模型预测结果如下：")
print(results)
results.to_csv(r".\ModelCheckPoints\Experiments\CaseStudy\CaseStudy_GAPEK&GAPEK+.csv")


fig, ax = plt.subplots(figsize=(8, 6))

results.plot(x="log_kcat", y="log_kcat", xlim=(0, 2), ylim=(0, 2),
             kind="scatter", ax=ax, color='red', label='y=x参考线')
results.plot(x="log_kcat", y=["GAPEKPlus_kcat_log10", "GAPEK_kcat_log10"],
             xlim=(0, 2), ylim=(0, 2), ax=ax)

ax.set_xlim(0, 2)
ax.set_ylim(0, 2)
plt.show()

