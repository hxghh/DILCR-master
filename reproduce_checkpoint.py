# -*- coding: utf-8 -*-
"""
用训练时保存的“最优生存分析”检查点回溯/复现 KIRC 聚类结果。

两个检查点（都是 torch.save(model.state_dict()) 的 PyTorch 权重，
尽管扩展名是 .pdparams，但内容不是 PaddlePaddle）：

1. kirc_max_log.pdparams
   -> 预训练 VAE 阶段，log-rank 检验的 -log10(p) 达到历史最大时保存的权重。
      复现方式：对 latent_dist['cluster_var'] 做 KMeans 得到标签（对应 DILCR-NI）。

2. kirc_max_label_log.pdparams
   -> IDEC 聚类微调阶段，-log10(p) 达到历史最大时保存的权重。
      复现方式：用 latent_dist['q'].argmax(1) 得到软聚类标签（对应 DILCR-ALL）。

注意：
- 必须在有原始数据的环境运行（data/kirc/{exp,methy,mirna,survival} 与 data/clinical/kirc）。
- 模型结构/超参数必须与训练时完全一致（见下方 build_model）。
- 用与训练相同的随机种子 seed=123456 和相同的数据预处理方式 'mean'。
"""

import torch
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

import utils
import load_data
from modelfinal import DILCR

# ===== 训练时相同的路径与环境 =====
DATASET_PATH = "/home/zhangchunlong/hxg/DILCR-master2/"
CKPT_DIR = DATASET_PATH + "result/kirc_result/1-13/"
cancer_type = "kirc"
seed = 123456
device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

# ===== 1. 载入与训练完全相同的数据（'mean' 预处理）=====
exp, methy, mirna, survival = load_data.load_TCGA(DATASET_PATH + "data/", cancer_type, "mean")
exp_df = torch.tensor(exp.values.T, dtype=torch.float32).to(device)
methy_df = torch.tensor(methy.values.T, dtype=torch.float32).to(device)
mirna_df = torch.tensor(mirna.values.T, dtype=torch.float32).to(device)
full_data = [utils.p_normalize(exp_df), utils.p_normalize(methy_df), utils.p_normalize(mirna_df)]

# 输入维度 = 每个组学视图的特征数
in_dim = [exp.shape[1], methy.shape[1], mirna.shape[1]]
common_dim = 128


def build_model():
    """与 getClinical.py 中 kirc 完全一致的模型结构。"""
    return DILCR(
        in_dim=in_dim,
        encoder_dim=[1024],
        feature_dim=512,
        common_dim=common_dim,
        mu_logvar_dim=10,
        cluster_var_dim=3 * common_dim,   # 384
        up_and_down_dim=512,
        cluster_num=4,                     # kirc 的 cluster_num
        peculiar_dim=128,
        view_num=3,
        device=device,
    ).to(device)


# ===== 2. 复现预训练最优结果（DILCR-NI）=====
model = build_model()
model.load_state_dict(torch.load(CKPT_DIR + "kirc_max_log.pdparams", map_location=device))
model.eval()
with torch.no_grad():
    _, latent_dist = model(full_data)
    cluster_var = latent_dist["cluster_var"].cpu().numpy()

# 与 getClinical.py 中 kirc 分支完全一致：n_init=50, k-means++
kmeans = KMeans(n_clusters=4, n_init=50, random_state=seed, init="k-means++")
pred_ni = kmeans.fit_predict(cluster_var)

# ===== 3. 复现 IDEC 最优结果（DILCR-ALL）=====
model2 = build_model()
model2.load_state_dict(torch.load(CKPT_DIR + "kirc_max_label_log.pdparams", map_location=device))
model2.eval()
with torch.no_grad():
    _, latent_dist2 = model2(full_data)
    q = latent_dist2["q"].cpu().numpy()
pred_all = q.argmax(1)

# ===== 4. 生存分析评估 =====
surv_ni = survival.copy()
surv_ni["label"] = np.array(pred_ni)
res_ni = utils.log_rank(surv_ni)

surv_all = survival.copy()
surv_all["label"] = np.array(pred_all)
res_all = utils.log_rank(surv_all)

print("DILCR-NI   (kirc_max_log.pdparams)       log10p = {:.2f}   p = {:.3e}".format(
    res_ni["log10p"], res_ni["p"]))
print("DILCR-ALL  (kirc_max_label_log.pdparams)  log10p = {:.2f}   p = {:.3e}".format(
    res_all["log10p"], res_all["p"]))

# ===== 5. 保存标签，便于和训练时的 CSV 对照 =====
sample_ids = exp.columns  # load_data 返回的 exp 列名即样本 ID
pd.DataFrame({"Sample_ID": sample_ids, "Cluster_Label": pred_ni}).to_csv(
    "kirc_max_log_pred_ni.csv", index=False)
pd.DataFrame({"Sample_ID": sample_ids, "IDEC_Cluster_Label": pred_all}).to_csv(
    "kirc_max_label_log_pred_all.csv", index=False)

# ===== 6. （可选）临床富集分析 =====
clinical_ni = utils.get_clinical(DATASET_PATH + "data/clinical", surv_ni, cancer_type)
cnt_ni = utils.clinical_enrichement(clinical_ni["label"], clinical_ni)
clinical_all = utils.get_clinical(DATASET_PATH + "data/clinical", surv_all, cancer_type)
cnt_all = utils.clinical_enrichement(clinical_all["label"], clinical_all)
print("clinical enrichment  cnt_NI = {}   cnt_ALL = {}".format(cnt_ni, cnt_all))
