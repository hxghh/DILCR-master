# loss.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class DynamicTempScheduler:
    def __init__(self, tau_init=0.8, tau_final=0.2, total_steps=3000):
        self.tau_init = tau_init
        self.tau_final = tau_final
        self.total_steps = total_steps
        self.step_count = 0

    def step(self):
        self.step_count += 1

    def get_tau(self):
        t = min(self.step_count, self.total_steps)
        cos_out = math.cos(math.pi * t / self.total_steps)
        return self.tau_final + 0.5 * (self.tau_init - self.tau_final) * (1 + cos_out)


class EnhancedInfoNCE(nn.Module):
    def __init__(self, hard_k=5, hard_weight=2.0, cluster_weight=1.0):
        super().__init__()
        self.hard_k = hard_k
        self.hard_weight = hard_weight
        self.cluster_weight = cluster_weight

    def forward(self, z1, z2, tau, cluster_var=None, cluster_assign=None):
        """
        z1, z2: [B, D] 两视图 common 表示
        tau: 温度
        cluster_var: [B, C] 聚类语义表示
        cluster_assign: [B] 聚类标签 (0..C-1)
        """
        B = z1.size(0)
        dev = z1.device
        z1n = F.normalize(z1, dim=1)
        z2n = F.normalize(z2, dim=1)

        # 对比矩阵
        logits_12 = (z1n @ z2n.T) / tau    # [B,B]
        logits_21 = (z2n @ z1n.T) / tau

        labels = torch.arange(B, device=dev)

        # Hard Negative 加权
        if self.hard_k > 0 and self.hard_weight != 1.0:
            for mat in (logits_12, logits_21):
                # 每行选 top-k 负样本
                neg_mask = torch.eye(B, device=dev).bool()
                row_sim = mat.clone()
                row_sim.masked_fill_(neg_mask, -1e9)
                vals, idx = row_sim.topk(self.hard_k, dim=1)
                # 在 logits 上加 log(weight)
                for i in range(B):
                    mat[i, idx[i]] += math.log(self.hard_weight)

        loss = 0.5 * (F.cross_entropy(logits_12, labels) + F.cross_entropy(logits_21, labels))

        # Cluster 对比
        if cluster_var is not None and cluster_assign is not None:
            cv = F.normalize(cluster_var, dim=1)  # [B, C]
            cl_logits = (z1n @ cv.T) / tau        # [B,C]
            loss += self.cluster_weight * F.cross_entropy(cl_logits, cluster_assign.to(dev))

        return loss
