import numpy as np
import torch
from tqdm import tqdm


def knn_retrieval_max(features, k=5):
    """
    批量查找每张图像的 top-k 最相似图像
    Args:
        features: 所有图像特征 [B, 1369, 1024]
        k: 要返回的相似图像数量
    Returns:
        indices: 最相似图像的索引 [B, k]
        similarities: 对应的相似度得分 [B, k]
    """
    # 1. 特征空间聚合 + L2 归一化
    #global_features_norm = features
    global_features_norm = torch.nn.functional.normalize(features, p=2, dim=-1)  # [100, 1024]
    # 步骤3：批量计算相似度矩阵
    sim_matrix = torch.mm(global_features_norm, global_features_norm.T)  # [100, 100]

    # 3. 排除自身（将对角线设为极小值）
    mask = torch.eye(features.size(0), device=features.device, dtype=torch.bool)
    sim_matrix.masked_fill_(mask, -10.0)  # 使用负极大值确保被忽略

    # 4. Top-k 相似检索
    topk_sims, indices = torch.topk(sim_matrix, k=k, dim=1, sorted=True)

    return indices, topk_sims

def compute_scores_fast(Z, indices, i, device):
    # speed fast but space large
    # compute anomaly scores
    # DNNFSM
    image_num, patch_num, c = Z.shape
    patch2image = torch.tensor([]).to(device)
    indice = indices[i]
    Z_ref = Z[indice]
    patch2image = torch.cdist(Z[i:i + 1], Z_ref.reshape(-1, c)).reshape(patch_num, -1, patch_num)
    patch2image = torch.min(patch2image, -1)[0]  # [1369,82]
    s = torch.mean(patch2image, dim=1)
    return s

def DNNFSM(Z, alpha, device):
    anomaly_scores_matrix = torch.tensor([]).double().to(device)
    global_features_avg = Z.mean(dim=1)  # [N, 1024] 平均池化
    global_features_max = Z.max(dim=1)[0]  # [N, 1024] 最大池化
    K = int(alpha * (Z.shape[0]))
    indices1, _ = knn_retrieval_max(global_features_max, K)
    indices2, _ = knn_retrieval_max(global_features_avg, K)
    for i in tqdm(range(Z.shape[0])):
        # for i in range(Z.shape[0]):
        anomaly_scores_i1 = compute_scores_fast(Z,indices1, i, device)#.unsqueeze(0)
        anomaly_scores_i2 = compute_scores_fast(Z, indices2, i, device)
        anomaly_scores_i = (anomaly_scores_i1 * anomaly_scores_i2).unsqueeze(0)
        anomaly_scores_matrix = torch.cat((anomaly_scores_matrix, anomaly_scores_i.double()), dim=0)  # (N, B)
    return anomaly_scores_matrix
