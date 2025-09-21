import torch
from torch import nn
import torch.nn.functional as F


# class SeparateLoss(nn.Module):
#     def __init__(self):
#         super(SeparateLoss, self).__init__()
#
#     def forward(self, feature1, feature2):
#         B, C, H, W = feature1.shape
#         feature1_flatten = feature1.reshape(B, C, -1)  # B×C×(HW)
#         feature2_flatten = feature2.reshape(B, C, -1)
#
#         feature1_mean = torch.mean(feature1_flatten, dim=2)  # B×C×1
#         feature2_mean = torch.mean(feature2_flatten, dim=2)  # B×C×1
#
#         frobenius_norm = torch.norm(torch.sum(feature1_mean * feature2_mean, dim=1), p='fro')
#
#         return frobenius_norm

class SeparateLoss(nn.Module):
    def __init__(self):
        super(SeparateLoss, self).__init__()

    def forward(self, feature1, feature2):
        B, C, H, W = feature1.shape

        # 展平为 B×C×(H*W)
        feature1_flatten = feature1.view(B, C, -1)  # B×C×N (N=H*W)
        feature2_flatten = feature2.view(B, C, -1)

        # 归一化每个像素的特征向量（沿通道维度）
        feature1_norm = F.normalize(feature1_flatten, p=2, dim=1)
        feature2_norm = F.normalize(feature2_flatten, p=2, dim=1)

        # 计算逐像素的余弦相似度 -> B×N
        cos_sim = torch.sum(feature1_norm * feature2_norm, dim=1)

        # 最小化余弦相似度的绝对值均值（拉远方向）
        loss = torch.mean(torch.abs(cos_sim))

        return loss


class ModalityDiscriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_modalities):
        super(ModalityDiscriminator, self).__init__()

        self.phi = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.W = nn.Parameter(torch.randn(hidden_dim, num_modalities))  # Weight Matrix - W (Linear Layer without bias) Each column represents one modality
        nn.init.xavier_uniform_(self.W)

    def forward(self, g):
        B, C, H, W = g.shape
        g_flatten = g.reshape(B, C, -1)
        g_mean = torch.mean(g_flatten, dim=2)  # B×C

        g_hidden = self.relu(self.phi(g_mean))  # batch_size -> hidden_dim

        # Normalization
        g_normalized = F.normalize(g_hidden, p=2, dim=1)  # [B×hidden_dim]
        W_normalized = F.normalize(self.W, p=2, dim=0)  # [hidden_dim×M]

        logits = torch.matmul(g_normalized, W_normalized)  # [1×D] × [D×M] -> [1×M]
        return logits, g_normalized, W_normalized


class AdditiveAngularMarginLoss(nn.Module):
    def __init__(self, scale_factor=72.0, margin=0.5):
        """
        初始化 AAM 损失
        :param scale_factor: 缩放因子 α
        :param margin: 边距因子 τ
        """
        super(AdditiveAngularMarginLoss, self).__init__()
        self.scale_factor = scale_factor  # α
        self.margin = margin  # τ

    def forward(self, logits, labels):
        """
        计算加性角度边距损失
        :param logits: 模态判别器的输出 logits (batch_size, num_modalities)
        :param labels: 真实模态标签 (batch_size,)
        :return: 加性角度边距损失值
        """
        # 获取每个样本正确类别的 logits
        theta_z = logits[torch.arange(logits.size(0)), labels]  # (batch_size,)

        # 增加边距 τ
        theta_z_margin = torch.acos(torch.clamp(theta_z, -1 + 1e-7, 1 - 1e-7)) + self.margin  # arccos + margin
        theta_z_margin_cos = torch.cos(torch.clamp(theta_z_margin, 0, torch.tensor(3.141592653589793))) # cos(θ + τ)

        # 构造新的 logits (只对正确类别施加边距)
        logits_with_margin = logits.clone()
        logits_with_margin[torch.arange(logits_with_margin.size(0)), labels] = theta_z_margin_cos

        # 使用缩放因子 α
        logits_with_margin = logits_with_margin * self.scale_factor

        # 计算交叉熵损失
        loss = F.cross_entropy(logits_with_margin, labels)
        return loss


class SpreadOutRegularizer(nn.Module):
    def __init__(self, margin=1.5):
        """
        初始化 Spread-Out Regularizer
        :param margin: 边距因子 ν
        """
        super(SpreadOutRegularizer, self).__init__()
        self.margin = margin

    def forward(self, W):
        """
        计算 Spread-Out Regularizer
        :param W: 权重矩阵 W (hidden_dim, num_modalities)
        :return: Spread-Out Regularizer 损失值
        """
        # 计算权重矩阵的列向量之间的余弦相似度
        # print(W)
        similarity = torch.matmul(W.T, W)  # (num_modalities, num_modalities)
        # print(similarity)
        similarity.fill_diagonal_(0)  # 对角线元素设为 0，因为不需要自己和自己的相似度
        # print(similarity)

        # 计算 Spread-Out Regularizer
        loss = F.relu(self.margin - (1 - similarity)).mean()  # 保证模态参数之间的分离
        return loss


class ModalityDiscriminatorLoss(nn.Module):
    def __init__(self, scale_factor=72.0, margin=0.5, spread_margin=1.5):
        """
        :param scale_factor: AAM Loss 的缩放因子 α
        :param margin: AAM Loss 的边距因子 τ
        :param spread_margin: Spread-Out Regularizer 的边距因子 ν
        """
        super(ModalityDiscriminatorLoss, self).__init__()
        self.aam_loss = AdditiveAngularMarginLoss(scale_factor, margin)
        self.spread_loss = SpreadOutRegularizer(spread_margin)

    def forward(self, logits_a, logits_e, labels, W):
        """
        计算模态判别器的总损失
        :param logits_a: Altruistic Encoder 的 logits
        :param logits_e: Egocentric Encoder 的 logits
        :param labels: 真实模态标签
        :param W: 模态判别器的权重矩阵
        :return: 总损失值
        """
        # 计算 Altruistic Encoder 的 AAM Loss
        loss_a = self.aam_loss(logits_a, labels)

        # 计算 Egocentric Encoder 的 AAM Loss
        loss_e = self.aam_loss(logits_e, labels)

        # 计算 Spread-Out Regularizer
        loss_sp = self.spread_loss(W)

        return loss_sp, loss_a, loss_e