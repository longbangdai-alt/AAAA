import torch
from torch import nn
import torch.nn.functional as F


def BER(y_actual, y_hat):
    y_hat = y_hat.ge(128).float()
    y_actual = y_actual.ge(128).float()

    y_actual = y_actual.squeeze(1)
    y_hat = y_hat.squeeze(1)

    pred_p = y_hat.eq(1).float()
    pred_n = y_hat.eq(0).float()
    # TP
    pred_p_1 = pred_p * 2 - 1  # 正例为1   其余为-1
    tp_mat = torch.eq(pred_p_1, y_actual)  # 只统计了都为1（预测的正例   gt的正例）
    TP = float(tp_mat.sum())
    # FN
    pred_n_1 = pred_n * 2 - 1  # 反例为1   其余为-1
    fn_mat = torch.eq(pred_n_1, y_actual)  # 只统计了都为1（预测的反例   gt的正例）
    FN = float(fn_mat.sum())
    # FP
    pred_n_0 = pred_n * (-1)  # 正例为0  反例为-1
    fp_mat = torch.eq(pred_n_0, y_actual)  # 只统计了都为0（预测的正例   gt的反例）
    FP = float(fp_mat.sum())
    # TN
    pred_p_0 = pred_p * (-1)
    tn_mat = torch.eq(pred_p_0, y_actual)  # 只统计了都为0（预测的反例   gt的反例）
    TN = float(tn_mat.sum())

    BER = 1 - 0.5 * (TP / (TP + FN) + TN / (TN + FP))

    return BER


class kl_loss(nn.Module):
    """
    basic KD loss function based on "Distilling the Knowledge in a Neural Network"
    https://arxiv.org/abs/1503.02531
    :param input_logits: student score map
    :param target_logits: teacher score map
    :param T:  for softmax
    :return: loss value
    """

    def __init__(self, softmax_t):
        super(kl_loss, self).__init__()
        self.softmax_t = softmax_t

    def forward(self, input_logits, target_logits, mask=None):
        T = self.softmax_t
        assert input_logits.size() == target_logits.size()
        input_softmax = F.log_softmax(input_logits / T, dim=1)
        target_softmax = F.softmax(target_logits / T, dim=1)
        if mask is None:
            klloss = F.kl_div(input_softmax, target_softmax, reduction='batchmean')

            return klloss
        else:
            klloss = (F.kl_div(input_softmax, target_softmax, reduction='none')).mean((1, 2, 3)) * mask
            return klloss.mean()


class BCE_ignore(nn.Module):
    # 2024-4-8
    def forward(self, input_logits, target_logits):

        target_logits[target_logits >= 0.80] = 1
        target_logits[target_logits < 0.80] = 255

        b, c, h, w = input_logits.size()
        bce = torch.nn.BCELoss().cuda()

        valid_mask = torch.where(target_logits != 255)
        input_logits = input_logits[valid_mask[0], :, valid_mask[2], valid_mask[3]]
        input_logits = input_logits.permute(1, 0)
        target_logits = target_logits[valid_mask].unsqueeze(0)
        valid_size = target_logits.size()[1]
        if valid_size == 0:
            loss = torch.zeros(1).cuda()
        else:
            loss = bce(input_logits, target_logits)

        return loss


class kl_loss(nn.Module):
    """
    basic KD loss function based on "Distilling the Knowledge in a Neural Network"
    https://arxiv.org/abs/1503.02531
    :param input_logits: student score map
    :param target_logits: teacher score map
    :param T:  for softmax
    :return: loss value
    """

    def __init__(self, softmax_t):
        super(kl_loss, self).__init__()
        self.softmax_t = softmax_t

    def forward(self, input_logits, target_logits, mask=None):
        T = self.softmax_t
        assert input_logits.size() == target_logits.size()
        input_softmax = F.log_softmax(input_logits / T, dim=1)
        target_softmax = F.softmax(target_logits / T, dim=1)
        if mask is None:
            klloss = F.kl_div(input_softmax, target_softmax, reduction='batchmean')

            return klloss
        else:
            klloss = (F.kl_div(input_softmax, target_softmax, reduction='none')).mean((1, 2, 3)) * mask
            return klloss.mean()
