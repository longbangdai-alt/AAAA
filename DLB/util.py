import os
import shutil

import cv2
import numpy as np
from PIL import Image
import torch
from torch.autograd import Variable
from torchvision import transforms
import joint_transforms

size = 256

torch.cuda.set_device(0)
transform = transforms.Compose([
    transforms.Resize((size, size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
joint_transform = joint_transforms.Compose([
    joint_transforms.RandomHorizontallyFlip(),
    joint_transforms.Resize((size, size))
])
val_joint_transform = joint_transforms.Compose([
    joint_transforms.Resize((size, size))
])
img_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
target_transform = transforms.ToTensor()
to_pil = transforms.ToPILImage()


def BER(y_actual, y_hat):
    y_hat = y_hat.ge(128).float()
    y_actual = y_actual.ge(128).float()

    y_actual = y_actual.squeeze(1)
    y_hat = y_hat.squeeze(1)

    pred_p = y_hat.eq(1).float()
    pred_n = y_hat.eq(0).float()

    # TP
    pred_p_1 = pred_p * 2 - 1
    tp_mat = torch.eq(pred_p_1, y_actual)
    TP = float(tp_mat.sum())
    # FN
    pred_n_1 = pred_n * 2 - 1
    fn_mat = torch.eq(pred_n_1, y_actual)
    FN = float(fn_mat.sum())
    # FP
    pred_n_0 = pred_n * (-1)
    fp_mat = torch.eq(pred_n_0, y_actual)
    FP = float(fp_mat.sum())
    # TN
    pred_p_0 = pred_p * (-1)
    tn_mat = torch.eq(pred_p_0, y_actual)
    TN = float(tn_mat.sum())

    BER = 1 - 0.5 * (TP / (TP + FN) + TN / (TN + FP))

    return BER


def cal_ber(tn, tp, fn, fp):
    return 0.5*(fp/(tn+fp) + fn/(fn+tp))


def cal_acc(tn, tp, fn, fp):
    return (tp + tn) / (tp + tn + fp + fn)


def get_binary_classification_metrics(pred, gt, threshold=None):
    if threshold is not None:
        gt = (gt > threshold)
        pred = (pred > threshold)
    TP = np.logical_and(gt, pred).sum()
    TN = np.logical_and(np.logical_not(gt), np.logical_not(pred)).sum()
    FN = np.logical_and(gt, np.logical_not(pred)).sum()
    FP = np.logical_and(np.logical_not(gt), pred).sum()
    BER = cal_ber(TN, TP, FN, FP)
    ACC = cal_acc(TN, TP, FN, FP)

    return TP, TN, FP, FN, BER, ACC


def evaluate_pairs(res_root, gt_root):
    img_names = os.listdir(res_root)
    gt_names = os.listdir(gt_root)
    TPs = []
    TNs = []
    FPs = []
    FNs = []
    # BERs = []
    # ACCs = []
    for index in range(len(img_names)):
        # print('-'*10, img_names[index], gt_names[index])
        im_path = os.path.join(res_root, img_names[index])
        gt_path = os.path.join(gt_root, gt_names[index])
        pred = cv2.imread(im_path)
        gt = cv2.imread(gt_path)
        TP, TN, FP, FN, BER, ACC = get_binary_classification_metrics(pred, gt, 125)
        TPs.append(TP)
        TNs.append(TN)
        FPs.append(FP)
        FNs.append(FN)
        # BERs.append(BER)
        # ACCs.append(ACC)

        pos_err = (1 - np.mean(TPs) / (np.mean(TPs) + np.mean(FNs))) * 100
        neg_err = (1 - np.mean(TNs) / (np.mean(TNs) + np.mean(FPs))) * 100
        BER_all = (pos_err + neg_err) / 2
        ACC_all = (np.mean(TPs) + np.mean(TNs)) / (np.mean(TPs) + np.mean(TNs) + np.mean(FPs) + np.mean(FNs))

        # BER_avg = np.mean(BERs) * 100
        # ACC_avg = np.mean(ACCs) * 100

    # return BER_avg, ACC_avg
    return BER_all, ACC_all


def test_once(net, test_path_list, method):

    # TempPath
    validation_pred_path = './temp/valid_res'
    validation_gt_path = './temp/valid_gt'
    if os.path.exists(validation_pred_path):
        shutil.rmtree(validation_pred_path)
    os.mkdir(validation_pred_path)
    if os.path.exists(validation_gt_path):
        shutil.rmtree(validation_gt_path)
    os.mkdir(validation_gt_path)

    for i in range(len(test_path_list)):

        img = Image.open(test_path_list[i])
        label_path = test_path_list[i].replace('image', 'label').replace('jpg', 'png')
        label = cv2.imread(label_path)

        W = img.size[0]
        H = img.size[1]
        img = Variable(transform(img).unsqueeze(0)).cuda()

        if method == 'SDCMNet':
            out, _ = net(img)
            out = torch.sigmoid(out)

        if method == 'ECANet':
            out = net(img)

        if method == 'BDRAR':
            out = net(img)

        if method == 'FDRNet':
            out = net(img)['logit']
            out = torch.sigmoid(out)

        if method == 'SDDNet':
            ans = net(img)
            out = ans['logit']
            out = torch.sigmoid(out)

        if method == 'DSC':
            _, _, _, _, _, _, out = net(img)
            out = torch.sigmoid(out)

        # post process
        out = out.mul(255).byte()
        out = out.cpu().numpy().squeeze(0).transpose((1, 2, 0))
        out = cv2.resize(out, (W, H))
        out[out > 127] = 255
        out[out <= 127] = 0

        cv2.imwrite(os.path.join(validation_pred_path, os.path.basename(test_path_list[i])[:-4:]) + '.png', out)
        cv2.imwrite(os.path.join(validation_gt_path, os.path.basename(test_path_list[i])[:-4:]) + '.png', label)

        new_ber, new_acc = evaluate_pairs(validation_pred_path, validation_gt_path)

    return new_ber


def cross_valid(clients_list, valid_path_list, method):

    BER_3 = []

    # Test each Client Model
    for i in range(3):
        net = clients_list[i]
        net.eval()
        net.train(False)

        BER_3.append(test_once(net, valid_path_list, method))

    # Reset Mode to Train
    for i in range(3):
        clients_list[i].train()

    print('ber result: {}'.format(BER_3))

    return BER_3



