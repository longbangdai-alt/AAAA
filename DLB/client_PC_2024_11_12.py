import copy
import os

import cv2
import torch
from PIL import Image
from torch import nn
from torch.autograd import Variable

from util import evaluate_pairs
from utils import get_model
from dataset import get_dataloader
from image_transforms import test_transform

from networks.SDDNet.networks.loss import BBCEWithLogitLoss, DiceLoss, EdgeLoss, OrthoLoss, DiffLoss, StyleLoss, DiffLoss_2, ZeroLoss

from networks.DSC.utils import MyWcploss

bce = torch.nn.BCELoss().cuda()
bce_logits = torch.nn.BCEWithLogitsLoss().cuda()


class Client:
    def __init__(self, args, client_name):
        self.args = args
        self.client_name = client_name
        self.best = 100
        self.best2 = 100
        self.bestp = 100
        self.bestp2 = 100
        self.bests = 100
        self.bests2 = 100
        self.client_neme = client_name
        self.model_private = get_model(self.args)
        self.model_shared = copy.deepcopy(self.model_private)
        self.data_loader_private = get_dataloader(self.args, dataset_name=self.client_name)
        self.data_loader_shared = get_dataloader(self.args, dataset_name=self.client_name)
        # self.data_loader_shared = get_dataloader(self.args, dataset_name=self.client_name + 'p')
        self.optimizer_private = torch.optim.Adamax([{'params': self.model_private.parameters()}], lr=self.args.lr)
        self.optimizer_shared = torch.optim.Adamax([{'params': self.model_shared.parameters()}], lr=self.args.lr)

    def dl_reshuffle(self):
        self.data_loader_shared = get_dataloader(self.args, dataset_name=self.client_name)

    def train_batch(self, inputs, labels, is_private=True):
        if self.args.method == 'SDDNet':
            bbce = BBCEWithLogitLoss().cuda()
            loss_l1 = nn.L1Loss().cuda()
            loss_ortho = OrthoLoss().cuda()
            loss_diff = DiffLoss_2().cuda()
            loss_cos = nn.CosineEmbeddingLoss().cuda()

            if is_private:
                logits_shadimg, logits_shadmask, logits_noshad, f_low_shad, f_high_shad, f_low_noshad, f_high_noshad, f_low_feat, f_high_feat, m, s, n, features_1, features_2 = self.model_private(inputs)
            else:
                logits_shadimg, logits_shadmask, logits_noshad, f_low_shad, f_high_shad, f_low_noshad, f_high_noshad, f_low_feat, f_high_feat, m, s, n, features_1, features_2 = self.model_shared(inputs)

            loss1 = loss_l1(logits_shadimg, inputs)
            loss2 = bbce(logits_shadmask, labels)
            loss3 = loss_diff(inputs, logits_noshad, labels, logits_shadmask)
            loss5 = loss_cos(f_low_shad, f_low_feat, torch.ones([f_low_shad.size()[0]]).cuda())
            loss6 = loss_cos(f_high_shad, f_high_feat, torch.ones([f_low_shad.size()[0]]).cuda())
            loss7 = loss_ortho(f_low_noshad, f_low_shad)
            loss8 = loss_ortho(f_high_noshad, f_high_shad)
            loss_mask = loss2
            loss_shadimg = 0.2 * loss1
            loss_noshad = 0.2 * loss3
            loss_filter = 0.2 * (0.5 * loss5 + 0.5 * loss6 + 0.01 * loss7 + 0.01 * loss8)  #
            loss = loss_mask + loss_shadimg + loss_noshad + loss_filter

        if self.args.method == 'SDCMNet':
            bbce = BBCEWithLogitLoss().cuda()
            if is_private:
                out, out_ns, [features_1, features_2] = self.model_private(inputs)
            else:
                out, out_ns, [features_1, features_2] = self.model_shared(inputs)

            loss = bbce(out, labels)

        if self.args.method == 'BDRAR':
            if is_private:
                fuse_predict, predict1_h2l, predict2_h2l, predict3_h2l, predict4_h2l, predict1_l2h, predict2_l2h, predict3_l2h, predict4_l2h, [features_1, features_2] = self.model_private(inputs)
            else:
                fuse_predict, predict1_h2l, predict2_h2l, predict3_h2l, predict4_h2l, predict1_l2h, predict2_l2h, predict3_l2h, predict4_l2h, [features_1, features_2] = self.model_shared(inputs)

            loss_fuse = bce_logits(fuse_predict, labels)
            loss1_h2l = bce_logits(predict1_h2l, labels)
            loss2_h2l = bce_logits(predict2_h2l, labels)
            loss3_h2l = bce_logits(predict3_h2l, labels)
            loss4_h2l = bce_logits(predict4_h2l, labels)
            loss1_l2h = bce_logits(predict1_l2h, labels)
            loss2_l2h = bce_logits(predict2_l2h, labels)
            loss3_l2h = bce_logits(predict3_l2h, labels)
            loss4_l2h = bce_logits(predict4_l2h, labels)

            loss = loss_fuse + loss1_h2l + loss2_h2l + loss3_h2l + loss4_h2l + loss1_l2h + loss2_l2h + loss3_l2h + loss4_l2h

        if self.args.method == 'DSC':
            myloss = MyWcploss().cuda()

            if is_private:
                predicts = self.model_private(inputs)
                predict_4, predict_3, predict_2, predict_1, predict_0, predict_g, predict_f, [features_1, features_2] = predicts
            else:
                predicts = self.model_shared(inputs)
                predict_4, predict_3, predict_2, predict_1, predict_0, predict_g, predict_f, [features_1, features_2] = predicts

            loss_4 = myloss(predict_4, labels)
            loss_3 = myloss(predict_3, labels)
            loss_2 = myloss(predict_2, labels)
            loss_1 = myloss(predict_1, labels)
            loss_0 = myloss(predict_0, labels)
            loss_g = myloss(predict_g, labels)
            loss_f = myloss(predict_f, labels)

            loss = loss_4 + loss_3 + loss_2 + loss_1 + loss_0 + loss_g + loss_f

        if self.args.method == 'SwinShadow':
            # myloss = MyWcploss().cuda()
            bbce = BBCEWithLogitLoss().cuda()

            if is_private:
                attn, shad4, shad3, shad2, shad1, shadlf, fuse_pred, [features_1, features_2] = self.model_private(inputs)
            else:
                attn, shad4, shad3, shad2, shad1, shadlf, fuse_pred, [features_1, features_2] = self.model_shared(inputs)

            lossa = bbce(attn, labels)
            loss4 = bbce(shad4, labels)
            loss3 = bbce(shad3, labels)
            loss2 = bbce(shad2, labels)
            loss1 = bbce(shad1, labels)
            lossf = bbce(shadlf, labels)
            lossp = bbce(fuse_pred, labels)

            loss = lossa + loss4 + loss3 + loss2 + loss1 + lossf + lossp

        return loss, features_1, features_2


    def retrieve_grad(self):
        grad, shape, has_grad = [], [], []
        for group in self.optimizer_shared.param_groups:  # only 1 group
            for p in group['params']:
                if p.grad is None:
                    shape.append(p.shape)
                    grad.append(torch.zeros_like(p).to(p.device))
                    has_grad.append(torch.zeros_like(p).to(p.device))
                    continue
                shape.append(p.grad.shape)
                grad.append(p.grad.clone())
                has_grad.append(torch.ones_like(p).to(p.device))

        return grad, shape, has_grad

    def test(self, epoch, test_name=None):
        self.model_private.eval()
        self.model_shared.eval()
        # local test
        if test_name is None:
            test_name = self.client_name
        test_image_names = os.listdir('./dataset/test/test{}/image'.format(test_name))
        test_labels_names = os.listdir('./dataset/test/test{}/label'.format(test_name))
        test_images = [os.path.join('./dataset/test/test{}/image'.format(test_name), name) for name in test_image_names]
        test_labels = [os.path.join('./dataset/test/test{}/label'.format(test_name), name) for name in test_labels_names]

        # Predict
        for i in range(len(test_images)):
            img = Image.open(test_images[i])
            label = cv2.imread(test_labels[i])
            W, H = img.size
            img = Variable(test_transform(img).unsqueeze(0)).cuda()

            if self.args.method == 'UNet':
                out_private, _ = self.model_private(img)
                out_shared, _ = self.model_shared(img)
                out = (out_private + out_shared) / 2
                out = torch.sigmoid(out)
            elif self.args.method == 'SDCMNet':
                out_private, _, _ = self.model_private(img)
                out_shared, _, _ = self.model_shared(img)
                out = (out_private + out_shared) / 2
                out = torch.sigmoid(out)
            if self.args.method == 'SDDNet':
                out_private = self.model_private(img)['logit']
                out_shared = self.model_shared(img)['logit']
                out = (out_private + out_shared) / 2
                out = torch.sigmoid(out)
            if self.args.method == 'BDRAR':
                out_private, _  = self.model_private(img)
                out_shared, _ = self.model_shared(img)
                out = (out_private + out_shared) / 2
                out = torch.sigmoid(out)
            if self.args.method == 'DSC':
                _, _, _, _, _, _, out_private, _ = self.model_private(img)
                _, _, _, _, _, _, out_shared, _ = self.model_shared(img)
                out = (out_private + out_shared) / 2
                out = torch.sigmoid(out)
            if self.args.method == 'SwinShadow':
                _, _, _, _, _, _, out_private, _ = self.model_private(img)
                _, _, _, _, _, _, out_shared, _ = self.model_shared(img)
                out = (out_private + out_shared) / 2
                out = torch.sigmoid(out)

            # post process
            out = out.mul(255).byte()
            out = out.cpu().numpy().squeeze(0).transpose((1, 2, 0))
            out = cv2.resize(out, (W, H))
            out[out > 127] = 255
            out[out <= 127] = 0
            cv2.imwrite(test_labels[i].replace('label', 'temp'), out)

        # Evaluate
        test_BER, _ = evaluate_pairs('./dataset/test/test{}/temp'.format(test_name), './dataset/test/test{}/label'.format(test_name))
        print('Client {} - Test {} | Length {} | BER {}'.format(self.client_name, test_name, len(test_images), test_BER))

        if test_name in ['ISTD', 'SBU', 'CUHK']:
            if test_BER < self.best:
                torch.save(self.model_private.state_dict(), self.args.exp_path + '/Ensemble_private_{}_Test_{}_Epoch_{}_BER_{:.2f}.PTH'.format(self.client_name, test_name, epoch, test_BER))
                torch.save(self.model_shared.state_dict(), self.args.exp_path + '/Ensemble_shared_{}_Test_{}_Epoch_{}_BER_{:.2f}.PTH'.format(self.client_name, test_name, epoch, test_BER))
                self.best = test_BER
        elif test_name == 'UCF':
            if test_BER < self.best2:
                torch.save(self.model_private.state_dict(), self.args.exp_path + '/Ensemble_private_{}_Test_{}_Epoch_{}_BER_{:.2f}.PTH'.format(self.client_name, test_name, epoch, test_BER))
                torch.save(self.model_shared.state_dict(), self.args.exp_path + '/Ensemble_shared_{}_Test_{}_Epoch_{}_BER_{:.2f}.PTH'.format(self.client_name, test_name, epoch, test_BER))
                self.best2 = test_BER

        return test_BER

    def test_private(self, epoch, test_name=None):
        self.model_private.eval()
        # local test
        if test_name is None:
            test_name = self.client_name
        test_image_names = os.listdir('./dataset/test/test{}/image'.format(test_name))
        test_labels_names = os.listdir('./dataset/test/test{}/label'.format(test_name))
        test_images = [os.path.join('./dataset/test/test{}/image'.format(test_name), name) for name in test_image_names]
        test_labels = [os.path.join('./dataset/test/test{}/label'.format(test_name), name) for name in test_labels_names]

        # Predict
        for i in range(len(test_images)):
            img = Image.open(test_images[i])
            label = cv2.imread(test_labels[i])
            W, H = img.size
            img = Variable(test_transform(img).unsqueeze(0)).cuda()

            if self.args.method == 'UNet':
                out = self.model_private(img)
                out = torch.sigmoid(out)
            elif self.args.method == 'SDCMNet':
                out, _, _ = self.model_private(img)
                out = torch.sigmoid(out)
            if self.args.method == 'SDDNet':
                out = self.model_private(img)['logit']
                out = torch.sigmoid(out)
            if self.args.method == 'BDRAR':
                out, _ = self.model_private(img)
                out = torch.sigmoid(out)
            if self.args.method == 'DSC':
                _, _, _, _, _, _, out, _ = self.model_private(img)
                out = torch.sigmoid(out)
            if self.args.method == 'SwinShadow':
                _, _, _, _, _, _, out, _ = self.model_private(img)
                out = torch.sigmoid(out)

            # post process
            out = out.mul(255).byte()
            out = out.cpu().numpy().squeeze(0).transpose((1, 2, 0))
            out = cv2.resize(out, (W, H))
            out[out > 127] = 255
            out[out <= 127] = 0
            cv2.imwrite(test_labels[i].replace('label', 'temp'), out)

        # Evaluate
        test_BER, _ = evaluate_pairs('./dataset/test/test{}/temp'.format(test_name), './dataset/test/test{}/label'.format(test_name))
        print('Private {} - Test {} | Length {} | BER {}'.format(self.client_name, test_name, len(test_images), test_BER))

        if test_name in ['ISTD', 'SBU', 'CUHK']:
            if test_BER < self.bestp:
                torch.save(self.model_private.state_dict(), self.args.exp_path + '/Private_{}_Test_{}_Epoch_{}_BER_{:.2f}.PTH'.format(self.client_name, test_name, epoch, test_BER))
                self.bestp = test_BER
        elif test_name == 'UCF':
            if test_BER < self.bestp2:
                torch.save(self.model_private.state_dict(), self.args.exp_path + '/Private_{}_Test_{}_Epoch_{}_BER_{:.2f}.PTH'.format(self.client_name, test_name, epoch, test_BER))
                self.bestp2 = test_BER

        return test_BER

    def test_shared(self, epoch, test_name=None):
        self.model_shared.eval()
        # local test
        if test_name is None:
            test_name = self.client_name
        test_image_names = os.listdir('./dataset/test/test{}/image'.format(test_name))
        test_labels_names = os.listdir('./dataset/test/test{}/label'.format(test_name))
        test_images = [os.path.join('./dataset/test/test{}/image'.format(test_name), name) for name in test_image_names]
        test_labels = [os.path.join('./dataset/test/test{}/label'.format(test_name), name) for name in test_labels_names]

        # Predict
        for i in range(len(test_images)):
            img = Image.open(test_images[i])
            label = cv2.imread(test_labels[i])
            W, H = img.size
            img = Variable(test_transform(img).unsqueeze(0)).cuda()

            if self.args.method == 'SDCMNet':
                out, _, _ = self.model_shared(img)
                out = torch.sigmoid(out)
            if self.args.method == 'SDDNet':
                out = self.model_shared(img)['logit']
                out = torch.sigmoid(out)
            if self.args.method == 'BDRAR':
                out, _ = self.model_shared(img)
                out = torch.sigmoid(out)
            if self.args.method == 'DSC':
                _, _, _, _, _, _, out, _ = self.model_shared(img)
                out = torch.sigmoid(out)
            if self.args.method == 'SwinShadow':
                _, _, _, _, _, _, out, _ = self.model_shared(img)
                out = torch.sigmoid(out)

            # post process
            out = out.mul(255).byte()
            out = out.cpu().numpy().squeeze(0).transpose((1, 2, 0))
            out = cv2.resize(out, (W, H))
            out[out > 127] = 255
            out[out <= 127] = 0
            cv2.imwrite(test_labels[i].replace('label', 'temp'), out)

        # Evaluate
        test_BER, _ = evaluate_pairs('./dataset/test/test{}/temp'.format(test_name), './dataset/test/test{}/label'.format(test_name))
        print('Shared {} - Test {} | Length {} | BER {}'.format(self.client_name, test_name, len(test_images), test_BER))

        if test_name in ['ISTD', 'SBU', 'CUHK']:
            if test_BER < self.bests:
                torch.save(self.model_shared.state_dict(), self.args.exp_path + '/Shared_{}_Test_{}_Epoch_{}_BER_{:.2f}.PTH'.format(self.client_name, test_name, epoch, test_BER))
                self.bests = test_BER
        elif test_name == 'UCF':
            if test_BER < self.bests2:
                torch.save(self.model_shared.state_dict(), self.args.exp_path + '/Shared_{}_Test_{}_Epoch_{}_BER_{:.2f}.PTH'.format(self.client_name, test_name, epoch, test_BER))
                self.bests2 = test_BER

        return test_BER
