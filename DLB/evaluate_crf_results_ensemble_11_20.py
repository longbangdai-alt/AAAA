import argparse
import copy
import glob
import os

import cv2
import numpy as np
import torch
from torch.autograd import Variable
from PIL import Image
from torchvision import transforms

from networks.DSC.misc import crf_refine
from util import evaluate_pairs

from utils import get_model

size = 512
# size = 448  # SwinShadow
# size = 416

transform = transforms.Compose([
    transforms.Resize((size, size)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])
to_pil = transforms.ToPILImage()

if __name__ == '__main__':

    # test_dataset = 'ISTD'
    # test_dataset = 'SBU'
    test_dataset = 'UCF'
    # test_dataset = 'CUHK'

    CRF = True
    # CRF = False

    parser = argparse.ArgumentParser()

    # Model
    # parser.add_argument('--method', type=str, default='UNet', help='which approach to use.')
    # parser.add_argument('--method', type=str, default='SDCMNet', help='which approach to use.')
    # parser.add_argument('--method', type=str, default='SDDNet', help='which approach to use.')
    # parser.add_argument('--method', type=str, default='BDRAR', help='which approach to use.')
    parser.add_argument('--method', type=str, default='DSC', help='which approach to use.')
    # parser.add_argument('--method', type=str, default='SwinShadow', help='which approach to use.')

    parser.add_argument('--device', type=str, default='cuda', help='divece.')

    _args = parser.parse_args()

    net = get_model(_args).cuda().eval()
    net_shared = copy.deepcopy(net).cuda().eval()

    net.load_state_dict(torch.load('阴影第四章实验结果/Centralized/DSC_Solo_Centralized_5_14_11_24/Train_Centralized_Test_UCF_Epoch_13_BER_8.97.PTH'))
    # net_shared.load_state_dict(torch.load('阴影第四章实验结果/2026/SwinShadow_PC_DD_DC_bs5_5e-4_5_23_12_56_warmup_12 √/Ensemble_shared_SBU_Test_SBU_Epoch_9_BER_2.92.PTH'))

    # -------------------------------- Test ----------------------------------------------

    images_list = glob.glob('./dataset/test/test{}/image/*.*'.format(test_dataset))
    print('Test Client: {}  Length: {}'.format(test_dataset, len(images_list)))

    for i in range(len(images_list)):
    # for i in range(0):
        print('Image: [{}/{}] {}'.format(i, len(images_list), '#'*round(i/len(images_list)*50)))
        img = Image.open(images_list[i])
        ori_img = copy.deepcopy(img)
        W = img.size[0]
        H = img.size[1]
        img = Variable(transform(img).unsqueeze(0)).cuda()

        if _args.method == 'SDCMNet':
            with torch.no_grad():
                # out_private, _, _ = net(img)
                # out_shared, _, _ = net_shared(img)
                # out = (out_private + out_shared) / 2

                out, _, _ = net(img)

                # out, _, _ = net_shared(img)

                out = torch.sigmoid(out)

        if _args.method == 'ECANet':
            out = net(img)

        if _args.method == 'BDRAR':
            with torch.no_grad():
                # out_private, _ = net(img)
                # out_shared, _ = net_shared(img)
                # out = (out_private + out_shared) / 2

                out, _ = net(img)

                out = torch.sigmoid(out)

        if _args.method == 'FDRNet':
            out = net(img)['logit'].sigmoid()

        if _args.method == 'SDDNet':
            with torch.no_grad():
                # Ours
                # out_private = net(img)['logit']
                # out_shared = net_shared(img)['logit']
                # out = (out_private + out_shared) / 2

                #
                # out = net(img)['logit']
                #
                out = net_shared(img)['logit']

                out = torch.sigmoid(out)

        if _args.method == 'DSC':
            with torch.no_grad():
                _, _, _, _, _, _, out_private, _ = net(img)
                _, _, _, _, _, _, out_shared, _ = net_shared(img)
                # out = 0.5 * out_private + 0.5 * out_shared

                out = out_private

                out = torch.sigmoid(out)

        if _args.method == 'SwinShadow':
            # _, _, _, _, _, _, out_private, _ = net(img)
            # _, _, _, _, _, _, out_shared, _ = net_shared(img)
            # out = (out_private + out_shared) / 2

            _, _, _, _, _, _, out, _ = net(img)

            # _, _, _, _, _, _, out, _ = net_shared(img)

            out = torch.sigmoid(out)

        # post process
        out = out.mul(255).byte()
        out = out.cpu().numpy().squeeze(0).transpose((1, 2, 0))
        out = cv2.resize(out, (W, H))

        if CRF:
            out = crf_refine(np.array(ori_img.convert('RGB')), out)

        out[out > 127] = 255
        out[out <= 127] = 0

        root = "./dataset/test/test{}/CRF".format(test_dataset)
        # cv2.imwrite(os.path.join(root, os.path.basename(images_list[i])[:-4:]) + '_exc.png', out)
        cv2.imwrite(os.path.join(root, os.path.basename(images_list[i])[:-4:]) + '.png', out)

    new_ber, _ = evaluate_pairs('./dataset/test/test{}/CRF'.format(test_dataset), './dataset/test/test{}/label'.format(test_dataset))

    print('Method:{}  Dataset:{}  BER_new:{}'.format(_args.method, test_dataset, new_ber))


