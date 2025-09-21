import torch
from torch import nn
import torch.nn.functional as F

from networks.UNet.UNet_model import UNet

from networks.SDCMNet.model_enc_feature_2 import SHADOW as SDCM_Net
# from networks.SDCMNet.model_enc_feature import SHADOW as SDCM_Net

from networks.SDDNet.networks.sddnet_feature2 import SDDNet
# from networks.SDDNet.networks.sddnet_feature import SDDNet

from networks.BDRAR.model_feature_2 import BDRAR
# from networks.BDRAR.model_feature import BDRAR

# from networks.DSC.DSC import DSC
from networks.DSC.DSC_feature import DSC

from networks.FDRNet.networks.fdrnet_feature import FDRNet

from networks.SwinShadow.swin_transformer import SwinTransformer
from networks.SwinShadow.tool.utils import load_config
# from networks.SwinShadow.model.EncoderDecoder512 import EncoderDecoder
from networks.SwinShadow.model.EncoderDecoder512_2 import EncoderDecoder


def get_model(args):
    if args.method == 'UNet':
        net = UNet(3, 1).cuda()
    elif args.method == 'SDCMNet':
        net = SDCM_Net(backbone='efficientnet-b3',
                       proj_planes=16,
                       pred_planes=32,
                       use_pretrained=True,
                       fix_backbone=False,
                       has_se=False,
                       num_of_layers=4,
                       pattern='CN').cuda()
    elif args.method == 'SDDNet':
        print('SDDNet')
        net = SDDNet(backbone='efficientnet-b3',
                     proj_planes=16,
                     pred_planes=32,
                     use_pretrained=True,
                     fix_backbone=False,
                     has_se=False,
                     dropout_2d=0,
                     normalize=True,
                     mu_init=0.5,
                     reweight_mode='manual').cuda().train()
    elif args.method == 'BDRAR':
        print('BDRAR')
        net = BDRAR().cuda().train()
    elif args.method == 'DSC':
        print('DSC')
        net = DSC().cuda().train()
    elif args.method == 'FDRNet':
        print('FDRNet')
        net = FDRNet(backbone='efficientnet-b3',
            proj_planes=16,
            pred_planes=32,
            use_pretrained=True,
            fix_backbone=False,
            has_se=False,
            dropout_2d=0,
            normalize=True,
            mu_init=1.0,
            reweight_mode='manual').cuda().train()
    elif args.method == 'SwinShadow':
        print('SwinShadow')
        # cfg = load_config("istd.yaml")
        swin = SwinTransformer()
        net = EncoderDecoder(swin)
        save_params = torch.load('pretrained_models/upernet_swin_small_patch4_window7_512x512.pth')['state_dict']
        new_params = {key.replace('backbone.', ''): save_params[key] for key in save_params}
        model_params = swin.state_dict()
        state_dict_1 = {k: v for k, v in new_params.items() if k in model_params.keys()}
        model_params.update(state_dict_1)
        # -----------------------------------
        net.backbone.load_state_dict(model_params, strict=False)
        net.cuda().train()

    return net


def print_learning_rates(optimizer):
    for i, param_group in enumerate(optimizer.param_groups):
        print(f"Parameter Group {i}: Learning Rate = {param_group['lr']}")

