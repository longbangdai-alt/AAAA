import math
import os
import random

import numpy as np
import torch
from PIL import Image
import torch.utils.data as data
from torch.utils.data import Sampler

from image_transforms import *


class RepeatRandomSampler(Sampler):
    def __init__(self, data_source, target_size):
        super().__init__(data_source)

        self.data_source = data_source
        self.target_size = target_size
        self.repeat_num = math.ceil(self.target_size/len(self.data_source))
        self.base_idx = list(range(len(self.data_source)))

    def __iter__(self):
        random.shuffle(self.base_idx)
        self.idx = []
        for i in range(self.repeat_num):
            self.idx.extend(self.base_idx)
        self.idx = self.idx[0:self.target_size]

        return iter(np.array(self.idx))

    def __len__(self):
        return self.target_size


class ShadowDataset(data.Dataset):
    def __init__(self, args, dataset_path, name_list):
        super(ShadowDataset, self).__init__()
        self.args = args
        self.dataset_path = dataset_path
        self.name_list = name_list
        self.image_path = [os.path.join(self.dataset_path, 'image', name + '.jpg') for name in self.name_list]
        self.label_path = [os.path.join(self.dataset_path, 'label', name + '.png') for name in self.name_list]
        self.joint_transform = joint_transform
        self.ToTensorAndNormalize = ToTensorAndNormalize
        self.ToTensor = ToTensor
        print('Train Set length: {}'.format(len(self.image_path)))

    def __getitem__(self, index):
        image_path = self.image_path[index]
        label_path = self.label_path[index]

        image = Image.open(image_path).convert('RGB')
        target = Image.open(label_path)

        image, target = self.joint_transform(image, target)
        target = self.ToTensor(target)

        image = self.ToTensorAndNormalize(image)

        return image, target

    def __len__(self):
        return len(self.image_path)


def get_dataloader(args, dataset_name):

    dataset_path = args.root + '/train/train{}'.format(dataset_name)
    name_list = [os.path.splitext(f)[0] for f in os.listdir(os.path.join(dataset_path, 'image')) if f.endswith('.jpg')]

    dataset = ShadowDataset(args, dataset_path, name_list)
    # dataloader = data.DataLoader(dataset, batch_size=args.batchsize, num_workers=4, shuffle=True)
    dataloader = data.DataLoader(dataset, batch_size=args.batchsize, num_workers=4, sampler=RepeatRandomSampler(dataset, 7350))

    return dataloader
