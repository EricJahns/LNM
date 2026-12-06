import torch
import random
from spikingjelly.datasets import cifar10_dvs
import torchvision.transforms.v2 as transforms
from torch.utils.data import Dataset
import os
import numpy as np

from AbstractModels.util.Transforms import SNNAugmentWide

import math

def split_to_train_test_set(train_ratio: float, origin_dataset: torch.utils.data.Dataset, num_classes: int, random_split: bool = False):
    '''
    :param train_ratio: split the ratio of the origin dataset as the train set
    :type train_ratio: float
    :param origin_dataset: the origin dataset
    :type origin_dataset: torch.utils.data.Dataset
    :param num_classes: total classes number, e.g., ``10`` for the MNIST dataset
    :type num_classes: int
    :param random_split: If ``False``, the front ratio of samples in each classes will
            be included in train set, while the reset will be included in test set.
            If ``True``, this function will split samples in each classes randomly. The randomness is controlled by
            ``numpy.randon.seed``
    :type random_split: int
    :return: a tuple ``(train_set, test_set)``
    :rtype: tuple
    '''
    label_idx = []
    for i in range(num_classes):
        label_idx.append([])

    for i, item in enumerate(origin_dataset):
        y = item[1]
        if isinstance(y, np.ndarray) or isinstance(y, torch.Tensor):
            y = y.item()
        label_idx[y].append(i)
    train_idx = []
    test_idx = []
    if random_split:
        for i in range(num_classes):
            np.random.shuffle(label_idx[i])

    for i in range(num_classes):
        pos = math.ceil(label_idx[i].__len__() * train_ratio)
        train_idx.extend(label_idx[i][0: pos])
        test_idx.extend(label_idx[i][pos: label_idx[i].__len__()])

    return torch.utils.data.Subset(origin_dataset, train_idx), torch.utils.data.Subset(origin_dataset, test_idx)
    
class CIFAR10DVS(Dataset):
    def __init__(self, root, train=True, transform=None, target_transform=None, download=None):
        self.root = f'{root}/cifar10dvs'
        if not os.path.exists(self.root):
            os.mkdir(self.root)

        self.train = train
        self.data = cifar10_dvs.CIFAR10DVS(root=self.root, data_type='frame', frames_number=10, split_by='number')

        if self.train:
            self.data, __ = split_to_train_test_set(0.9, self.data, 10)
            self.transform = transforms.Compose([
                torch.as_tensor,
                transforms.RandomHorizontalFlip(),
                SNNAugmentWide(),
                transforms.ToDtype(torch.float, scale=True)
            ])
        else:
            __, self.data = split_to_train_test_set(0.9, self.data, 10)
            self.transform = transforms.Compose([
                torch.as_tensor,
                transforms.ToDtype(torch.float, scale=True)
            ])

    def __getitem__(self, index):
        data, target = self.data[index]
        data = torch.as_tensor(data)
        target = torch.as_tensor(target)
        data = self.transform(data)
            
        return data, target.long() 

    def __len__(self):
        return len(self.data)
