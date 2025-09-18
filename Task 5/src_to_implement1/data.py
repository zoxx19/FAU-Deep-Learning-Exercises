from torch.utils.data import Dataset
import torch
from pathlib import Path
from skimage.io import imread
from skimage.color import gray2rgb
import numpy as np
import torchvision as tv

train_mean = [0.59685254, 0.59685254, 0.59685254]
train_std = [0.16043035, 0.16043035, 0.16043035]


class ChallengeDataset(Dataset):
    def __init__(self, data, mode):
        self.data = data
        self.mode = mode
        self.train_transform = tv.transforms.Compose([
            tv.transforms.ToPILImage(),
            tv.transforms.RandomHorizontalFlip(p=0.5),
            tv.transforms.RandomVerticalFlip(p=0.5),
            tv.transforms.RandomRotation(degrees=5),
            tv.transforms.ToTensor(),
            tv.transforms.Normalize(mean=train_mean, std=train_std)
        ])
        self.valid_transform = tv.transforms.Compose([
            tv.transforms.ToPILImage(),
            tv.transforms.ToTensor(),
            tv.transforms.Normalize(mean=train_mean, std=train_std)
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
            data = self.data.iloc[index]
            image = imread(data['filename'])
            image = gray2rgb(image)
            

            y = torch.tensor([data['crack'], data['inactive']], dtype=torch.float32)

            if self.mode == 'train':
                image = self.train_transform(image)
            else:
                image = self.valid_transform(image)

            return image, y
