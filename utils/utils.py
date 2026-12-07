
from torch.utils.data import Dataset
import os
from PIL import Image
import torch
import torchvision
import torchvision.transforms as transforms


def calc_mean_std(features, eps=1e-5):
    batch_size, channels = features.shape[:2]
    flattened = features.reshape(batch_size, channels, -1)
    mean = flattened.mean(dim=2).reshape(batch_size, channels, 1, 1)
    std = (flattened.var(dim=2, unbiased=False) + eps).sqrt().reshape(
        batch_size, channels, 1, 1
    )
    return mean, std


def adaptive_instance_normalization(content_features, style_features):
    if content_features.size()[:2] != style_features.size()[:2]:
        raise ValueError(
            "Content and style features must have the same batch size and channel count"
        )

    content_mean, content_std = calc_mean_std(content_features)
    style_mean, style_std = calc_mean_std(style_features)
    normalized_content = (
        (content_features - content_mean) / content_std
    )
    return normalized_content * style_std + style_mean



# make a data set:
class ImageFolderDataset(Dataset):

    def __init__(self, root, transform=None):
        super(ImageFolderDataset, self).__init__()

        self.root = root
        self.transform = transform

        self.files = list(os.listdir(root))

        self.files = [
            p for p in self.files
            if p.endswith(('.jpg', '.png', '.jpeg'))
        ]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):

        image_path = os.path.join(
            self.root,
            self.files[idx]
        )

        image = Image.open(image_path)

        if self.transform:
            image = self.transform(image)

        return image
def get_transform(size, crop, final_size):
    transform_list = []
    if size>0:
        transform_list.append(transforms.Resize(size))
    if crop:
        transform_list.append(transforms.CenterCrop(final_size))
    else:
        transform_list.append(transforms.Resize(final_size))
    transform_list.append(transforms.ToTensor())
    return transforms.Compose(transform_list)