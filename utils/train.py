
import argparse
import torch
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from pathlib import Path
from utils.utils import *


def parse_arguments():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--content_dir',
        type=str,
        default=r'D:\AI projects\Image_Makeover\content_data',
        help='Location of content dataset'
    )

    parser.add_argument(
        '--style_dir',
        type=str,
        default=r'D:\AI projects\Image_Makeover\style_data',
        help='Location of style dataset'
    )

    parser.add_argument(
        '--vgg',
        type=str,
        default=r'D:\AI projects\Image_Makeover\vgg_normalised.pth',
        help='Location of pre-trained VGG'
    )

    parser.add_argument(
        '--experiment',
        type=str,
        default='experiment1',
        help='Name of experiment'
    )
    parser.add_argument('--final_size', type=int, default=256,
                        help='Size of final image')
    parser.add_argument('--content_size', type=int, default=512,
                        help='Size of content image')
    parser.add_argument('--style_size', type=int, default=512,
                        help='Size of style image')
    parser.add_argument('--crop', action='store_true', default=True,
                        help='Crop image')
    parser.add_argument(
    '--batch_size',
    type=int,
    default=4,
    help='Batch size for training'
)
    return parser.parse_args()


def main():
    args = parse_arguments()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    save_dir = Path('experiment') / args.experiment
    save_dir.mkdir(exist_ok=True, parents=True)

    # Save argument values
    with open(save_dir / 'args.txt', 'w') as args_file:
        for key, value in vars(args).items():
            args_file.write(f'{key}: {value}\n')

    print("Device:", device)
    print("Content Directory:", args.content_dir)
    print("Style Directory:", args.style_dir)
    print("VGG Model:", args.vgg)
    print("Experiment:", args.experiment)
    # create data transforms and datasets
    content_transform = get_transform(args.content_size, args.crop, args.final_size)
    style_transform = get_transform(args.style_size, args.crop, args.final_size)
    
    content_dataset = ImageFolderDataset(args.content_dir, content_transform)
    style_dateset = ImageFolderDataset(args.style_dir, style_transform)
    
    
    # create data loaders
    content_dataloader = DataLoader(content_dataset,
                                    batch_size=args.batch_size,
                                    shuffle = True,
                                    pin_memory=True,
                                    drop_last=True)
    style_dataloader = DataLoader(style_dateset,
                                  batch_size=args.batch_size,
                                  shuffle=True,
                                  pin_memory=True,
                                  drop_last=True)
    print("Content Dataset Size:", len(content_dataset))
    print("Content Dataloader Size:", len(content_dataloader))
    print("Style Dataset Size:", len(style_dateset))
    print("Style Dataloader Size:", len(style_dataloader))
if __name__ == "__main__":
    main()
