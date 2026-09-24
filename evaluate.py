import argparse
import os
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm
from models.create_model import create_model
DATASETS = {'CIFAR10': {'classes': 10, 'img_size': 32, 'mean': (0.4914, 0.4822, 0.4465), 'std': (0.247, 0.2435, 0.2616)}, 'CIFAR100': {'classes': 100, 'img_size': 32, 'mean': (0.507, 0.4865, 0.4409), 'std': (0.2673, 0.2564, 0.2762)}}

def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate trained checkpoints')
    parser.add_argument('--model', required=True, choices=['vit', 'vit_ns', 'vit_ns_k2', 'swin', 'swin_ns'])
    parser.add_argument('--dataset', required=True, choices=['CIFAR10', 'CIFAR100'])
    parser.add_argument('--checkpoint', required=True, nargs='+', help='one or more checkpoint or weight files')
    parser.add_argument('--data_path', default='./dataset')
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--heads', type=int, default=None, help='attention heads for ViT models (default: 12)')
    parser.add_argument('--sd', type=float, default=0.1)
    parser.set_defaults(is_LSA=False, is_SPT=False)
    parser.add_argument('--cpu', action='store_true')
    return parser.parse_args()

def build_dataset(args, info):
    transform = transforms.Compose([transforms.Resize(info['img_size']), transforms.ToTensor(), transforms.Normalize(info['mean'], info['std'])])
    if args.dataset == 'CIFAR10':
        return datasets.CIFAR10(args.data_path, train=False, download=False, transform=transform)
    if args.dataset == 'CIFAR100':
        return datasets.CIFAR100(args.data_path, train=False, download=False, transform=transform)
    raise ValueError('Only CIFAR10 and CIFAR100 are supported')

def load_model(args, info, checkpoint_path, device):
    model = create_model(info['img_size'], info['classes'], args)
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state_dict = saved.get('model_state_dict', saved)
    model.load_state_dict(state_dict, strict=True)
    return model.to(device).eval()

def evaluate(model, loader, device, label):
    criterion = torch.nn.CrossEntropyLoss(reduction='sum')
    correct = 0
    total = 0
    loss_sum = 0.0
    with torch.inference_mode():
        for (images, targets) in tqdm(loader, desc=label):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            outputs = model(images)
            loss_sum += criterion(outputs, targets).item()
            correct += (outputs.argmax(dim=1) == targets).sum().item()
            total += targets.numel()
    return (loss_sum / total, 100.0 * correct / total, correct, total)

def main():
    args = parse_args()
    info = DATASETS[args.dataset]
    use_cuda = torch.cuda.is_available() and (not args.cpu)
    if use_cuda:
        torch.cuda.set_device(args.gpu)
        device = torch.device('cuda', args.gpu)
    else:
        device = torch.device('cpu')
    dataset = build_dataset(args, info)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=use_cuda)
    device_name = torch.cuda.get_device_name(args.gpu) if use_cuda else 'CPU'
    print(f'Device: {device_name}')
    print(f'Dataset: {args.dataset} ({len(dataset)} images)')
    for checkpoint_path in args.checkpoint:
        model = load_model(args, info, checkpoint_path, device)
        label = os.path.basename(checkpoint_path)
        (loss, top1, correct, total) = evaluate(model, loader, device, label)
        print(f'{checkpoint_path}: correct={correct}/{total}, Top-1={top1:.2f}%, loss={loss:.6f}')
if __name__ == '__main__':
    main()
