import argparse
import time
from collections import Counter
from copy import deepcopy
from functools import partial
from pathlib import Path

import torch
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from tqdm import tqdm

from Dataset import MultiModalX, SingleModalX
from KD_methods.FD_CMKD import FD_FEAT_CONFIG, extract_feat, fd_cmkd_loss_uni, get_FD_CMKD_modules_uni
from utils import get_data, get_dataset, get_Smodules, get_Tmodules, hooks_builder, hooks_remover, seed_all


def str2bool(value):
    if value.lower() in ('true', '1', 'yes', 't', 'y'):
        return True
    if value.lower() in ('false', '0', 'no', 'f', 'n'):
        return False
    raise argparse.ArgumentTypeError(f'Expected true or false, got {value!r}')


def parse_args():
    parser = argparse.ArgumentParser(description='Frequency-domain cross-modal knowledge distillation')
    parser.add_argument('--database', choices=FD_FEAT_CONFIG, default='RAVDESS')
    parser.add_argument('--mode', choices=('m1', 'm2'), default='m1', help='Student modality')
    parser.add_argument('--Tmodel', help='Pretrained backbone for the opposite modality')
    parser.add_argument('--Smodel', help='Student backbone for the selected modality')
    parser.add_argument('--ckpt_name', required=True,
                        help='Teacher filename in checkpoints/stu/wo_kd, or an absolute checkpoint path')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--cuda_id', type=int, default=0, help='GPU index, or -1 for CPU')
    parser.add_argument('--record', type=str2bool, default=False, help='Write TensorBoard logs')
    parser.add_argument('--val_byAcc', type=str2bool, default=False, help='Select best student by validation accuracy')
    parser.add_argument('--test_phase', type=str2bool, default=False, help='Evaluate the student after every epoch')
    parser.add_argument('--final_test', type=str2bool, default=True, help='Evaluate the best validation checkpoint')
    parser.add_argument('--save_model', type=str2bool, default=True)
    parser.add_argument('--save_path', type=Path, default=Path('checkpoints/stu/fd'))
    parser.add_argument('--commit', default='UUCMKD', help='Tag for the training log')
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('--epochs must be positive')
    models = FD_FEAT_CONFIG[args.database]
    teacher_mode = 'm2' if args.mode == 'm1' else 'm1'
    teacher, student = models[teacher_mode][0], models[args.mode][0]
    if args.Tmodel not in (None, teacher) or args.Smodel not in (None, student):
        parser.error(f'{args.database} --mode {args.mode} expects --Tmodel {teacher} --Smodel {student}')
    args.Tmodel, args.Smodel = teacher, student
    return args


def make_loader(data, args, split, device):
    subset = get_dataset(args.database, data, split, args.seed)
    dataset_type = MultiModalX if split == 'train' else SingleModalX
    dataset = dataset_type(subset, args.database, mode=args.mode)
    return DataLoader(dataset, batch_size=args.batch_size, shuffle=split == 'train',
                      num_workers=args.num_workers, pin_memory=device.type == 'cuda')


def forward_with_feature(model, forward, inputs, layer):
    hooks, features = hooks_builder(model, [layer])
    try:
        logits = forward(inputs)
        return logits, extract_feat(features, layer)
    finally:
        hooks_remover(hooks)


@torch.no_grad()
def evaluate(loader, device, student, forward, criterion, metric):
    student.eval()
    metric.reset()
    total_loss = 0.0
    for inputs, labels in loader:
        labels = labels.to(device)
        logits = forward(inputs.to(device))
        total_loss += criterion(logits, labels).item()
        metric.update(logits, labels)
    return total_loss / len(loader), metric.compute()


def main():
    args = parse_args()
    seed_all(args.seed)
    device = torch.device(f'cuda:{args.cuda_id}' if args.cuda_id >= 0 and torch.cuda.is_available() else 'cpu')

    teacher, _, _, _, preprocess_t, _, _ = get_Tmodules(args, device)
    checkpoint = Path('checkpoints/stu/wo_kd') / args.ckpt_name
    teacher.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    teacher.to(device).requires_grad_(False).eval()
    student, _, _, criterion, preprocess_s, postprocess_s, metric = get_Smodules(args)
    student.to(device)
    forward_t = partial(preprocess_t, teacher) if preprocess_t else teacher
    forward_s = partial(preprocess_s, student) if preprocess_s else student
    evaluate_student = partial(evaluate, device=device, student=student, forward=forward_s,
                               criterion=postprocess_s or criterion, metric=metric)

    config, fd_modules = get_FD_CMKD_modules_uni(args)
    fd_modules.to(device)
    trainable = list(student.parameters()) + [p for p in fd_modules.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.lr)

    data = get_data(args.database)
    train_loader = make_loader(data, args, 'train', device)
    val_loader = make_loader(data, args, 'val', device)
    if args.test_phase or args.final_test:
        test_loader = make_loader(data, args, 'test', device)

    run_name = f'{args.database}_{args.Tmodel}--{args.Smodel}_seed{args.seed}_{args.mode}'
    log_dir = Path('logs/fd') / f'{run_name}_{int(time.time())}_{args.commit}'
    best_score = -float('inf')
    best_epoch, best_state = 0, None
    print(f'FD-CMKD {args.database} on {device} | {args.Tmodel}.{config["hook_t"]} -> '
          f'{args.Smodel}.{config["hook_s"]} | feature width {config["fd_dim"]}')

    with SummaryWriter(str(log_dir), write_to_disk=args.record) as writer:
        for epoch in range(1, args.epochs + 1):
            student.train()
            fd_modules.train()
            totals = Counter()
            for m1, m2, labels in tqdm(train_loader, desc=f'Train {epoch}/{args.epochs}'):
                inputs_t, inputs_s = (m2, m1) if args.mode == 'm1' else (m1, m2)
                labels = labels.to(device)
                if args.database == 'VGGSound-50k':
                    labels = labels[:, 0, -1].long()

                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    _, feat_t = forward_with_feature(teacher, forward_t, inputs_t.to(device), config['hook_t'])
                logits, feat_s = forward_with_feature(student, forward_s, inputs_s.to(device), config['hook_s'])
                loss, parts = fd_cmkd_loss_uni(fd_modules, feat_t, feat_s, logits, labels, criterion)
                loss.backward()
                optimizer.step()
                totals.update(parts)

            for name, value in totals.items():
                writer.add_scalar(f'train/{name}', value / len(train_loader), epoch)
            val_loss, val_metrics = evaluate_student(val_loader)
            val_acc = float(val_metrics['Accuracy'])
            print(f'Epoch {epoch}/{args.epochs} | train loss {totals["total"] / len(train_loader):.4f} | '
                  f'validation loss {val_loss:.4f} | validation accuracy {val_acc:.4f}')
            writer.add_scalar('val/loss', val_loss, epoch)
            writer.add_scalar('val/accuracy', val_acc, epoch)

            score = val_acc if args.val_byAcc else -val_loss
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_state = deepcopy(student.state_dict())

            if args.test_phase:
                test_loss, test_metrics = evaluate_student(test_loader)
                test_acc = float(test_metrics['Accuracy'])
                print(f'Epoch {epoch}/{args.epochs} | test loss {test_loss:.4f} | test accuracy {test_acc:.4f}')
                writer.add_scalar('test/loss', test_loss, epoch)
                writer.add_scalar('test/accuracy', test_acc, epoch)

        if best_state is None:
            raise RuntimeError('No valid validation score was available to select a student checkpoint')
        if args.save_model:
            args.save_path.mkdir(parents=True, exist_ok=True)
            path = args.save_path / f'{run_name}_ep{best_epoch}-{args.epochs}.pth'
            torch.save(best_state, path)
            print(f'Saved best student to {path}')
        if args.final_test:
            student.load_state_dict(best_state)
            _, results = evaluate_student(test_loader)
            print(f'Final test of best student from epoch {best_epoch}')
            for name, value in results.items():
                print(f'{name}: {value}')


if __name__ == '__main__':
    main()
