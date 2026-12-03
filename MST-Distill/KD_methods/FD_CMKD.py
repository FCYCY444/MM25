import torch
from torch import nn
from torch.nn import functional as F

from Dataset import get_ClsNum


# Each modality specifies the backbone, the layer to capture, and its feature width.
FD_FEAT_CONFIG = {
    'AV-MNIST': {
        'm1': ('LeNet5', 'fc1', 84),
        'm2': ('ThreeLayerCNN-A', 'conv3_maxpool_flatten', 25088),
    },
    'RAVDESS': {
        'm1': ('VisualBranchNet', 'fc2', 160),
        'm2': ('AudioBranchNet', 'fc2', 160),
    },
    'VGGSound-50k': {
        'm1': ('VisualBranchNet-VGGS', 'fc2', 160),
        'm2': ('AudioBranchNet-VGGS', 'fc2', 160),
    },
    'CMMD-V2': {
        'm1': ('MLP-Vb', 'fc2', 512),
        'm2': ('MLP-Tb', 'fc2', 512),
    },
}


class FDFilter(nn.Module):
    """Split a batch of feature vectors into two frequency bands, discarding DC."""

    def __init__(self, feat_dim):
        super().__init__()
        bins = torch.arange(feat_dim // 2 + 1)
        midpoint = len(bins) // 2
        self.register_buffer('filter_low', (bins > 0) & (bins <= midpoint))
        self.register_buffer('filter_high', bins > midpoint)

    def forward(self, x):
        spectrum = torch.fft.rfft(x, dim=1)
        low = torch.fft.irfft(spectrum * self.filter_low, n=x.size(1), dim=1)
        high = torch.fft.irfft(spectrum * self.filter_high, n=x.size(1), dim=1)
        return low, high


class AlignClassifier(nn.Module):
    def __init__(self, feat_dim, n_classes):
        super().__init__()
        self.fc = nn.Linear(feat_dim, n_classes)

    def forward(self, x):
        return self.fc(F.relu(x))


def get_FD_CMKD_modules_uni(args):
    features = {model: (layer, width) for model, layer, width in FD_FEAT_CONFIG[args.database].values()}
    hook_t, dim_t = features[args.Tmodel]
    hook_s, dim_s = features[args.Smodel]
    fd_dim = (dim_t + dim_s) // 2
    n_classes = get_ClsNum(args.database)

    modules = nn.ModuleDict({
        'fd_filter': FDFilter(fd_dim),
        'cls_align_low': AlignClassifier(fd_dim, n_classes),
        'cls_align_high': AlignClassifier(fd_dim, n_classes),
        'cls_task_low': AlignClassifier(fd_dim, n_classes),
        'cls_task_high': AlignClassifier(fd_dim, n_classes),
    })
    if dim_t != dim_s:
        # CML detaches the projected teacher features in every loss term.
        modules['projector_t'] = nn.Linear(dim_t, fd_dim).requires_grad_(False)
        modules['projector_s'] = nn.Linear(dim_s, fd_dim)

    config = dict(hook_t=hook_t, hook_s=hook_s, dim_t=dim_t, dim_s=dim_s,
                  fd_dim=fd_dim, n_classes=n_classes)
    return config, modules


def extract_feat(features, hook_name):
    feature = features[hook_name]
    if isinstance(feature, (list, tuple)):
        feature = feature[0]
    return feature.flatten(1)


def log_compress(x):
    return x.sign() * torch.log1p(x.abs())


def fd_cmkd_loss_uni(fd_modules, feat_t, feat_s, out_s, label, criterion_ce):
    """Distill the two bands and supervise the alignment heads and student heads."""
    with torch.no_grad():
        if 'projector_t' in fd_modules:
            feat_t = fd_modules['projector_t'](feat_t)
        t_low, t_high = fd_modules['fd_filter'](feat_t)

    if 'projector_s' in fd_modules:
        feat_s = fd_modules['projector_s'](feat_s)
    s_low, s_high = fd_modules['fd_filter'](feat_s)

    t_low_norm = F.normalize(t_low, dim=1, eps=1e-8)
    s_low_norm = F.normalize(s_low, dim=1, eps=1e-8)
    t_high_norm = F.normalize(t_high, dim=1, eps=1e-8)
    s_high_norm = F.normalize(s_high, dim=1, eps=1e-8)
    kd_low = F.mse_loss(s_low_norm, t_low_norm)
    kd_high = F.mse_loss(log_compress(s_high_norm), log_compress(t_high_norm))

    align = (criterion_ce(fd_modules['cls_align_low'](s_low), label)
             + criterion_ce(fd_modules['cls_align_low'](t_low), label)
             + criterion_ce(fd_modules['cls_align_high'](s_high), label)
             + criterion_ce(fd_modules['cls_align_high'](t_high), label))
    task = (criterion_ce(out_s, label)
            + criterion_ce(fd_modules['cls_task_low'](s_low), label)
            + criterion_ce(fd_modules['cls_task_high'](s_high), label))

    loss = kd_low + kd_high + align + task
    return loss, dict(kd_low=kd_low.item(), kd_high=kd_high.item(), align=align.item(),
                      task=task.item(), total=loss.item())
