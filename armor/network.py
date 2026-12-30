"""Stride-four fully convolutional center and corner detector."""

import torch
from torch import nn
from torch.nn import functional as F


def conv(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU()
    )


class PlateNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(3, 24, 2), conv(24, 48, 2), conv(48, 48))
        self.trunk = nn.Sequential(conv(48, 64, 2), conv(64, 80), conv(80, 80), conv(80, 64))
        self.head = nn.Sequential(conv(112, 64), conv(64, 48), nn.Conv2d(48, 16, 1))
        # objectness, signed team logit, six classes, four XY offsets / 32
        nn.init.constant_(self.head[-1].bias[0], -4.0)

    def forward(self, x):
        x = self.stem(x)
        context = F.interpolate(self.trunk(x), scale_factor=2.0, mode="nearest")
        return self.head(torch.cat([x, context], 1))


def decode(y, k=48):
    _, _, _h, w = y.shape
    score = torch.sigmoid(y[:, :1])
    peaks = score * (F.max_pool2d(score, 3, 1, 1) == score)
    values, indices = peaks.flatten(1).topk(k)
    rows = y.flatten(2).transpose(1, 2).gather(1, indices.unsqueeze(2).expand(-1, -1, 16)).float()
    ctr = torch.stack((indices % w, indices // w), -1) * 4.0
    q = rows[:, :, 8:].reshape(-1, k, 4, 2) * 32 + ctr.unsqueeze(2)
    return torch.cat(
        [q.flatten(2), rows[:, :, 1:2], values.unsqueeze(2), rows[:, :, 2:8].softmax(-1)], 2
    )
