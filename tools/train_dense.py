"""Train the high-compute full-frame model on GPU-resident crops."""

import argparse
import copy
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from armor.network import PlateNet
from tools.prepare import SIDE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3200)
    ap.add_argument("--batch", type=int, default=96)
    args = ap.parse_args()
    torch.manual_seed(627)
    torch.set_num_threads(3)
    dev = "cuda"
    model = PlateNet().to(dev, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    z = np.load(".work/dense.npz")
    images, q, teams, classes = [torch.as_tensor(z[k], device=dev) for k in ["ims", "q", "t", "c"]]
    images = images.permute(0, 3, 1, 2).float() / 255.0
    B = args.batch
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.015, fused=True)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, args.steps, pct_start=0.06)
    axis = torch.arange(SIDE // 4, device=dev) * 4.0
    grid = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1)[None]
    params = [p for p in model.state_dict().values() if p.is_floating_point()]
    averages = [p for p in ema.state_dict().values() if p.is_floating_point()]
    start = perf_counter()
    for step in range(args.steps):
        ids = torch.randint(len(images), (B,), device=dev)
        r = torch.rand(B, 10, device=dev)
        angle = (r[:, 0] - 0.5) * 0.38
        c, s = torch.cos(angle), torch.sin(angle)
        rot = torch.stack([c, s, -s, c], 1).view(B, 2, 2)
        scale = 0.69 + r[:, 1:3] * 0.59
        A = rot * scale[:, None, :]
        delta = (r[:, 3:5] - 0.5) * 0.53
        matrix = torch.cat([A, delta[:, :, None]], 2)
        transformed = F.affine_grid(matrix, (B, 3, SIDE, SIDE), align_corners=False)
        x = F.grid_sample(images[ids], transformed, padding_mode="border", align_corners=False)
        x = x * (0.58 + 0.75 * r[:, 5, None, None, None]) + r[:, 6, None, None, None] * 0.12
        x = x + torch.randn_like(x) * r[:, 7, None, None, None] * 0.036
        x = x.clamp_(0, 1).contiguous(memory_format=torch.channels_last)
        half = (SIDE - 1) / 2
        corners = ((q[ids] - half - delta[:, None, :] * SIDE * 0.5) @ rot) / scale[
            :, None, :
        ] + half
        center = corners.mean(1)
        target = classes[ids]
        valid = (target > 0).float()
        d = ((center[:, None, None, :] - grid) ** 2).sum(-1) / 16.0
        heat = torch.exp(-d * 1.22) * valid[:, None, None]
        weights = torch.exp(-d * 0.91) * valid[:, None, None]
        count = valid.sum().clamp(min=1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x).float().permute(0, 2, 3, 1)
        score = pred[:, :, :, 0]
        # Quality focal loss, plus localization in the neighborhood of the peak.
        error = (score.sigmoid() - heat).square()
        obj = (
            F.binary_cross_entropy_with_logits(score, heat, reduction="none") * error
        ).sum() / count
        coords = pred[:, :, :, 8:].view(B, SIDE // 4, SIDE // 4, 4, 2)
        diff = coords * 32 + grid[:, :, :, None, :] - corners[:, None, None, :, :]
        loc = F.smooth_l1_loss(diff, torch.zeros_like(diff), reduction="none", beta=1).mean(
            (-1, -2)
        )
        loc = (loc * weights).sum() / weights.sum().clamp(min=1)
        cls = (
            -pred[:, :, :, 2:8]
            .log_softmax(-1)
            .gather(
                3,
                (target - 1).clamp(min=0)[:, None, None, None].expand(-1, SIDE // 4, SIDE // 4, 1),
            )
            .squeeze(-1)
        )
        team = F.softplus(-pred[:, :, :, 1] * teams[ids, None, None])
        ident = ((cls + team) * weights).sum() / weights.sum().clamp(min=1)
        loss = obj + 0.21 * loc + ident * 0.68
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            torch._foreach_lerp_(averages, params, max(0.024, 2.0 / (step + 2)))
        if step % 200 == 0 or step == args.steps - 1:
            print(
                step,
                round(perf_counter() - start, 1),
                *[round(float(v.detach()), 4) for v in [obj, loc, ident]],
                flush=True,
            )
            if step:
                torch.save(
                    {k: v.cpu().half() for k, v in ema.state_dict().items()}, "armor/plate.pt"
                )


if __name__ == "__main__":
    main()
