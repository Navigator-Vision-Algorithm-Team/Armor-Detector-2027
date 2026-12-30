"""Train an Ultralytics YOLOv8n-pose network with six classes and four keypoints."""

import argparse
import copy
import time

import numpy as np
import torch
from torch.nn import functional as F
from ultralytics.nn.tasks import PoseModel
from ultralytics.utils import DEFAULT_CFG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2600)
    args = ap.parse_args()
    torch.manual_seed(281)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    model = PoseModel("yolov8n-pose.yaml", nc=6, data_kpt_shape=[4, 2], verbose=False).cuda()
    model.args = copy.deepcopy(DEFAULT_CFG)
    model.args.cls = 0.85
    model.train()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), weight_decay=0.002, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.00185, args.steps, pct_start=0.08)
    z = np.load(".work/dense.npz")
    imgs = torch.as_tensor(z["ims"], device="cuda").float().permute(0, 3, 1, 2) / 255
    quad = torch.as_tensor(z["q"], device="cuda")
    labels = torch.as_tensor(z["c"], device="cuda")
    params = [p for p in model.state_dict().values() if p.is_floating_point()]
    avg = [p for p in ema.state_dict().values() if p.is_floating_point()]
    B = 96
    rows = torch.arange(B, device="cuda")
    quadrant = torch.stack([rows % 2, (rows // 2) % 2], 1).float()[:, None, :]
    tic = time.perf_counter()
    for step in range(args.steps):
        idx = torch.randint(len(imgs), (B,), device="cuda")
        u = torch.rand(B, 10, device="cuda")
        angle = (u[:, 0] - 0.5) * 0.34
        c = angle.cos()
        s = angle.sin()
        rotation = torch.stack([c, s, -s, c], 1).view(B, 2, 2)
        scale = 0.80 + 0.62 * u[:, 1:3]
        offset = (u[:, 3:5] - 0.5) * 0.55
        aff = torch.cat([rotation * scale[:, None, :], offset[:, :, None]], 2)
        grid = F.affine_grid(aff, (B, 3, 128, 128), align_corners=False)
        a = F.grid_sample(imgs[idx], grid, padding_mode="reflection", align_corners=False)
        a = a * (0.63 + 0.65 * u[:, 5, None, None, None]) + u[:, 6, None, None, None] * 0.095
        a = (a + torch.randn_like(a) * 0.019).clamp_(0, 1)
        a = a.reshape(-1, 2, 2, 3, 128, 128).permute(0, 3, 1, 4, 2, 5).reshape(-1, 3, 256, 256)
        q = ((quad[idx] - 55.5 - offset[:, None, :] * 56) @ rotation) / scale[
            :, None, :
        ] / 112 + 0.5
        q = (q + quadrant) * 0.5
        good = labels[idx] > 0
        q = q[good]
        lo, hi = q.amin(1), q.amax(1)
        boxes = torch.cat([0.5 * (lo + hi), (hi - lo) * 1.12], 1).clamp(0, 1)
        batch = {
            "batch_idx": (rows[good] // 4).float(),
            "cls": (labels[idx][good] - 1).float(),
            "bboxes": boxes,
            "keypoints": q,
            "img": a,
        }
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(a)
        loss, detail = model.loss(batch, ([b.float() for b in pred[0]], pred[1].float()))
        opt.zero_grad(set_to_none=True)
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg, params, max(0.025, 2 / (step + 2)))
        if step % 200 == 0 or step == args.steps - 1:
            print(step, round(time.perf_counter() - tic, 2), detail.tolist(), flush=True)
            if step:
                torch.save(
                    {k: v.cpu().half() for k, v in ema.state_dict().items()}, "armor/yolov8n_rm.pt"
                )


if __name__ == "__main__":
    main()
