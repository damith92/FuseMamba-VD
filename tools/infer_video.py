#!/usr/bin/env python3
"""Run FuseMamba-VD inference on a single video."""

from __future__ import annotations

import argparse
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from decord import VideoReader, cpu
from timm.models import create_model
from torchvision.transforms import CenterCrop, Normalize, Resize

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from models import *  # noqa: F401,F403 - register timm models


def load_checkpoint(model: torch.nn.Module, checkpoint_path: str, model_key: str = "model|module|state_dict") -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = None
    if isinstance(checkpoint, dict):
        for key in model_key.split("|"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                state_dict = checkpoint[key]
                break
    if state_dict is None:
        state_dict = checkpoint
    cleaned = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[7:]
        if key.startswith("backbone."):
            key = key[9:]
        if key.startswith("encoder."):
            key = key[8:]
        cleaned[key] = value
    msg = model.load_state_dict(cleaned, strict=False)
    print(msg)


def sample_video(video_path: str, num_frames: int, input_size: int) -> torch.Tensor:
    vr = VideoReader(video_path, num_threads=1, ctx=cpu(0))
    if len(vr) == 0:
        raise RuntimeError(f"Could not read frames from {video_path}")
    indices = np.linspace(0, len(vr) - 1, num_frames).round().astype(np.int64)
    frames = vr.get_batch(indices).asnumpy()  # T H W C, RGB
    tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    transform = torch.nn.Sequential(
        Resize(input_size, antialias=True),
        CenterCrop((input_size, input_size)),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    )
    tensor = transform(tensor)
    return tensor.permute(1, 0, 2, 3).unsqueeze(0)  # 1 C T H W


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-video FuseMamba-VD inference")
    parser.add_argument("--video", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", default="fusemamba_vd_middle")
    parser.add_argument("--num-frames", type=int, default=64)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--tubelet-size", type=int, default=1)
    parser.add_argument("--num-classes", type=int, default=2)
    parser.add_argument("--labels", nargs="+", default=["non_violent", "violent"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    model = create_model(
        args.model,
        pretrained=False,
        num_classes=args.num_classes,
        img_size=args.input_size,
        kernel_size=args.tubelet_size,
        num_frames=args.num_frames,
        fc_drop_rate=0.5,
    )
    load_checkpoint(model, args.checkpoint)
    model.to(device).eval()
    video = sample_video(args.video, args.num_frames, args.input_size).to(device)
    with torch.no_grad():
        logits = model(video)
        probs = F.softmax(logits, dim=-1)[0].detach().cpu().numpy()
    pred = int(probs.argmax())
    label = args.labels[pred] if pred < len(args.labels) else str(pred)
    print(f"prediction={label}")
    for idx, prob in enumerate(probs):
        name = args.labels[idx] if idx < len(args.labels) else str(idx)
        print(f"{name}: {prob:.6f}")


if __name__ == "__main__":
    main()
