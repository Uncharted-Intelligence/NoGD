#!/usr/bin/env python3
"""Render an X-ready HD MP4 (1280x1024, crisp 2x nearest-neighbor + sleek header)
from a raw 640x480 authentic Icy Tower v1.5.1 gameplay capture.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_header_png(out_png: Path, title_left: str, subtitle_left: str, badge_right: str) -> None:
    w, h = 1280, 64
    im = Image.new("RGB", (w, h), (13, 17, 23))
    draw = ImageDraw.Draw(im)

    # Subtle bottom accent border
    draw.rectangle([0, h - 2, w, h], fill=(56, 189, 248))

    f_title = _load_font(22, bold=True)
    f_sub = _load_font(16, bold=False)
    f_badge = _load_font(15, bold=True)

    # Left title + subtitle
    draw.text((22, 10), title_left, fill=(56, 189, 248), font=f_title)
    draw.text((22, 37), subtitle_left, fill=(203, 213, 225), font=f_sub)

    # Right pill badge
    bbox = draw.textbbox((0, 0), badge_right, font=f_badge)
    bw = bbox[2] - bbox[0]
    bh = bbox[3] - bbox[1]
    px0 = w - bw - 48
    py0 = (h - (bh + 18)) // 2
    px1 = w - 20
    py1 = py0 + bh + 18
    draw.rounded_rectangle([px0, py0, px1, py1], radius=10, fill=(23, 37, 56), outline=(56, 189, 248), width=1)
    draw.text((px0 + 14, py0 + 8), badge_right, fill=(224, 242, 254), font=f_badge)

    im.save(out_png)


def render_x_mp4(
    raw_mp4: Path,
    out_mp4: Path,
    *,
    trim_end_sec: float | None = None,
    title_left: str = "ICY TOWER v1.5.1  ·  NoGD (!GD) Compiled Neural Network",
    subtitle_left: str = "Zero gradient descent  ·  Zero RL  ·  Zero Python decision code at inference (100% CSR weights)",
    badge_right: str = "64,088 UNITS · 1.97 MB · 245 Hz",
) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    header_png = out_mp4.parent / "_x_header.png"
    _make_header_png(header_png, title_left, subtitle_left, badge_right)

    # Build crisp 1280x1024 composite: 64px header stacked vertically above 2x nearest-neighbor 1280x960 game!
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw_mp4)]
    if trim_end_sec is not None:
        cmd.extend(["-t", f"{trim_end_sec:.2f}"])
    cmd.extend([
        "-i", str(header_png),
        "-filter_complex",
        "[0:v]scale=1280:960:flags=neighbor,pad=1280:1024:0:64:color=0x0d1117[bg];[bg][1:v]overlay=0:0[v]",
        "-map", "[v]",
        "-c:v", "libx264",
        "-profile:v", "high",
        "-level", "4.1",
        "-pix_fmt", "yuv420p",
        "-crf", "18",
        "-preset", "fast",
        "-movflags", "+faststart",
        str(out_mp4),
    ])
    subprocess.run(cmd, check=True)
    try:
        header_png.unlink()
    except Exception:
        pass


def main() -> int:
    ap = argparse.ArgumentParser(description="Build X-ready 1280x1024 HD MP4 from real Icy Tower capture.")
    ap.add_argument("raw_mp4", type=Path)
    ap.add_argument("out_mp4", type=Path)
    ap.add_argument("--trim-end", type=float, default=None, help="Optional max duration in seconds")
    ap.add_argument("--badge", default="64,088 UNITS · 1.97 MB · 245 Hz")
    args = ap.parse_args()
    render_x_mp4(args.raw_mp4, args.out_mp4, trim_end_sec=args.trim_end, badge_right=args.badge)
    sz_mb = args.out_mp4.stat().st_size / (1024 * 1024)
    print(f"Wrote X-ready HD MP4: {args.out_mp4} ({sz_mb:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
