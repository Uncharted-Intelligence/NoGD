"""Crisp classic Icy Tower renderer (PNG / MP4 / GIF) powered by Pillow + ffmpeg.

Renders the 640x480 Icy Tower playfield (80px brick walls + 480px shaft) plus a
40px HUD header bar, 6 altitude-based visual themes (every 100 floors), combo
gauge, live compiled-button indicators, Harold sprite with spin/sparkle trail,
and celebratory combo / HURRY UP! callouts.
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
from typing import Callable

from PIL import Image, ImageDraw, ImageFont

try:
    from .env import FLOOR_H, IcyTowerEnv, SHAFT_W, VIEW_H
    from .obs import extract as extract_obs
except ImportError:
    from env import FLOOR_H, IcyTowerEnv, SHAFT_W, VIEW_H
    from obs import extract as extract_obs

WALL_W = 80
HUD_H = 40
FRAME_W = int(SHAFT_W) + 2 * WALL_W  # 640
FRAME_H = int(VIEW_H) + HUD_H        # 520

# Visual themes cycling every 100 floors:
# (name, bg_top, bg_bot, wall_fill, wall_mortar, plat_body, plat_top, plat_edge, accent)
_THEMES = (
    ("ICE",    (14, 24, 48),  (26, 48, 86),  (58, 68, 92),  (32, 38, 56),  (74, 152, 214), (210, 245, 255), (38, 88, 140), (110, 230, 255)),
    ("STONE",  (24, 28, 36),  (46, 52, 62),  (78, 76, 74),  (42, 40, 38),  (124, 132, 128), (192, 206, 184), (66, 72, 68), (170, 235, 160)),
    ("WOOD",   (36, 22, 16),  (68, 42, 26),  (92, 58, 38),  (50, 30, 18),  (166, 108, 56),  (228, 178, 112), (96, 56, 24), (255, 206, 112)),
    ("MARBLE", (26, 20, 46),  (52, 38, 88),  (86, 78, 108), (48, 42, 64),  (204, 198, 222), (246, 244, 255), (122, 114, 150), (235, 195, 255)),
    ("NEON",   (10, 10, 22),  (24, 14, 44),  (34, 30, 56),  (16, 14, 30),  (46, 36, 84),    (72, 252, 238),  (225, 62, 195), (255, 92, 220)),
    ("GOLD",   (40, 22, 12),  (78, 44, 16),  (108, 76, 34), (58, 38, 14),  (212, 164, 44),  (255, 240, 148), (132, 88, 18), (255, 232, 96)),
)


def _load_font(size: int):
    for path in (
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


class TowerRenderer:
    """Fast PIL renderer for Icy Tower frames."""

    def __init__(self, badge_text: str = "NOGD WEIGHTS (0 GD)"):
        self.badge_text = badge_text
        self.font_hud = _load_font(14)
        self.font_sm = _load_font(11)
        self.font_med = _load_font(16)
        self.font_big = _load_font(30)
        self._bg_cache: dict[int, Image.Image] = {}

    def _theme_idx(self, cam_y: float) -> int:
        floor = max(0, int((cam_y + VIEW_H * 0.5) // FLOOR_H))
        return min(len(_THEMES) - 1, floor // 100)

    def _backdrop(self, theme_idx: int) -> Image.Image:
        if theme_idx not in self._bg_cache:
            _, bg_top, bg_bot, _, _, _, _, _, _ = _THEMES[theme_idx]
            img = Image.new("RGB", (FRAME_W, FRAME_H), (14, 18, 28))
            draw = ImageDraw.Draw(img)
            # Top HUD bar
            draw.rectangle([0, 0, FRAME_W, HUD_H - 1], fill=(16, 20, 32))
            draw.line([0, HUD_H - 1, FRAME_W, HUD_H - 1], fill=(70, 88, 122), width=2)
            # Shaft vertical gradient
            h = int(VIEW_H)
            for row in range(h):
                t = row / max(1, h - 1)
                c = tuple(int(bg_top[i] * (1.0 - t) + bg_bot[i] * t) for i in range(3))
                draw.line([WALL_W, HUD_H + row, WALL_W + int(SHAFT_W) - 1, HUD_H + row], fill=c)
            # Subtle tower background stone arch / vertical column stripes
            for sx in range(WALL_W + 48, WALL_W + int(SHAFT_W), 96):
                draw.line([sx, HUD_H, sx, FRAME_H], fill=tuple(min(255, v + 8) for v in bg_top), width=2)
            self._bg_cache[theme_idx] = img
        return self._bg_cache[theme_idx].copy()

    def _draw_walls(self, draw: ImageDraw.ImageDraw, cam_y: float, theme: tuple) -> None:
        _, _, _, wall_fill, mortar, _, _, _, accent = theme
        brick_h = 24
        brick_w = 40
        y_off = int(cam_y) % (brick_h * 2)

        # Left and right wall fills
        draw.rectangle([0, HUD_H, WALL_W - 1, FRAME_H - 1], fill=wall_fill)
        draw.rectangle([FRAME_W - WALL_W, HUD_H, FRAME_W - 1, FRAME_H - 1], fill=wall_fill)

        # Scrolling brick lines
        for row_idx in range(-2, int(VIEW_H // brick_h) + 3):
            y_scr = HUD_H + row_idx * brick_h + y_off
            if HUD_H <= y_scr < FRAME_H:
                draw.line([0, y_scr, WALL_W - 1, y_scr], fill=mortar, width=2)
                draw.line([FRAME_W - WALL_W, y_scr, FRAME_W - 1, y_scr], fill=mortar, width=2)
            stagger = (brick_w // 2) if (row_idx % 2 == 0) else 0
            y0 = max(HUD_H, y_scr)
            y1 = min(FRAME_H - 1, y_scr + brick_h)
            if y0 < y1:
                for bx in range(stagger, WALL_W, brick_w):
                    draw.line([bx, y0, bx, y1], fill=mortar, width=2)
                    draw.line([FRAME_W - WALL_W + bx, y0, FRAME_W - WALL_W + bx, y1], fill=mortar, width=2)

        # Crisp inner shaft borders
        draw.line([WALL_W - 2, HUD_H, WALL_W - 2, FRAME_H], fill=accent, width=3)
        draw.line([FRAME_W - WALL_W + 1, HUD_H, FRAME_W - WALL_W + 1, FRAME_H], fill=accent, width=3)

    def _world_to_screen_y(self, wy: float, cam_y: float) -> float:
        return HUD_H + VIEW_H - (wy - cam_y)

    def _draw_platforms(self, draw: ImageDraw.ImageDraw, env: IcyTowerEnv, theme: tuple) -> None:
        _, _, _, _, _, body, top, edge, accent = theme
        lo_f = max(0, int(env.cam_y // FLOOR_H) - 1)
        hi_f = int((env.cam_y + VIEW_H) // FLOOR_H) + 1
        env._ensure_floor(hi_f)

        for f in range(lo_f, hi_f + 1):
            p = env._platforms[f]
            sy = self._world_to_screen_y(p.y, env.cam_y)
            if sy < HUD_H - 20 or sy > FRAME_H + 20:
                continue
            sx0 = WALL_W + int(round(p.x0))
            sx1 = WALL_W + int(round(p.x1))
            sy_i = int(round(sy))
            is_milestone = (f % 100 == 0)
            plat_h = 16 if is_milestone else 14
            b_col = (242, 198, 72) if (is_milestone and f > 0) else body
            t_col = (255, 250, 210) if (is_milestone and f > 0) else top

            # Drop shadow
            draw.rectangle([sx0 + 2, sy_i + 3, sx1 + 2, sy_i + plat_h + 2], fill=(8, 12, 22))
            # Main platform block
            draw.rounded_rectangle([sx0, sy_i, sx1, sy_i + plat_h], radius=4, fill=b_col, outline=edge, width=2)
            # Frost/highlight top cap
            draw.rectangle([sx0 + 2, sy_i + 1, sx1 - 2, sy_i + 5], fill=t_col)
            # Small icicle/block notch details
            for nx in range(sx0 + 16, sx1 - 12, 24):
                draw.line([nx, sy_i + 6, nx, sy_i + plat_h - 2], fill=edge, width=1)

            # Floor sign every 10th floor
            if f > 0 and (f % 10 == 0):
                cx = (sx0 + sx1) // 2
                label = str(f)
                bw = max(28, 9 * len(label) + 10)
                draw.rounded_rectangle(
                    [cx - bw // 2, sy_i + 1, cx + bw // 2, sy_i + 15],
                    radius=3,
                    fill=(24, 30, 44),
                    outline=accent if is_milestone else (210, 220, 236),
                    width=1,
                )
                draw.text((cx, sy_i + 8), label, fill=(255, 242, 145) if is_milestone else (238, 246, 255),
                          font=self.font_sm, anchor="mm")

    def _draw_harold(self, draw: ImageDraw.ImageDraw, env: IcyTowerEnv) -> None:
        # Sparkle trail during combos / super jumps / wall bounces
        for i, (tx, ty, glow) in enumerate(env.trail[:-1]):
            if not glow and abs(env.vx) < 5.5:
                continue
            sx = WALL_W + tx
            sy = self._world_to_screen_y(ty, env.cam_y) - 14
            if HUD_H + 4 < sy < FRAME_H - 4:
                r = 2 + (i // 3)
                col = (255, 220, 96) if env.combo_active else (120, 238, 255)
                draw.ellipse([sx - r, sy - r, sx + r, sy + r], fill=col)

        cx = WALL_W + env.px
        feet_y = self._world_to_screen_y(env.py, env.cam_y)
        if feet_y < HUD_H - 30 or feet_y > FRAME_H + 36:
            return

        # Slight lean/spin animation
        lean = max(-4.0, min(4.0, env.vx * 0.45))
        if env.spin_timer > 0 and not env.grounded:
            angle = env.spin_timer * 0.55
            bob_x = math.cos(angle) * 3.0
            bob_y = math.sin(angle) * 2.0
            aura_r = 18
            draw.ellipse(
                [cx - aura_r, feet_y - 16 - aura_r, cx + aura_r, feet_y - 16 + aura_r],
                outline=(255, 228, 108) if env.combo_active else (110, 238, 255),
                width=2,
            )
        else:
            bob_x, bob_y = 0.0, 0.0

        # Shoes
        shoe_col = (44, 48, 62)
        draw.ellipse([cx - 10, feet_y - 6, cx - 1, feet_y + 1], fill=shoe_col, outline=(230, 235, 245))
        draw.ellipse([cx + 1, feet_y - 6, cx + 10, feet_y + 1], fill=shoe_col, outline=(230, 235, 245))

        # Hoodie torso
        body_x = cx + lean * 0.5 + bob_x * 0.5
        body_y = feet_y - 15 + bob_y * 0.5
        hoodie = (48, 178, 128) if not env.combo_active else (246, 134, 48)
        draw.rounded_rectangle(
            [body_x - 10, body_y - 7, body_x + 10, body_y + 9],
            radius=5,
            fill=hoodie,
            outline=(18, 28, 34),
            width=2,
        )

        # Head
        hx = cx + lean + bob_x
        hy = feet_y - 26 + bob_y
        draw.ellipse([hx - 9, hy - 8, hx + 9, hy + 8], fill=(255, 224, 188), outline=(24, 24, 30), width=2)

        # Eyes looking in movement direction
        eye_dx = 3 if env.facing >= 0 else -3
        draw.ellipse([hx + eye_dx - 3, hy - 2, hx + eye_dx - 1, hy + 1], fill=(20, 22, 32))
        draw.ellipse([hx + eye_dx + 1, hy - 2, hx + eye_dx + 3, hy + 1], fill=(20, 22, 32))

        # Iconic tall striped Icy Tower beanie + pom-pom
        draw.polygon(
            [(hx - 10, hy - 3), (hx + 10, hy - 3), (hx + 6 - lean * 0.4, hy - 18), (hx - 6 - lean * 0.4, hy - 18)],
            fill=(32, 196, 114),
            outline=(18, 26, 30),
        )
        draw.line([hx - 8, hy - 9, hx + 8, hy - 9], fill=(255, 224, 72), width=3)
        draw.ellipse([hx - 4 - lean * 0.4, hy - 23, hx + 4 - lean * 0.4, hy - 15], fill=(255, 232, 92), outline=(18, 26, 30))

    def _draw_side_widgets(self, draw: ImageDraw.ImageDraw, env: IcyTowerEnv, buttons: tuple) -> None:
        # Left wall: Combo Gauge
        gx0, gx1 = 16, 64
        gy0, gy1 = HUD_H + 44, HUD_H + 250
        draw.rounded_rectangle([gx0 - 4, gy0 - 24, gx1 + 4, gy1 + 36], radius=6, fill=(16, 20, 32), outline=(88, 102, 134), width=2)
        draw.text(((gx0 + gx1) // 2, gy0 - 12), "COMBO", fill=(210, 225, 245), font=self.font_sm, anchor="mm")
        draw.rectangle([gx0 + 10, gy0, gx1 - 10, gy1], fill=(28, 34, 52), outline=(72, 84, 112), width=1)
        if env.combo_active and env.combo_timer > 0:
            frac = min(1.0, max(0.0, env.combo_timer / 180.0))
            fill_h = int((gy1 - gy0 - 2) * frac)
            bar_col = (255, 92, 188) if env.combo_floors >= 35 else ((255, 210, 72) if env.combo_floors >= 15 else (76, 232, 255))
            if fill_h > 0:
                draw.rectangle([gx0 + 11, gy1 - 1 - fill_h, gx1 - 11, gy1 - 1], fill=bar_col)
            draw.text(((gx0 + gx1) // 2, gy1 + 18), f"{env.combo_floors}F", fill=bar_col, font=self.font_med, anchor="mm")
        else:
            draw.text(((gx0 + gx1) // 2, gy1 + 18), "0F", fill=(116, 128, 152), font=self.font_sm, anchor="mm")

        # Left wall lower: Speed indicator
        sy0 = HUD_H + 310
        draw.rounded_rectangle([12, sy0, 68, sy0 + 70], radius=6, fill=(16, 20, 32), outline=(88, 102, 134), width=2)
        draw.text((40, sy0 + 14), "SPEED", fill=(185, 200, 225), font=self.font_sm, anchor="mm")
        spd_col = (255, 100, 100) if env.speed_level >= 4 else ((255, 214, 96) if env.speed_level >= 2 else (130, 232, 170))
        draw.text((40, sy0 + 40), f"L{env.speed_level}", fill=spd_col, font=self.font_med, anchor="mm")
        draw.text((40, sy0 + 58), f"{env.scroll_vy:.2f}", fill=(160, 175, 200), font=self.font_sm, anchor="mm")

        # Right wall: Live compiled network button outputs (L, R, JMP)
        rx0 = FRAME_W - WALL_W + 10
        ry0 = HUD_H + 44
        draw.rounded_rectangle([rx0, ry0, FRAME_W - 10, ry0 + 160], radius=6, fill=(16, 20, 32), outline=(88, 102, 134), width=2)
        draw.text((FRAME_W - WALL_W // 2, ry0 + 14), "NET OUT", fill=(195, 215, 240), font=self.font_sm, anchor="mm")
        labels = ("LEFT", "RIGHT", "JUMP")
        for idx, (lbl, val) in enumerate(zip(labels, buttons)):
            by = ry0 + 34 + idx * 40
            on = val > 0.5
            fill = (82, 224, 156) if on else (30, 36, 52)
            txt = (12, 20, 24) if on else (130, 144, 170)
            draw.rounded_rectangle([rx0 + 6, by, FRAME_W - 16, by + 28], radius=4, fill=fill, outline=(90, 108, 138))
            draw.text((FRAME_W - WALL_W // 2, by + 14), lbl, fill=txt, font=self.font_sm, anchor="mm")

        # Right wall lower: Stats
        ry1 = HUD_H + 240
        draw.rounded_rectangle([rx0, ry1, FRAME_W - 10, ry1 + 140], radius=6, fill=(16, 20, 32), outline=(88, 102, 134), width=2)
        draw.text((FRAME_W - WALL_W // 2, ry1 + 16), "BOUNCE", fill=(160, 185, 215), font=self.font_sm, anchor="mm")
        draw.text((FRAME_W - WALL_W // 2, ry1 + 36), str(env.wall_bounces), fill=(120, 232, 255), font=self.font_med, anchor="mm")
        draw.text((FRAME_W - WALL_W // 2, ry1 + 66), "BEST", fill=(160, 185, 215), font=self.font_sm, anchor="mm")
        draw.text((FRAME_W - WALL_W // 2, ry1 + 86), f"{env.best_combo}F", fill=(255, 216, 92), font=self.font_med, anchor="mm")
        draw.text((FRAME_W - WALL_W // 2, ry1 + 114), f"T {env.ticks // 60}s", fill=(180, 195, 215), font=self.font_sm, anchor="mm")

    def _draw_overlays(self, draw: ImageDraw.ImageDraw, env: IcyTowerEnv) -> None:
        # Top HUD text
        left_txt = f"ICY TOWER  SEED {env.seed}  FLR {env.max_floor:3d}  SCORE {env.score:,}"
        draw.text((12, HUD_H // 2), left_txt, fill=(255, 228, 106), font=self.font_hud, anchor="lm")
        draw.text((FRAME_W - 12, HUD_H // 2), self.badge_text, fill=(140, 235, 255), font=self.font_hud, anchor="rm")

        # Celebratory combo callout
        cx = WALL_W + int(SHAFT_W) // 2
        if env.callout_timer > 0 and env.last_callout:
            cy = HUD_H + 88
            msg = f"{env.last_callout} (+{env.last_callout_floors}F)"
            draw.text((cx + 2, cy + 2), msg, fill=(10, 12, 20), font=self.font_big, anchor="mm")
            draw.text((cx, cy), msg, fill=(255, 232, 88), font=self.font_big, anchor="mm")

        # HURRY UP! alert
        if env.hurry_timer > 0 and (env.hurry_timer // 6) % 2 == 0:
            cy = HUD_H + 140
            draw.text((cx + 2, cy + 2), "HURRY UP!", fill=(20, 8, 8), font=self.font_big, anchor="mm")
            draw.text((cx, cy), "HURRY UP!", fill=(255, 86, 86), font=self.font_big, anchor="mm")

    def render_frame(self, env: IcyTowerEnv, buttons: tuple = (0.0, 0.0, 0.0)) -> Image.Image:
        tidx = self._theme_idx(env.cam_y)
        theme = _THEMES[tidx]
        img = self._backdrop(tidx)
        draw = ImageDraw.Draw(img)
        self._draw_platforms(draw, env, theme)
        self._draw_harold(draw, env)
        self._draw_walls(draw, env.cam_y, theme)
        self._draw_side_widgets(draw, env, buttons)
        self._draw_overlays(draw, env)
        return img


def record_episode(
    seed: int,
    step_fn: Callable[[tuple], tuple],
    output_mp4: Path,
    *,
    output_gif: Path | None = None,
    max_ticks: int = 4800,
    fps: int = 60,
    badge_text: str = "NOGD WEIGHTS (0 GD)",
    gif_seconds: float = 18.0,
    gif_fps: int = 20,
    keyframe_png: Path | None = None,
) -> dict:
    """Run an episode using `step_fn(obs_vec) -> (left, right, jump)` and encode MP4 (and optional GIF)."""
    output_mp4 = Path(output_mp4)
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    env = IcyTowerEnv(seed=seed, max_ticks=max_ticks)
    renderer = TowerRenderer(badge_text=badge_text)

    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{FRAME_W}x{FRAME_H}",
        "-framerate", str(fps), "-i", "pipe:0",
        "-c:v", "libx264", "-preset", "fast", "-crf", "21",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(output_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    best_frame_img = None
    best_frame_score = -1
    try:
        snap = env.visible_snapshot()
        while not env.done:
            obs = extract_obs(snap)
            buttons = step_fn(obs)
            frame = renderer.render_frame(env, buttons)
            proc.stdin.write(frame.tobytes())
            # Capture an action-packed keyframe (prefer active combo or high floor midair)
            if keyframe_png is not None:
                interest = env.max_floor + (60 if env.combo_active else 0) + (40 if env.callout_timer > 0 else 0)
                if env.ticks >= 240 and interest > best_frame_score:
                    best_frame_score = interest
                    best_frame_img = frame
            snap = env.step(buttons)
        # Hold final frame briefly (1.5s)
        final_frame = renderer.render_frame(env, (0.0, 0.0, 0.0))
        final_bytes = final_frame.tobytes()
        for _ in range(fps):
            proc.stdin.write(final_bytes)
    finally:
        proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed writing {output_mp4}")

    if keyframe_png is not None and best_frame_img is not None:
        keyframe_png = Path(keyframe_png)
        keyframe_png.parent.mkdir(parents=True, exist_ok=True)
        best_frame_img.save(keyframe_png)

    if output_gif is not None:
        output_gif = Path(output_gif)
        output_gif.parent.mkdir(parents=True, exist_ok=True)
        vf = (
            f"fps={gif_fps},scale=480:-1:flags=lanczos,"
            "split[s0][s1];[s0]palettegen=max_colors=128:stats_mode=diff[p];"
            "[s1][p]paletteuse=dither=bayer:bayer_scale=3"
        )
        subprocess.run(
            [
                "ffmpeg", "-v", "error", "-y",
                "-t", str(gif_seconds),
                "-i", str(output_mp4),
                "-vf", vf,
                str(output_gif),
            ],
            check=True,
        )

    info = env.summary()
    info["mp4"] = str(output_mp4)
    info["mp4_mb"] = round(output_mp4.stat().st_size / (1024 * 1024), 2)
    if output_gif is not None and output_gif.exists():
        info["gif"] = str(output_gif)
        info["gif_mb"] = round(output_gif.stat().st_size / (1024 * 1024), 2)
    if keyframe_png is not None and keyframe_png.exists():
        info["keyframe_png"] = str(keyframe_png)
    return info
