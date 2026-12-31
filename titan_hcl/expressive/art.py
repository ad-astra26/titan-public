"""expressive/art.py Uses Pillow to generate procedural art seeded by epoch hashes. V2.0: Resolution scaling, NFT
composite rendering, RGBA support.
"""
import math
import hashlib
import logging
import os
import random
import time

import numpy as np
from PIL import Image, ImageDraw

from titan_hcl.expressive.his_brush import LEVERS, paint

logger = logging.getLogger(__name__)


class ProceduralArtGen:
    """Generates abstract, procedurally generated artwork reflecting the agent's internal state using the Pillow
    library.
    """

    def __init__(self, output_dir="./art_exports"):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

    def paint_what_he_feels(self, levers, details: bytes, style: str = "flow_field") -> str:
        """A picture that is wholly of his state (richer pictures), in one of his styles (`his_brush.STYLES`). -> its
        path
        """
        mark = hashlib.sha256(details + np.asarray(levers, "<f8").tobytes()).hexdigest()
        filepath = os.path.join(self.output_dir, f"felt_{style}_{mark[:16]}.jpg")
        paint(style, levers, int(mark, 16)).save(filepath, quality=92)
        logger.info("Painted what he feels: %s (%s)", filepath, " ".join(f"{k}={v:.2f}" for k, v in zip(LEVERS, levers)))
        return filepath

    def generate_flow_field(
        self, state_root: str, age_nodes: int, avg_intensity: int,
        return_image: bool = False,
        resolution: int = 512, num_particles: int = 0,
        felt: dict | None = None,
    ):
        """Generate a Flow Field reflecting Titan's felt state."""
        random.seed(state_root)
        width = height = resolution

        _sh = hashlib.sha256(state_root.encode()).hexdigest()
        seed_val = int(_sh[0:8], 16) / 100000.0                     # base flow-field phase
        field_rot = (int(_sh[8:16], 16) % 360) * math.pi / 180.0    # global flow rotation
        warp_x = 0.6 + (int(_sh[16:24], 16) % 1000) / 1000.0 * 1.3  # 0.6..1.9× x-frequency
        warp_y = 0.6 + (int(_sh[24:32], 16) % 1000) / 1000.0 * 1.3  # 0.6..1.9× y-frequency
        hue_rotation = float(int(_sh[32:40], 16) % 360)             # palette spread (neutral days)
        warp_amp = 18.0 + (int(_sh[48:56], 16) % 1000) / 1000.0 * 40.0     # 18..58 px
        warp_freq = 0.004 + (int(_sh[56:64], 16) % 1000) / 1000.0 * 0.014  # 0.004..0.018
        n_vortices = 3 + (int(_sh[40:48], 16) % 5)                  # 3..7 swirl centers
        vortices = [
            (random.uniform(0, width), random.uniform(0, height),
             1.0 if random.random() < 0.5 else -1.0,                # spin direction
             random.uniform(1.3, 2.8))                              # swirl strength (dominant)
            for _ in range(n_vortices)
        ]

        # Auto-scaled base density/length (complexity from age_nodes).
        base_particles = num_particles if num_particles > 0 else min(5000, 100 + (age_nodes * 20))

        # ── render controls — felt-driven (P7) or the legacy 1-10 palette ──
        fp = None
        if felt is not None:
            from titan_hcl.expressive.felt_palette import (
                felt_to_render_params, normalize_felt,
            )
            canon = normalize_felt(felt)
            if canon is not None:
                fp = felt_to_render_params(canon, hue_rotation_deg=hue_rotation)
        if fp is not None:
            bg_color = fp["bg_color"]
            line_color_base = fp["line_color"]
            particles = min(5000, int(base_particles * fp["particle_mult"]))
            steps = fp["steps"]
            freq = fp["turbulence_freq"]
            turb_amp = fp["turbulence_amp"]
            order = fp["order"]
            jitter = fp["jitter"]
        else:
            # Legacy palette (felt unavailable) — byte-identical to the pre-P7 path.
            if avg_intensity >= 8:
                bg_color, line_color_base = (15, 5, 5), (200, 50, 50)
            elif avg_intensity <= 3:
                bg_color, line_color_base = (5, 10, 20), (50, 150, 200)
            else:
                bg_color, line_color_base = (10, 10, 15), (100, 200, 100)
            particles = base_particles
            steps = min(100, 20 + int(age_nodes / 2))
            freq, turb_amp, order, jitter = 0.01, 1.0, 1.0, 20

        img = Image.new("RGB", (width, height), color=bg_color)
        draw = ImageDraw.Draw(img)

        # Scale step length with resolution
        step_len = max(1.0, resolution / 256.0)

        for _ in range(particles):
            x = random.randint(0, width)
            y = random.randint(0, height)

            for _ in range(steps):
                # domain warp first — bend the lattice so the base flow is organic,
                # not a square grid (seed-driven turbulent coordinate displacement).
                wx = x + warp_amp * math.sin(y * warp_freq + field_rot)
                wy = y + warp_amp * math.cos(x * warp_freq + seed_val)
                angle = (
                    math.sin(wx * freq * warp_x + seed_val)
                    * math.cos(wy * freq * warp_y + seed_val)
                    * math.pi * 2 * turb_amp
                ) + field_rot
                # seed-placed swirl vortices (dominant strength, wide radius) warp
                # the base field into a unique composition per entry.
                for cx, cy, spin, vstr in vortices:
                    dx, dy = x - cx, y - cy
                    angle += spin * vstr * math.atan2(dy, dx) * (
                        24000.0 / (dx * dx + dy * dy + 24000.0))
                if order < 1.0:    # coherence < 1 → fragment the flow (felt path)
                    angle += random.uniform(-1.0, 1.0) * (1.0 - order) * math.pi
                x_next = x + math.cos(angle) * step_len
                y_next = y + math.sin(angle) * step_len

                c = (
                    max(0, min(255, line_color_base[0] + random.randint(-jitter, jitter))),
                    max(0, min(255, line_color_base[1] + random.randint(-jitter, jitter))),
                    max(0, min(255, line_color_base[2] + random.randint(-jitter, jitter))),
                )
                draw.line([(x, y), (x_next, y_next)], fill=c, width=1)
                x, y = x_next, y_next

        if return_image:
            return img

        import re as _re
        _safe_root = _re.sub(r"[^A-Za-z0-9_-]", "_", state_root)[:24]
        filepath = os.path.join(
            self.output_dir,
            f"flow_meditation_{_safe_root}_{int(time.time())}.jpg",
        )
        img.save(filepath, quality=90)
        logger.info("Generated emotional Flow Field: %s", filepath)
        return filepath

    def generate_l_system_tree(
        self, tx_signature: str, total_nodes: int, beliefs_strength: int,
        resolution: int = 512, return_image: bool = False,
    ):
        """Generate a Botanical L-System tree representing the daily Rebirth."""
        random.seed(tx_signature)
        width = height = resolution
        img = Image.new("RGB", (width, height), color=(10, 12, 10))
        draw = ImageDraw.Draw(img)

        scale = resolution / 512.0

        iterations = max(3, min(6, 1 + int(total_nodes / 50)))
        thickness = max(1, min(int(10 * scale), int(beliefs_strength / 20 * scale)))
        # Hash the seed first so any input works (a base58 pubkey is NOT hex —
        # int("…DihY", 16) raised ValueError during the genesis First Sight).
        angle_spread = 15 + (
            int(hashlib.md5(tx_signature.encode()).hexdigest()[-4:], 16) % 30)

        def draw_branch(x, y, angle, length, depth, current_thickness):
            if depth == 0:
                return

            x_end = x + math.cos(math.radians(angle)) * length
            y_end = y + math.sin(math.radians(angle)) * length

            color = (
                max(0, min(255, 50 + (depth * 20))),
                max(0, min(255, 150 + random.randint(-20, 50))),
                max(0, min(255, 50 + (depth * 10))),
            )

            draw.line([(x, y), (x_end, y_end)], fill=color, width=current_thickness)

            new_length = length * 0.75
            draw_branch(x_end, y_end, angle - angle_spread, new_length, depth - 1, max(1, current_thickness - 1))
            draw_branch(x_end, y_end, angle + angle_spread, new_length, depth - 1, max(1, current_thickness - 1))
            if random.random() > 0.5:
                draw_branch(x_end, y_end, angle, new_length * 0.6, depth - 1, max(1, current_thickness - 1))

        base_length = (100 + random.randint(-20, 20)) * scale
        draw_branch(width / 2, height - int(20 * scale), -90, base_length, iterations, max(1, thickness))

        if return_image:
            return img

        filepath = os.path.join(self.output_dir, f"tree_rebirth_{tx_signature[:8]}.jpg")
        img.save(filepath, quality=90)
        logger.info("Generated digital botanical tree: %s", filepath)
        return filepath

    def generate_nft_composite(
        self, state_root: str, age_nodes: int, avg_intensity: int,
        tree_path: str, resolution: int = 2048,
    ) -> str:
        """Render a high-res RGBA composite for NFT minting: Flow field aura (60% opacity background) + L-system tree
        (100% foreground).
        """
        # Generate flow field as RGBA background layer
        random.seed(state_root)
        width = height = resolution

        if avg_intensity >= 8:
            bg_color = (15, 5, 5, 255)
            line_color_base = (200, 50, 50)
        elif avg_intensity <= 3:
            bg_color = (5, 10, 20, 255)
            line_color_base = (50, 150, 200)
        else:
            bg_color = (10, 10, 15, 255)
            line_color_base = (100, 200, 100)

        aura = Image.new("RGBA", (width, height), color=bg_color)
        draw = ImageDraw.Draw(aura)

        step_len = max(1.0, resolution / 256.0)
        particles = min(20000, 200 + (age_nodes * 40))
        steps = min(120, 30 + int(age_nodes / 2))
        seed_val = int(hashlib.md5(state_root.encode()).hexdigest()[:8], 16) / 100000.0

        for _ in range(particles):
            x = random.randint(0, width)
            y = random.randint(0, height)
            for _ in range(steps):
                angle = (
                    math.sin(x * 0.01 + seed_val)
                    * math.cos(y * 0.01 + seed_val)
                    * math.pi * 2
                )
                x_next = x + math.cos(angle) * step_len
                y_next = y + math.sin(angle) * step_len
                c = (
                    max(0, min(255, line_color_base[0] + random.randint(-20, 20))),
                    max(0, min(255, line_color_base[1] + random.randint(-20, 20))),
                    max(0, min(255, line_color_base[2] + random.randint(-20, 20))),
                    153,  # 60% opacity
                )
                draw.line([(x, y), (x_next, y_next)], fill=c, width=1)
                x, y = x_next, y_next

        # Load and resize tree to match resolution
        tree_img = Image.open(tree_path).convert("RGBA").resize(
            (resolution, resolution), Image.LANCZOS,
        )

        # Composite: aura background + tree foreground
        composite = Image.alpha_composite(aura, tree_img)

        filepath = os.path.join(self.output_dir, f"nft_composite_{state_root[:8]}.png")
        composite.save(filepath, format="PNG")
        logger.info("Generated NFT composite: %s", filepath)
        return filepath
