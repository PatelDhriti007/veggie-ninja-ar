import math
import platform
import random
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

MODEL_FILENAME = "hand_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

SPRITE_SIZE = 200
SUPERSAMPLE = 2
BASE_RADIUS = 68.0

VEGGIES = ("tomato", "carrot", "cucumber", "eggplant")
VEGGIE_COLORS = {
    "tomato": (40, 40, 230),
    "carrot": (30, 140, 250),
    "cucumber": (45, 150, 65),
    "eggplant": (150, 60, 125),
    "bomb": (30, 30, 35),
}
EVENT_COLORS = {
    "tomato": (60, 60, 240),
    "carrot": (40, 160, 255),
    "cucumber": (70, 200, 90),
    "eggplant": (170, 80, 150),
    "bomb": (0, 140, 255),
}

FONT = cv2.FONT_HERSHEY_DUPLEX


def ensure_model(path):
    if path.exists() and path.stat().st_size > 1000:
        return
    print("Downloading hand landmarker model...")
    urllib.request.urlretrieve(MODEL_URL, str(path))


def rgba(size=SPRITE_SIZE, ss=SUPERSAMPLE):
    return np.zeros((size * ss, size * ss, 4), np.uint8)


def finish(canvas):
    return cv2.resize(canvas, (SPRITE_SIZE, SPRITE_SIZE), interpolation=cv2.INTER_AREA)


def circle(img, center, radius, color, filled=True):
    cv2.circle(img, (int(center[0]), int(center[1])), max(1, int(radius)), color,
               -1 if filled else 1, cv2.LINE_AA)


def ellipse(img, center, axes, angle, color, filled=True):
    cv2.ellipse(img, (int(center[0]), int(center[1])),
                (max(1, int(axes[0])), max(1, int(axes[1]))), angle, 0, 360, color,
                -1 if filled else 1, cv2.LINE_AA)


def polygon(img, points, color):
    pts = np.array([[int(p[0]), int(p[1])] for p in points], np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA)


def line(img, p1, p2, color, thickness):
    cv2.line(img, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])),
             color, max(1, int(thickness)), cv2.LINE_AA)


def gradient_body(img, center, radius_a, radius_b, inner, outer, angle=0, rows=18):
    for i in range(rows, 0, -1):
        t = i / rows
        col = tuple(int(inner[k] * (1 - t) + outer[k] * t) for k in range(3)) + (255,)
        ellipse(img, center, (radius_a * t, radius_b * t), angle, col)


def draw_tomato(img, c, R):
    cx, cy = c
    gradient_body(img, (cx, cy), R, R * 0.95, (70, 70, 250), (35, 30, 175))
    ellipse(img, (cx - R * 0.34, cy - R * 0.36), (R * 0.27, R * 0.16), -35,
            (245, 245, 255, 255))
    ellipse(img, (cx - R * 0.10, cy - R * 0.52), (R * 0.10, R * 0.05), -20,
            (255, 255, 255, 255))
    stem_y = cy - R * 0.90
    for k in range(5):
        ang = math.radians(k * 72)
        px = cx + math.cos(ang) * R * 0.20
        py = stem_y + math.sin(ang) * R * 0.20
        ellipse(img, (px, py), (R * 0.18, R * 0.07), math.degrees(ang),
                (40, 150, 55, 255))
    circle(img, (cx, stem_y), R * 0.11, (55, 175, 70, 255))


def draw_carrot(img, c, R):
    cx, cy = c
    body = (28, 140, 250, 255)
    dark = (20, 100, 200, 255)
    light = (70, 175, 255, 255)
    crown = cy - R * 0.60
    polygon(img, [(cx - R * 0.36, crown), (cx + R * 0.36, crown),
                  (cx + R * 0.05, cy + R * 0.98), (cx - R * 0.05, cy + R * 0.98)], body)
    circle(img, (cx - R * 0.34, crown), R * 0.13, body)
    circle(img, (cx + R * 0.34, crown), R * 0.13, body)
    polygon(img, [(cx + R * 0.10, crown), (cx + R * 0.36, crown),
                  (cx + R * 0.05, cy + R * 0.98)], dark)
    for fy in (-0.35, 0.0, 0.35):
        y = cy + fy * R
        half = R * (0.28 - fy * 0.16)
        line(img, (cx - half, y), (cx + half, y), light, R * 0.055)
    for ang in (-30, 0, 30):
        a = math.radians(ang)
        tipx = cx + math.sin(a) * R * 0.55
        tipy = crown - R * 0.75 + abs(ang) * 0.002 * R
        polygon(img, [(cx - R * 0.09, crown), (cx + R * 0.09, crown),
                      (tipx, tipy)], (45, 165, 70, 255))
    circle(img, (cx, crown), R * 0.14, (35, 140, 55, 255))


def draw_cucumber(img, c, R):
    cx, cy = c
    gradient_body(img, (cx, cy), R * 0.42, R * 0.94, (70, 185, 95), (35, 115, 45))
    ellipse(img, (cx - R * 0.12, cy - R * 0.10), (R * 0.10, R * 0.62), 6,
            (110, 205, 130, 255))
    for i in range(-3, 4):
        for side in (-1, 1):
            px = cx + side * R * 0.22 + (i % 2) * R * 0.04
            py = cy + i * R * 0.24
            if abs(i * R * 0.24) < R * 0.75:
                circle(img, (px, py), R * 0.028, (150, 220, 150, 255))
    ellipse(img, (cx, cy - R * 0.90), (R * 0.14, R * 0.10), 0, (35, 100, 40, 255))


def draw_eggplant(img, c, R):
    cx, cy = c
    bulb = (cx, cy + R * 0.20)
    gradient_body(img, bulb, R * 0.55, R * 0.80, (170, 95, 165), (105, 40, 110))
    polygon(img, [(cx - R * 0.22, cy + R * 0.05), (cx + R * 0.22, cy + R * 0.05),
                  (cx + R * 0.10, cy - R * 0.72), (cx - R * 0.10, cy - R * 0.72)],
            (120, 55, 120, 255))
    ellipse(img, (cx - R * 0.20, cy + R * 0.05), (R * 0.12, R * 0.26), 12,
            (200, 150, 210, 255))
    calyx_y = cy - R * 0.72
    for k in range(4):
        ang = math.radians(20 + k * 40)
        px = cx + math.cos(ang) * R * 0.16
        py = calyx_y + math.sin(ang) * R * 0.05
        ellipse(img, (px, py), (R * 0.20, R * 0.08), math.degrees(ang) - 10,
                (55, 160, 75, 255))
    line(img, (cx, calyx_y), (cx, calyx_y - R * 0.22), (45, 135, 60, 255), R * 0.09)


def draw_bomb(img, c, R):
    cx, cy = c
    gradient_body(img, (cx, cy), R * 0.92, R * 0.92, (70, 70, 78), (18, 18, 24))
    ellipse(img, (cx - R * 0.30, cy - R * 0.32), (R * 0.20, R * 0.12), -35,
            (205, 205, 215, 255))
    circle(img, (cx + R * 0.12, cy - R * 0.88), R * 0.10, (60, 90, 120, 255))
    fuse_start = (cx + R * 0.14, cy - R * 0.90)
    fuse_mid = (cx + R * 0.42, cy - R * 1.14)
    fuse_end = (cx + R * 0.34, cy - R * 1.34)
    line(img, fuse_start, fuse_mid, (35, 70, 95, 255), R * 0.10)
    line(img, fuse_mid, fuse_end, (35, 70, 95, 255), R * 0.10)
    for rad, col in ((R * 0.22, (0, 120, 255, 255)), (R * 0.13, (0, 200, 255, 255)),
                     (R * 0.07, (180, 255, 255, 255))):
        circle(img, fuse_end, rad, col)


def build_sprites():
    renders = {
        "tomato": draw_tomato,
        "carrot": draw_carrot,
        "cucumber": draw_cucumber,
        "eggplant": draw_eggplant,
    }
    sprites = {}
    for name, fn in renders.items():
        canvas = rgba()
        fn(canvas, (canvas.shape[1] / 2, canvas.shape[0] / 2),
           (canvas.shape[1] / 2) * 0.68)
        sprites[name] = finish(canvas)
    bomb_canvas = rgba()
    draw_bomb(bomb_canvas, (bomb_canvas.shape[1] / 2, bomb_canvas.shape[0] / 2),
              (bomb_canvas.shape[1] / 2) * 0.66)
    sprites["bomb"] = finish(bomb_canvas)

    halves = {}
    for name in VEGGIES:
        full = sprites[name]
        mid = full.shape[1] // 2
        left = full.copy()
        left[:, mid:, :] = 0
        right = full.copy()
        right[:, :mid, :] = 0
        halves[name] = {-1: left, 1: right}
    return sprites, halves


def split_half(sprite, side):
    mid = sprite.shape[1] // 2
    piece = sprite.copy()
    if side < 0:
        piece[:, mid:, :] = 0
    else:
        piece[:, :mid, :] = 0
    return piece


def blit(dst, sprite, cx, cy, angle_deg, scale):
    h, w = sprite.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle_deg, scale)
    rot = cv2.warpAffine(sprite, m, (w, h), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    x0 = int(round(cx - w / 2))
    y0 = int(round(cy - h / 2))
    x1, y1 = max(0, x0), max(0, y0)
    x2 = min(dst.shape[1], x0 + w)
    y2 = min(dst.shape[0], y0 + h)
    if x2 <= x1 or y2 <= y1:
        return
    sx0, sy0 = x1 - x0, y1 - y0
    sx1, sy1 = sx0 + (x2 - x1), sy0 + (y2 - y1)
    piece = rot[sy0:sy1, sx0:sx1]
    alpha = piece[:, :, 3:4].astype(np.float32) / 255.0
    color = piece[:, :, :3].astype(np.float32)
    roi = dst[y1:y2, x1:x2]
    dst[y1:y2, x1:x2] = (color * alpha + roi.astype(np.float32) * (1.0 - alpha)).astype(np.uint8)


def draw_text(img, text, org, scale, color, thickness=2, outline=(0, 0, 0),
              outline_thickness=4, align="left"):
    (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = org
    if align == "center":
        x -= tw // 2
    elif align == "right":
        x -= tw
    if outline_thickness > 0:
        cv2.putText(img, text, (x, y), FONT, scale, outline,
                    thickness + outline_thickness, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), FONT, scale, color, thickness, cv2.LINE_AA)
    return tw, th


def draw_heart(img, center, size, color):
    x, y = int(center[0]), int(center[1])
    r = max(2, int(size * 0.30))
    circle(img, (x - r, y - r // 2), r, color)
    circle(img, (x + r, y - r // 2), r, color)
    pts = np.array([[x - 2 * r, y - r // 2], [x + 2 * r, y - r // 2],
                    [x, y + r * 2]], np.int32)
    cv2.fillPoly(img, [pts], color, cv2.LINE_AA)


def segment_distance(p1, p2, c):
    x1, y1 = p1
    x2, y2 = p2
    cx, cy = c
    dx, dy = x2 - x1, y2 - y1
    length_sq = dx * dx + dy * dy
    if length_sq <= 1e-6:
        return math.hypot(cx - x1, cy - y1)
    t = ((cx - x1) * dx + (cy - y1) * dy) / length_sq
    t = max(0.0, min(1.0, t))
    px, py = x1 + t * dx, y1 + t * dy
    return math.hypot(cx - px, cy - py)


class Projectile:
    __slots__ = ("x", "y", "vx", "vy", "radius", "angle", "spin", "kind", "sliced")

    def __init__(self, x, y, vx, vy, radius, kind):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.radius = radius
        self.angle = random.uniform(0, 360)
        self.spin = random.uniform(-170, 170)
        self.kind = kind
        self.sliced = False


class Half:
    __slots__ = ("x", "y", "vx", "vy", "radius", "angle", "spin", "kind", "side", "life")

    def __init__(self, x, y, vx, vy, radius, kind, side, angle):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.radius = radius
        self.kind = kind
        self.side = side
        self.angle = angle
        self.spin = side * random.uniform(120, 320)
        self.life = 3.0


class Particle:
    __slots__ = ("x", "y", "vx", "vy", "radius", "color", "life", "max_life")

    def __init__(self, x, y, vx, vy, radius, color, life):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy
        self.radius = radius
        self.color = color
        self.life = life
        self.max_life = life


class FloatText:
    __slots__ = ("text", "x", "y", "vy", "life", "max_life", "color", "scale")

    def __init__(self, text, x, y, color, scale, life=1.0):
        self.text = text
        self.x = x
        self.y = y
        self.vy = -80.0
        self.life = life
        self.max_life = life
        self.color = color
        self.scale = scale


class Game:
    def __init__(self, sprites, halves):
        self.sprites = sprites
        self.halves = halves
        self.state = "PLAYING"
        self.best = 0
        self.reset()

    def reset(self):
        self.state = "PLAYING"
        self.score = 0
        self.misses = 0
        self.combo = 0
        self.last_slice_time = -999.0
        self.projectiles = []
        self.pieces = []
        self.particles = []
        self.texts = []
        self.spawn_timer = 0.6
        self.elapsed = 0.0
        self.game_over_time = 0.0
        self.reason = ""
        self.trail = deque(maxlen=28)
        self.smooth = None
        self.prev_raw = None
        self.blade_speed = 0.0
        self.hand_seen = 0.0
        self.no_hand_time = 0.0

    def update_pointer(self, point, now):
        if point is None:
            self.prev_raw = None
            self.no_hand_time += 1.0 / 60.0
            return
        x, y = point
        if self.smooth is None:
            self.smooth = [x, y]
        else:
            self.smooth[0] += (x - self.smooth[0]) * 0.65
            self.smooth[1] += (y - self.smooth[1]) * 0.65
        sx, sy = self.smooth
        if not self.trail or math.hypot(sx - self.trail[-1][0], sy - self.trail[-1][1]) > 1.5:
            self.trail.append((sx, sy, now))
        if self.prev_raw is not None:
            self.blade_speed = math.hypot(x - self.prev_raw[0], y - self.prev_raw[1])
        self.prev_raw = (x, y)
        self.hand_seen = now
        self.no_hand_time = 0.0

    def slice_segment(self, p1, p2, now):
        active = self.blade_speed >= 11.0
        for proj in list(self.projectiles):
            if segment_distance(p1, p2, (proj.x, proj.y)) <= proj.radius + 8:
                if not active:
                    continue
                if proj.kind == "bomb":
                    self.explode(proj)
                else:
                    self.slice_veggie(proj, p1, p2, now)
                self.projectiles.remove(proj)

    def slice_veggie(self, proj, p1, p2, now):
        if now - self.last_slice_time <= 0.85:
            self.combo += 1
        else:
            self.combo = 1
        self.last_slice_time = now
        base = 1 + (self.combo - 1)
        self.score += base
        self.best = max(self.best, self.score)

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        mag = math.hypot(dx, dy) or 1.0
        nx, ny = -dy / mag, dx / mag
        for side in (-1, 1):
            piece = Half(proj.x + nx * side * proj.radius * 0.15,
                         proj.y + ny * side * proj.radius * 0.15,
                         proj.vx + nx * side * 280 + random.uniform(-40, 40),
                         proj.vy + ny * side * 200 - 90 + random.uniform(-40, 40),
                         proj.radius, proj.kind, side, proj.angle)
            self.pieces.append(piece)

        color = EVENT_COLORS[proj.kind]
        for _ in range(18):
            ang = random.uniform(0, math.tau)
            spd = random.uniform(80, 340)
            self.particles.append(Particle(
                proj.x, proj.y, math.cos(ang) * spd, math.sin(ang) * spd - 60,
                random.uniform(2, 6), color, random.uniform(0.35, 0.8)))

        self.texts.append(FloatText(f"+{base}", proj.x, proj.y - proj.radius,
                                    (255, 255, 255), 0.9))
        if self.combo >= 2:
            self.texts.append(FloatText(f"COMBO x{self.combo}", proj.x,
                                        proj.y - proj.radius - 46,
                                        (60, 230, 255), 0.8, life=1.1))

    def explode(self, proj):
        self.state = "GAME_OVER"
        self.reason = "You sliced a bomb!"
        self.game_over_time = time.perf_counter()
        for _ in range(70):
            ang = random.uniform(0, math.tau)
            spd = random.uniform(120, 700)
            self.particles.append(Particle(
                proj.x, proj.y, math.cos(ang) * spd, math.sin(ang) * spd - 80,
                random.uniform(3, 9), random.choice([(0, 120, 255), (0, 200, 255),
                                                      (40, 60, 255), (230, 230, 230)]),
                random.uniform(0.4, 1.1)))

    def lose_life(self):
        self.misses += 1
        if self.misses >= 3:
            self.state = "GAME_OVER"
            self.reason = "You missed 3 vegetables!"
            self.game_over_time = time.perf_counter()

    def spawn(self, width, height):
        count = 1
        roll = random.random()
        if self.score > 6 and roll < 0.22:
            count = 2
        elif self.score > 14 and roll < 0.10:
            count = 3
        for i in range(count):
            bomb_chance = min(0.24, 0.07 + self.score * 0.0015)
            kind = "bomb" if random.random() < bomb_chance else random.choice(VEGGIES)
            self.spawn_one(width, height, kind, i)

    def spawn_one(self, width, height, kind, index):
        radius = height * random.uniform(0.065, 0.08)
        x = random.uniform(width * 0.12, width * 0.88)
        if index > 0:
            x = min(width * 0.88, max(width * 0.12, x + random.uniform(-width * 0.18,
                                                                       width * 0.18)))
        y = height + radius
        gravity = 3.1 * height
        rise = height * random.uniform(0.62, 1.0)
        vy = -math.sqrt(2 * gravity * rise)
        vx = (width / 2 - x) * random.uniform(0.12, 0.42) + random.uniform(-70, 70)
        self.projectiles.append(Projectile(x, y, vx, vy, radius, kind))

    def update(self, dt, now, width, height):
        for particle in self.particles:
            particle.vy += 900 * dt
            particle.x += particle.vx * dt
            particle.y += particle.vy * dt
            particle.life -= dt
        self.particles = [p for p in self.particles if p.life > 0]

        for text in self.texts:
            text.y += text.vy * dt
            text.life -= dt
        self.texts = [t for t in self.texts if t.life > 0]

        if self.state != "PLAYING":
            return

        self.elapsed += dt
        gravity = 3.1 * height

        self.spawn_timer -= dt
        if self.spawn_timer <= 0:
            self.spawn(width, height)
            interval = max(0.42, 1.15 - self.score * 0.012)
            self.spawn_timer = interval * random.uniform(0.8, 1.25)

        for proj in list(self.projectiles):
            proj.vy += gravity * dt
            proj.x += proj.vx * dt
            proj.y += proj.vy * dt
            proj.angle += proj.spin * dt
            if proj.y - proj.radius > height + 30:
                self.projectiles.remove(proj)
                if proj.kind != "bomb":
                    self.lose_life()

        for piece in self.pieces:
            piece.vy += gravity * dt
            piece.x += piece.vx * dt
            piece.y += piece.vy * dt
            piece.angle += piece.spin * dt
            piece.life -= dt
        self.pieces = [p for p in self.pieces
                       if p.y - p.radius < height + 60 and p.life > 0]

        if self.combo >= 2 and now - self.last_slice_time > 0.85:
            self.combo = 0

    def draw_scene(self, frame, width, height):
        for proj in self.projectiles:
            scale = proj.radius / BASE_RADIUS
            blit(frame, self.sprites[proj.kind], proj.x, proj.y, proj.angle, scale)

        for piece in self.pieces:
            scale = piece.radius / BASE_RADIUS
            sprite = self.halves[piece.kind][piece.side]
            blit(frame, sprite, piece.x, piece.y, piece.angle, scale)

        if self.particles:
            glow = np.zeros_like(frame)
            for particle in self.particles:
                fade = max(0.0, particle.life / particle.max_life)
                radius = max(1, int(particle.radius * (0.4 + 0.6 * fade)))
                circle(glow, (particle.x, particle.y), radius * 2,
                       tuple(int(c * 0.35 * fade) for c in particle.color))
            frame[:] = cv2.add(frame, glow)

    def draw_trail(self, frame, now):
        if len(self.trail) < 2:
            return
        overlay = np.zeros_like(frame)
        max_age = 0.4
        boost = 1.0 if self.blade_speed >= 11 else 0.7
        points = list(self.trail)
        for i in range(1, len(points)):
            x1, y1, t1 = points[i - 1]
            x2, y2, t2 = points[i]
            age = now - t2
            if age > max_age:
                continue
            f = max(0.0, 1.0 - age / max_age) * boost
            line(overlay, (x1, y1), (x2, y2), (int(120 * f), int(80 * f), int(15 * f)),
                 int(24 * f) + 2)
            line(overlay, (x1, y1), (x2, y2), (int(255 * f), int(210 * f), int(80 * f)),
                 int(10 * f) + 1)
            line(overlay, (x1, y1), (x2, y2), (int(255 * f), int(255 * f), int(255 * f)),
                 int(3 * f) + 1)
        if self.smooth is not None and now - self.hand_seen < 0.25:
            x, y = self.smooth
            glow = np.zeros_like(frame)
            circle(glow, (x, y), 26, (90, 60, 10))
            circle(glow, (x, y), 12, (255, 200, 70))
            frame[:] = cv2.add(frame, glow)
            circle(frame, (x, y), 5, (255, 255, 255))
        frame[:] = cv2.add(frame, overlay)

    def draw_hud(self, frame, width, height):
        s = height / 720.0
        draw_text(frame, f"{self.score}", (int(28 * s), int(64 * s)),
                  1.5 * s, (255, 255, 255), 3, (0, 0, 0), 5)
        draw_text(frame, "SCORE", (int(30 * s), int(92 * s)),
                  0.6 * s, (200, 220, 255), 1, (0, 0, 0), 3)

        remaining = max(0, 3 - self.misses)
        for i in range(3):
            color = (70, 70, 240) if i < remaining else (80, 80, 80)
            draw_heart(frame, (width - int((30 + i * 46) * s), int(40 * s)),
                       12 * s, color)
        draw_text(frame, "MISSES", (width - int(28 * s), int(78 * s)),
                  0.55 * s, (200, 210, 230), 1, (0, 0, 0), 3, align="right")

        if self.combo >= 2 and self.state == "PLAYING":
            pulse = 1.0 + 0.08 * math.sin(time.perf_counter() * 12)
            draw_text(frame, f"COMBO x{self.combo}", (width // 2, int(58 * s)),
                      0.9 * s * pulse, (60, 235, 255), 2, (0, 0, 0), 4, align="center")

        if self.elapsed < 5.5 and self.state == "PLAYING":
            alpha = 1.0 if self.elapsed < 4.5 else max(0.0, (5.5 - self.elapsed))
            color = tuple(int(c * alpha) for c in (255, 255, 255))
            draw_text(frame, "Swipe your index finger across the screen to slice!",
                      (width // 2, height - int(34 * s)), 0.75 * s, color,
                      2, (0, 0, 0), 4, align="center")

        if self.state == "PLAYING" and self.no_hand_time > 1.5:
            draw_text(frame, "Show your hand to the camera",
                      (width // 2, int(120 * s)), 0.7 * s, (120, 220, 255),
                      2, (0, 0, 0), 4, align="center")

    def draw_game_over(self, frame, width, height):
        overlay = frame.copy()
        overlay[:] = (10, 8, 18)
        frame[:] = cv2.addWeighted(overlay, 0.62, frame, 0.38, 0)
        s = height / 720.0
        cy = height // 2
        draw_text(frame, "GAME OVER", (width // 2, cy - int(70 * s)),
                  2.2 * s, (50, 70, 255), 4, (0, 0, 0), 7, align="center")
        draw_text(frame, self.reason, (width // 2, cy - int(10 * s)),
                  0.8 * s, (255, 255, 255), 2, (0, 0, 0), 4, align="center")
        draw_text(frame, f"Score: {self.score}    Best: {self.best}",
                  (width // 2, cy + int(55 * s)), 1.0 * s, (255, 235, 150),
                  2, (0, 0, 0), 5, align="center")
        if int(time.perf_counter() * 2) % 2 == 0:
            draw_text(frame, "Press R to restart", (width // 2, cy + int(130 * s)),
                      0.9 * s, (120, 255, 180), 2, (0, 0, 0), 5, align="center")
        draw_text(frame, "ESC to quit", (width // 2, cy + int(175 * s)),
                  0.6 * s, (190, 190, 210), 1, (0, 0, 0), 3, align="center")

    def draw(self, frame, now, width, height):
        self.draw_scene(frame, width, height)
        self.draw_trail(frame, now)
        s = height / 720.0
        for text in self.texts:
            fade = max(0.0, text.life / text.max_life)
            color = tuple(int(c * fade) for c in text.color)
            scale = text.scale * s * (0.85 + 0.25 * fade)
            draw_text(frame, text.text, (int(text.x), int(text.y)), scale, color,
                      2, (0, 0, 0), 4, align="center")
        self.draw_hud(frame, width, height)
        if self.state == "GAME_OVER":
            self.draw_game_over(frame, width, height)


def is_blank_frame(frame):
    if frame is None or frame.size == 0:
        return True
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) > 242.0 or float(gray.std()) < 6.0


def read_valid_frame(cap, attempts=30):
    for _ in range(attempts):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0 and not is_blank_frame(frame):
            return frame
        time.sleep(0.06)
    return None


def open_camera():
    is_windows = platform.system() == "Windows"
    for index in (0, 1):
        backends = (cv2.CAP_DSHOW, cv2.CAP_ANY) if is_windows else (None,)
        for backend in backends:
            if backend is None:
                cap = cv2.VideoCapture(index)
            else:
                cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_FPS, 30)
            if read_valid_frame(cap) is not None:
                label = "default" if backend is None else str(backend)
                print(f"Using camera index {index} with backend {label}.")
                return cap
            cap.release()
    return None


def create_landmarker(model_path):
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def main():
    model_path = Path(__file__).resolve().parent / MODEL_FILENAME
    ensure_model(model_path)

    cap = open_camera()
    if cap is None:
        print("Could not open the webcam. Check that a camera is connected and not in use.")
        return

    sprites, halves = build_sprites()
    landmarker = create_landmarker(model_path)
    game = Game(sprites, halves)

    last_ts = 0
    last_frame = time.perf_counter()
    window = "Veggie Ninja AR"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 1280, 720)
    try:
        cv2.setWindowProperty(window, cv2.WND_PROP_TOPMOST, 1)
    except cv2.error:
        pass

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                print("Lost connection to the webcam.")
                break
            frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            now = time.perf_counter()
            dt = min(0.05, max(0.0, now - last_frame))
            last_frame = now

            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts = max(int(now * 1000), last_ts + 1)
            last_ts = ts
            result = landmarker.detect_for_video(mp_image, ts)

            tip = None
            if result.hand_landmarks:
                lm = result.hand_landmarks[0][8]
                tip = (lm.x * width, lm.y * height)

            game.update_pointer(tip, now)
            if game.state == "PLAYING" and tip is not None and game.prev_raw is not None:
                prev = game.prev_raw
                if game.blade_speed >= 11.0:
                    game.slice_segment(prev, tip, now)
            game.update(dt, now, width, height)
            game.draw(frame, now, width, height)

            try:
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
            except cv2.error:
                break
            if key in (27, ord("q")):
                break
            if key in (ord("r"), ord("R"), ord(" ")) and game.state == "GAME_OVER":
                game.reset()
                last_frame = time.perf_counter()
    finally:
        landmarker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
