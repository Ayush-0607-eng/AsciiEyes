import argparse, os, sys
import cv2
import numpy as np
COLS, ROWS, CELL = 200, 110, 6
W, H = COLS * CELL, ROWS * CELL
FPS, LEVELS = 30, 32
BG = np.array([17, 13, 15], np.float32)       
INK = np.array([214, 196, 176], np.float32) 
OPEN = 38               
INTRO, HOLD = 2.9, 0.6
BLINKS = [2.2, 5.6, 8.9, 9.35]                 
LOOP = 10.4
HERE = os.path.dirname(os.path.abspath(__file__))
def smooth(t):
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)
def make_tiles():
    k = 8
    yy, xx = (np.mgrid[0:CELL * k, 0:CELL * k] + .5) / k - CELL / 2
    dist = np.hypot(xx, yy)
    tiles = []
    for i in range(LEVELS):
        v = i / (LEVELS - 1)
        radius = 0.35 + 2.85 * v ** .85
        cover = (dist <= radius).astype(np.float32).reshape(CELL, k, CELL, k).mean((1, 3))
        colour = INK * (.42 + .58 * v)
        tiles.append(BG + cover[..., None] * (colour - BG))
    return np.clip(np.stack(tiles), 0, 255).astype(np.uint8)
class Animation:
    def __init__(self):
        path = os.path.join(HERE, "eyes_data.npz")
        if not os.path.exists(path):
            sys.exit("eyes_data.npz is missing. Extract the whole zip first.")
        self.data = np.load(path)["frames"].astype(np.float32) / 255
        yy, xx = np.mgrid[-1:1:ROWS * 1j, -1:1:COLS * 1j]
        self.vignette = np.clip(1.25 - .38 * (xx ** 4 + yy ** 4) - .12 * xx ** 2, 0, 1)
        self.extra_blink = -9.0
    def at(self, pos):
        i = int(pos)
        j = min(i + 1, len(self.data) - 1)
        return self.data[i] + (self.data[j] - self.data[i]) * (pos - i)
    @staticmethod
    def blink_amount(d):
        if d < 0 or d > .46:
            return 0.0
        if d < .15:
            return smooth(d / .15)
        if d < .21:
            return 1.0
        return 1 - smooth((d - .21) / .25)
    def level(self, sec):
        t = sec - INTRO - HOLD
        opening = OPEN / FPS
        if t < 0:
            img = self.at(0)
        elif t < opening:
            img = self.at(t * FPS)
        else:
            t -= opening
            span = len(self.data) - 1 - OPEN
            p = (t * FPS * .8) % (2 * span)                # forward, then back
            img = self.at(OPEN + (p if p <= span else 2 * span - p))
            c = max(self.blink_amount(t % LOOP - b) for b in BLINKS)
            c = max(c, self.blink_amount(sec - self.extra_blink))
            if c > 0:
                lid = self.at(OPEN * (1 - c))
                img = img + (lid - img) * min(c * 3.5, 1)
        return np.clip((.07 + .93 * img ** .82) * self.vignette, 0, 1)
class Renderer:
    def __init__(self, pygame):
        self.pg = pygame
        self.tiles = make_tiles()
        self.sprites = []
        for tile in self.tiles:
            s = pygame.surfarray.make_surface(tile.swapaxes(0, 1))
            s.set_colorkey(tuple(int(v) for v in BG))
            self.sprites.append(s)
        r = np.random.default_rng(5)
        n = COLS * ROWS
        gy, gx = np.mgrid[0:ROWS, 0:COLS]
        self.home = np.stack([gx.ravel(), gy.ravel()], 1) * CELL * 1.0
        self.start = r.uniform((0, 0), (W, H), (n, 2))
        self.cloud = r.normal((W / 2, H / 2), (W * .17, H * .18), (n, 2))
        self.delay = r.random(n)
        self.size = r.integers(8, 22, n)
    def draw(self, surf, level, sec):
        idx = np.rint(level * (LEVELS - 1)).astype(np.intp)
        if sec >= INTRO:
            img = self.tiles[idx].transpose(0, 2, 1, 3, 4).reshape(H, W, 3)
            self.pg.surfarray.blit_array(surf, img.swapaxes(0, 1))
            return
        a = smooth(sec / 1.3)
        b = np.clip((sec - 1.3 - self.delay * .6) / 1.0, 0, 1)
        b = b * b * (3 - 2 * b)
        pos = self.start + (self.cloud - self.start) * a
        pos += (self.home - pos) * b[:, None]
        pos += (np.sin(sec * 5 + self.start * .05) * 5) * (1 - b[:, None])
        shown = np.rint(self.size + (idx.ravel() - self.size) * b).astype(int)
        keep = np.nonzero(self.delay < smooth(sec / .8) + .02)[0]
        surf.fill(tuple(int(v) for v in BG))
        sp = self.sprites
        surf.blits([(sp[i], p) for i, p in zip(shown[keep].tolist(), pos[keep].tolist())], False)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", help="save an .mp4 instead of opening a window")
    ap.add_argument("--seconds", type=float, default=16)
    args = ap.parse_args()
    if args.export:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    import pygame
    pygame.init()
    anim, ren = Animation(), Renderer(pygame)
    surf = pygame.Surface((W, H))
    if args.export:
        out = cv2.VideoWriter(args.export, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        if not out.isOpened():
            sys.exit("Cannot create the output video")
        for i in range(int(args.seconds * FPS)):
            ren.draw(surf, anim.level(i / FPS), i / FPS)
            out.write(cv2.cvtColor(pygame.surfarray.array3d(surf).swapaxes(0, 1), cv2.COLOR_RGB2BGR))
        out.release()
        print("Saved", args.export)
        return
    pygame.display.set_mode((W, H), pygame.RESIZABLE)
    pygame.display.set_caption("Eyes  |  SPACE pause  B blink  R replay  F fullscreen  ESC quit")
    clock, sec, paused = pygame.time.Clock(), 0.0, False
    while True:
        dt = clock.tick(FPS) / 1000
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                pygame.quit()
                return
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE:
                    paused = not paused
                elif e.key == pygame.K_b:
                    anim.extra_blink = sec
                elif e.key == pygame.K_r:
                    sec, anim.extra_blink = 0.0, -9.0
                elif e.key == pygame.K_f:
                    try:
                        pygame.display.toggle_fullscreen()
                    except pygame.error:
                        print("Fullscreen is not supported on this display")
        if not paused:
            sec += min(dt, .1)
        ren.draw(surf, anim.level(sec), sec)
        screen = pygame.display.get_surface()
        sw, sh = screen.get_size()
        k = min(sw / W, sh / H)
        view = surf if k == 1 else pygame.transform.smoothscale(surf, (int(W * k), int(H * k)))
        screen.fill(tuple(int(v) for v in BG))
        screen.blit(view, ((sw - view.get_width()) // 2, (sh - view.get_height()) // 2))
        pygame.display.flip()

if __name__ == "__main__":
    main()
