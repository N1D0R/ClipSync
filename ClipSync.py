import functools, json, math, os, random, re, subprocess, tempfile, threading, time, tkinter as tk, wave
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog
import customtkinter as ctk
import imageio_ffmpeg, librosa, numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter, ImageOps, ImageStat
try:
    import cv2  # optional: finds faces in videos
except ImportError:
    cv2 = None
FACES = hasattr(cv2, "CascadeClassifier")  # OpenCV 5 dropped it, so pip install "opencv-python<5"

FPS, RATE = 30, 22050
if os.name == "nt":  # the .exe has no console, so every ffmpeg call would open a black window: hide them
    class _QuietPopen(subprocess.Popen):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("creationflags", subprocess.CREATE_NO_WINDOW)
            super().__init__(*args, **kwargs)
    subprocess.Popen = _QuietPopen

PHOTO_EXT = (".jpg", ".jpeg", ".png")
VIDEO_EXT = (".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".wmv", ".3gp")
SCAN_FPS = 2  # video scan: scores per second of video
SCANS, LOCAL = {}, threading.local()  # scan results are kept, so a second export does not scan again
Clip = namedtuple("Clip", "path start floor limit slots sound aspect")  # a part of a video: start, the range it may play in, photo slots it takes
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
EFFECTS = ["Zoom on beat", "Smooth zoom", "Slow drift zoom", "Shake", "Whip pan",  # one column of the window per 5
           "Fade in/out", "Crossfade", "White flash", "RGB split", "60 fps",
           "Photo stack", "Rain", "Shoot", "Collage", "Speed ramp"]
DEFAULT_ON = ["Zoom on beat", "Smooth zoom", "Fade in/out", "60 fps"]

BG, CARD, CARD_HOVER, CARD_LIGHT, ACCENT, ACCENT_HOVER, TEXT, MUTED = (
    "#0E1016", "#171B24", "#1F2430", "#232938", "#6D5DFC", "#5B4AE6", "#EDEFF5", "#8B93A7")
STYLE_PRESETS = {  # name: (what it looks like, effects that are on)
    "Classic": ("Beat zooms and smooth fades", ["Zoom on beat", "Smooth zoom", "Fade in/out", "60 fps"]),
    "Collage": ("Photos and videos moving together", ["Collage", "Zoom on beat", "Fade in/out", "Crossfade", "60 fps"]),
    "Cinematic": ("Slow drifting zooms, soft crossfades", ["Slow drift zoom", "Crossfade", "Fade in/out", "60 fps"]),
    "Chaos": ("Cards, rain and whip pans, loud and fast", ["Photo stack", "Rain", "Shoot", "Collage", "Whip pan",
                                                          "White flash", "Shake", "Speed ramp", "Zoom on beat", "60 fps"]),
}
STYLES = ("Photo stack", "Rain", "Shoot")  # how a photo card arrives, several can be on at once
STRENGTH = {  # value for the 3 menu choices of every effect that has a menu
    "Zoom on beat": (0.03, 0.06, 0.10),     # zoom size
    "Slow drift zoom": (0.02, 0.04, 0.08),  # zoom per second
    "Shake": (0.025, 0.05, 0.10),           # shake size
    "Whip pan": (0.10, 0.15, 0.25),         # seconds the slide takes
    "White flash": (0.4, 0.7, 0.95),        # brightness
    "Crossfade": (0.1, 0.2, 0.4),           # seconds
    "Speed ramp": (1.0, 0.4, 0.15),         # lower = bigger speed difference
    "RGB split": (4, 10, 20),               # pixels the colors move apart (at 1080 wide)
    "Collage": (0.4, 0.22, 0.12),           # seconds a tile takes to slide in
    **{name: (0.8, 0.7, 0.6) for name in STYLES}}  # card size
LABELS = {"Crossfade": ("Quick", "Normal", "Slow"),
          "White flash": ("Dim", "Normal", "Bright"), "Collage": ("Slow", "Normal", "Quick"), **{name: ("Large", "Medium", "Small") for name in STYLES}}
HELP = """Photos / videos: folder with your photos (JPG, PNG) and videos (MP4, MOV and more).
Audio: your song.
Format: 9:16 or 1:1, photos are cropped to fit.
Sort by: file name or date taken.
Start / End: part of the song to use (min:sec).
Audio BPM: Check BPM guesses it, your number always wins. Empty = automatic.
Photo BPM: Auto = photos follow the beats. Own = photos per minute, ignores the song.
First / Last photo: shown at the start / end and never used again. Hold = seconds it stays. No hold = timed like the others.
Reference photo: pick any photo, a preview window shows it before (left) and after (right) the sliders, live.
Trim videos: optional. Pick a video, drag on the bar to select a part you allow (as many as you like). Drag the edges or the middle of a part to change it, right-click removes it. Only the selected parts are scanned and used, a video without a selection is used completely.
Videos: every video is scanned (people if OpenCV 4 is installed, light, sharpness, movement) and its best part is used. A long video with several good parts is split, and the parts are spread over the edit. Scanning long videos takes a while, a second export of the same videos is instant.
Mute videos: ticked = only your song plays. Unticked = the video sound is mixed in and the song gets quieter while a clip plays.
Clip (sec): about how long each video part is shown.
Create: makes the MP4. The bar shows the scan and the export with an estimate of the time left.

SLIDERS (change every photo, shown in the preview)
Enhance (also on videos): sharper upscaling, evens out contrast, brightens dark photos, a bit more color. No AI, so it cannot invent detail. Slower export.
Vignette: darkens the corners.
Stack randomness: how much the cards of Photo stack, Rain and Shoot tilt, shift and change size. 0 = neat pile, 100 = wild.
Collage overlap: 0 = neat grid of tiles, 100 = big tiles that overlap and tilt.

EFFECTS (the menu next to each sets the strength)
Zoom on beat: zoom punch on the beat. Soft / Medium / Hard = size.
Smooth zoom: the punch eases out slower.
Slow drift zoom: photos zoom in slowly.
Shake: camera shake on the beat.
Whip pan: blurry slide to the next photo on the beat. Hard = longer slide.
Fade in/out: starts and ends from black, sound fades out. Fade in and Fade out (sec) are set below the sliders.
Crossfade: photos blend into each other. Quick / Normal / Slow.
White flash: every 4th beat, at most once per second. Dim / Normal / Bright.
RGB split: red and blue shift apart on the beat, glitch look.
60 fps: smoother, slower export.
Photo stack: every photo lands as a card and stays on the pile of previous ones. Rain and Shoot cards never stay. Large / Medium / Small = card size.
Rain: cards fall straight down through the screen and out of the bottom, speeding up. Slower export.
Shoot: cards shoot across the screen from a random direction and fly out the other side. Slower export.
Photo stack, Rain and Shoot can be mixed: every photo then picks one of the ticked styles at random.
Collage: photos slide in around the videos in a layout that changes every few seconds. Slow / Normal / Quick = how fast tiles slide in. Slower export.
Videos: with Collage, Photo stack, Rain or Shoot ticked, videos play whole (never cropped) on top of the photos, up to 5 at once. Without those effects, videos play full screen.
Save preset / Load preset: saves every setting and the trimmed parts (matched by video file name).
Speed ramp: more photos in loud parts, fewer in quiet parts, changes gently (Auto only). Hard = bigger difference."""

def labels(name):
    return LABELS.get(name, ("Soft", "Medium", "Hard"))

def by_name(p):  # IMG_2 comes before IMG_10
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]

def by_date(p):  # date taken, or file date if there is none (videos always use the file date)
    taken = None
    if p.suffix.lower() in PHOTO_EXT:
        with Image.open(p) as im:
            exif = im.getexif()
            taken = exif.get_ifd(0x8769).get(36867) or exif.get(306)
    return str(taken or time.strftime("%Y:%m:%d %H:%M:%S", time.localtime(p.stat().st_mtime)))

def by_added(p):  # when the file was put in the folder (creation time on Windows)
    return p.stat().st_ctime

def by_random(p):  # a new random order every export
    return random.random()

QUALITY = {"Low": 28, "Medium": 23, "High": 18, "Ultra": 14}  # x264 quality, lower = better and bigger

SORTS = {"Name": by_name, "Date taken": by_date, "Date added": by_added, "Random": by_random}

def to_seconds(text):  # "1:30" or "90" -> 90
    return sum(float(part) * 60 ** i for i, part in enumerate(reversed(text.split(":"))))

def load_audio(audio, start, end):
    if not 0 <= start < end:
        raise ValueError("End must be later than start.")
    cut = ["-ss", str(start), "-i", audio]  # read the audio from the start second
    pcm = subprocess.run([FFMPEG, "-v", "error", *cut, "-f", "f32le", "-ac", "1", "-ar", str(RATE), "-"],
                         capture_output=True, check=True).stdout
    y = np.frombuffer(pcm, np.float32)
    seconds = min(end - start, len(y) / RATE)  # stops early if the song is shorter
    if seconds == 0:
        raise ValueError("Start is past the end of the song.")
    return y[:int(seconds * RATE)], seconds, cut

def detect_bpm(audio, start, end):
    tempo = librosa.beat.beat_track(y=load_audio(audio, start, end)[0], sr=RATE)[0]
    return float(np.atleast_1d(tempo)[0])

def to_bpm(text):  # empty means automatic, "117,5" works too
    if not text.strip():
        return None
    bpm = float(text.replace(",", "."))
    if not 0 < bpm <= FPS * 60:
        raise ValueError(f"BPM must be between 1 and {FPS * 60}.")
    return bpm

def enhance(photo, a):  # a = how much of the improved photo is mixed in (0.3 soft to 1 hard)
    better = ImageOps.autocontrast(photo, cutoff=1)
    light = ImageStat.Stat(photo.resize((64, 64)).convert("L")).mean[0]
    better = ImageEnhance.Brightness(better).enhance(min(max(1 + 0.4 * (118 - light) / 118, 0.9), 1.4))
    better = ImageEnhance.Color(better).enhance(1.15).filter(ImageFilter.UnsharpMask(radius=2, percent=80, threshold=2))
    return Image.blend(photo, better, a)

@functools.lru_cache(maxsize=4)
def vignette_mask(size, a):  # white in the middle, darker towards the corners
    w, h = size
    r = np.hypot(*np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))) / np.sqrt(2)  # 0 centre, 1 corner
    dark = np.clip((r - 0.3) / 0.7, 0, 1) ** 2
    return Image.fromarray((255 * (1 - 0.8 * a * dark)).astype(np.uint8)).convert("RGB")

def look(photo, enhance_a=0, vignette_a=0):  # everything that changes how one photo looks, also used by the preview
    if enhance_a:
        photo = enhance(photo, enhance_a)
    return ImageChops.multiply(photo, vignette_mask(photo.size, vignette_a)) if vignette_a else photo

def backdrop(photo):  # dark, blurred copy of the photo to lay the cards on
    w, h = photo.size
    return Image.blend(photo.resize((w // 16, h // 16)).resize(photo.size), Image.new("RGB", photo.size), 0.5)

def polish(image, angle, w):  # white border, rounded corners, tilt and a shadow around a picture
    card = ImageOps.expand(image, 6, "white").convert("RGBA")
    corners = Image.new("L", card.size)
    ImageDraw.Draw(corners).rounded_rectangle([0, 0, card.width - 1, card.height - 1], radius=w // 50, fill=255)
    card.putalpha(corners)
    if angle:
        card = card.rotate(angle, resample=Image.BICUBIC, expand=True)
    pad = w // 40  # room for the shadow
    shade = Image.new("L", (card.width + 2 * pad, card.height + 2 * pad))
    shade.paste(card.getchannel("A").point(lambda v: v * 6 // 10), (pad + pad // 4, pad + pad // 2))
    out = Image.new("RGBA", shade.size)
    out.putalpha(shade.filter(ImageFilter.GaussianBlur(pad // 2)))
    out.alpha_composite(card, (pad, pad))
    return out

def make_card(photo, scale, chaos):  # rounded photo card with shadow, chaos 0 = neat pile, 1 = wild
    w, h = photo.size
    scale = min(scale * (1 + random.uniform(-0.15, 0.15) * chaos), 0.95)
    out = polish(photo.resize((int(w * scale), int(h * scale))), random.uniform(-25, 25) * chaos, w)
    spread = lambda free: int(free / 2 * (1 + random.uniform(-1, 1) * chaos * 1.6))  # chaos 1 can reach past the edge
    return out, spread(w - out.width), spread(h - out.height)

def edge(c, d, size, m):  # distance from c along direction d until a card of half size m is outside the frame
    return min(((size[i] + m if d[i] > 0 else -m) - c[i]) / d[i] for i in (0, 1) if d[i])

def launch(style, card, x, y, w, h, shown):  # where a card enters and leaves the screen, and how many seconds it takes
    cw, ch = card.size
    if style == "Rain":  # straight down, a little sideways drift
        sx = x + random.randint(-w // 12, w // 12)
        return (sx, -ch), (sx + random.randint(-w // 20, w // 20), h), max(1.0, 2.2 * shown)
    angle = random.uniform(0, 2 * math.pi)  # Shoot: straight through the card's spot, from any direction
    d, c = (math.cos(angle), math.sin(angle)), (x + cw / 2, y + ch / 2)
    back, ahead = edge(c, (-d[0], -d[1]), (w, h), max(cw, ch) / 2), edge(c, d, (w, h), max(cw, ch) / 2)
    return (x - d[0] * back, y - d[1] * back), (x + d[0] * ahead, y + d[1] * ahead), max(0.7, 2.2 * shown)

def pile(board, flying, f):  # the pile plus the cards that are flying across the screen at frame f
    image = board.copy()
    for card, (sx, sy), (ex, ey), t0, t1, style in flying:
        p = (f - t0) / (t1 - t0)
        px = int(sx + (ex - sx) * p)
        py = int(sy + (ey - sy) * (p * p if style == "Rain" else p))  # rain speeds up like falling
        if -card.width < px < image.width and -card.height < py < image.height:
            image.paste(card, (px, py), card)
    return image

def split_rgb(frame, px):  # red and blue move apart
    r, g, b = frame.split()
    return Image.merge("RGB", (ImageChops.offset(r, px, 0), g, ImageChops.offset(b, -px, 0)))

LAYOUTS = [  # tiles as (x, y, width, height) in parts of the screen
    [(0, 0, .5, 1 / 3), (.5, 0, .5, 1 / 3), (0, 1 / 3, .5, 1 / 3), (.5, 1 / 3, .5, 1 / 3), (0, 2 / 3, .5, 1 / 3), (.5, 2 / 3, .5, 1 / 3)],
    [(0, 0, .62, .45), (.62, 0, .38, .225), (.62, .225, .38, .225), (0, .45, .5, .3), (.5, .45, .5, .3),
     (0, .75, 1 / 3, .25), (1 / 3, .75, 1 / 3, .25), (2 / 3, .75, 1 / 3, .25)],
    [(0, 0, 1, .3), (0, .3, .5, .4), (.5, .3, .5, .2), (.5, .5, .5, .2), (0, .7, .5, .3), (.5, .7, .5, .3)],
    [(.4, .55, .6, .45), (0, 0, .4, .3), (.4, 0, .6, .275), (0, .3, .4, .3), (.4, .275, .3, .275), (.7, .275, .3, .275), (0, .6, .4, .4)]]

VIDEO_SPOTS = [(0, 0, .62, .5), (.38, 0, .62, .5), (0, .5, .62, .5), (.38, .5, .62, .5), (.19, .25, .62, .5)]  # videos are shown whole

class Tile:  # one photo or video on the collage screen
    def __init__(self, **info):
        self.__dict__.update(info)

class Collage:  # photos make up the screen, videos are always on top and never cropped
    def __init__(self, size, overlap, slide, fps, look):
        self.size, self.overlap, self.slide, self.fps, self.look = size, overlap, slide, fps, look
        self.tiles, self.static, self.rects, self.order, self.n = [], None, LAYOUTS[0], [0], 0
        self.back = Image.new("RGB", size)

    def start(self, shot):  # new photo screen: a layout and a backdrop, returns how many photo spots it has
        self.clear_photos()
        self.rects = random.choice(LAYOUTS)
        self.order = random.sample(range(len(self.rects)), len(self.rects))  # the order the spots get filled
        self.back = backdrop(shot)
        return len(self.rects)

    def clear_photos(self):
        self.tiles = [t for t in self.tiles if t.clip]
        self.static = None

    def drop(self, t):
        if t.gen:
            t.gen.close()
        self.tiles = [u for u in self.tiles if u is not t]
        self.static = None

    def add(self, begin, count, photo, clip=None):  # a photo or a video slides in
        w, h = self.size
        o = self.overlap
        t = Tile(clip=clip is not None, gen=None, dead=False, old=[], t0=begin, t1=begin + max(1, int(self.slide * self.fps)))
        if clip:  # a video gets a spot of its own, the oldest video makes room when all spots are busy
            live = [u for u in self.tiles if u.clip]
            if len(live) >= len(VIDEO_SPOTS):
                self.drop(live[0])
                live = live[1:]
            t.slot = random.choice([s for s in range(len(VIDEO_SPOTS)) if s not in {u.slot for u in live}])
            fx, fy, fw, fh = VIDEO_SPOTS[t.slot]
            iw = min(w * fw, h * fh * clip.aspect)  # the whole video fits the spot, its shape is kept
            inner = (max(int(iw) - 12, 16), max(int(iw / clip.aspect) - 12, 16))
            cx, cy = w * (fx + fw / 2), h * (fy + fh / 2)
            t.card = t.img = polish(Image.new("RGB", inner), 0, w)
            t.mask = Image.new("L", inner)
            ImageDraw.Draw(t.mask).rounded_rectangle([0, 0, inner[0] - 1, inner[1] - 1], radius=max(w // 50 - 6, 2), fill=255)
            t.xy = (w // 40 + 6, w // 40 + 6)
            t.gen = clip_frames(clip, count, self.fps, inner)
        else:
            t.slot = self.order[self.n % len(self.order)]
            self.n += 1
            t.old = [u for u in self.tiles if not u.clip and u.slot == t.slot]  # the photo in this spot is replaced when this one lands
            fx, fy, fw, fh = self.rects[t.slot]
            gap = int(w * 0.012 * (1 - o))
            cw, ch = int(w * fw * (1 + 0.6 * o)) - gap, int(h * fh * (1 + 0.6 * o)) - gap  # more overlap = bigger tiles
            inner = (max(cw - 12, 16), max(ch - 12, 16))
            t.img = polish(ImageOps.fit(photo, inner, Image.LANCZOS), random.uniform(-10, 10) * o, w)
            cx = w * (fx + fw / 2) + random.uniform(-1, 1) * o * 0.05 * w
            cy = h * (fy + fh / 2) + random.uniform(-1, 1) * o * 0.05 * h
        t.pos = (cx - t.img.width / 2, cy - t.img.height / 2)
        angle = random.uniform(0, 2 * math.pi)  # slides in from outside the screen, from any direction
        d = (math.cos(angle), math.sin(angle))
        back = edge((cx, cy), (-d[0], -d[1]), self.size, max(t.img.size) / 2)
        t.src = (t.pos[0] - d[0] * back, t.pos[1] - d[1] * back)
        self.tiles.append(t)
        self.static = None

    def settle(self, f):  # a photo has landed: the one it replaces is gone, finished videos are gone
        gone = [u for t in self.tiles if f >= t.t1 for u in t.old]
        for t in self.tiles:
            if f >= t.t1:
                t.old = []
        if gone:
            self.tiles = [u for u in self.tiles if all(u is not g for g in gone)]
            self.static = None
        self.tiles = [u for u in self.tiles if not u.dead]

    def frame(self, f):  # the whole collage screen
        self.settle(f)
        if not any(t.gen or f < t.t1 for t in self.tiles):  # nothing moves: reuse the same image
            if self.static is None:
                self.static = self.compose(f)
            return self.static
        return self.compose(f)

    def paint(self, base, f):  # only the videos, on top of another screen (cards)
        self.settle(f)
        return self.compose(f, base) if any(t.clip for t in self.tiles) else base

    def compose(self, f, base=None):
        image = base.copy() if base is not None else self.back.copy()
        shown = [t for t in self.tiles if t.clip] if base is not None else self.tiles
        for t in sorted(shown, key=lambda t: t.clip):  # videos are painted last, so they stay clear
            if t.gen:
                try:
                    t.img = t.card.copy()
                    t.img.paste(self.look(next(t.gen)), t.xy, t.mask)
                except StopIteration:  # the video is over
                    t.gen, t.dead = None, True
                    continue
            p = min(1, (f - t.t0) / (t.t1 - t.t0))
            p = 1 - (1 - p) ** 3  # slows down while landing
            image.paste(t.img, (int(t.src[0] + (t.pos[0] - t.src[0]) * p), int(t.src[1] + (t.pos[1] - t.src[1]) * p)), t.img)
        return image

def aspect_of(path):  # width / height the video is shown at, turned if the phone stored it sideways
    text = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True, errors="replace").stderr
    s = re.search(r"Stream #\d+:\d+.*Video:.*?(\d{2,5})x(\d{2,5})", text)
    if not s:
        return 16 / 9
    w, h = int(s[1]), int(s[2])
    if re.search(r"rotate\s*:\s*-?(90|270)", text):
        w, h = h, w
    return w / h

def fps_of(path):  # frames per second of the video, 30 if unknown
    text = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True, errors="replace").stderr
    s = re.search(r"Video:.*?(\d+(?:\.\d+)?) fps", text)
    return float(s[1]) if s else 30.0

def probe(path):  # length in seconds and whether the video has sound
    text = subprocess.run([FFMPEG, "-i", str(path)], capture_output=True, text=True, errors="replace").stderr
    t = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
    return (int(t[1]) * 3600 + int(t[2]) * 60 + float(t[3]) if t else 0), "Audio:" in text

def clean_ranges(ranges, duration):  # sorted, merged and inside the video, no ranges = the whole video
    merged = []
    for a, b in sorted((max(0, a), min(b, duration or 1e6)) for a, b in ranges):
        if b - a < 0.3:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return tuple(map(tuple, merged)) or ((0.0, duration or 1e6),)

def scan_video(path, size, done, ranges):  # per range a score per half second: people, light, sharpness and movement
    sw, sh = (480, 480) if size[0] == size[1] else (270, 480)  # what will be visible in the chosen format
    key = (str(path), path.stat().st_mtime, sw, ranges)
    if key in SCANS:
        done[0] += sum(len(s) for _, s in SCANS[key])
        return SCANS[key]
    if FACES and not hasattr(LOCAL, "faces"):  # one detector per thread
        LOCAL.faces = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    segments = []
    for a, b in ranges:
        proc = subprocess.Popen([FFMPEG, "-v", "error", "-ss", str(a), "-t", str(b - a), "-i", str(path), "-vf",
                                 f"fps={SCAN_FPS},scale={sw}:{sh}:force_original_aspect_ratio=increase,crop={sw}:{sh}",
                                 "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        scores, previous = [], None
        while len(raw := proc.stdout.read(sw * sh)) == sw * sh:
            gray = np.frombuffer(raw, np.uint8).reshape(sh, sw)
            x = gray.astype(np.float32) / 255
            lap = 4 * x[1:-1, 1:-1] - x[:-2, 1:-1] - x[2:, 1:-1] - x[1:-1, :-2] - x[1:-1, 2:]
            sharp = min(1, lap.std() / 0.08)
            light = 0.6 * (1 - min(1, abs(x.mean() - 0.5) * 2)) + 0.4 * min(1, x.std() / 0.25)
            move = 0 if previous is None else np.abs(x - previous).mean()
            motion = min(1, move / 0.05) * (1 if move < 0.2 else 0.3)  # some movement is good, a scene cut is not
            if FACES:
                people = min(1, len(LOCAL.faces.detectMultiScale(gray, 1.2, 5, minSize=(30, 30))) / 3)
                scores.append(0.35 * people + 0.25 * light + 0.25 * sharp + 0.15 * motion)
            else:
                scores.append(0.3 * light + 0.4 * sharp + 0.3 * motion)
            previous, done[0] = x, done[0] + 1
        proc.wait()
        segments.append(((a, b), np.array(scores)))
    SCANS[key] = segments
    return segments

def scan_all(videos, size, progress, trims):  # {video: (seconds, has sound, ranges, [(range, scores)])}, a few at a time
    info = {p: probe(p) for p in videos}
    ranges = {p: clean_ranges(trims.get(p, []), info[p][0]) for p in videos}
    total, done = sum(b - a for p in videos for a, b in ranges[p]) * SCAN_FPS or 1, [0]
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1, len(videos))) as pool:
        jobs = {p: pool.submit(scan_video, p, size, done, ranges[p]) for p in videos}
        while not all(job.done() for job in jobs.values()):
            time.sleep(0.2)
            progress(min(done[0] / total, 0.99), "Scanning videos")
        progress(1, "Scanning videos")
        return {p: (*info[p], ranges[p], jobs[p].result()) for p in videos}

def best_parts(segments, length, cap):  # best windows that do not overlap, [(start, score, range start, range end)] best first
    win = max(1, round(length * SCAN_FPS))
    found = []
    for (a, b), scores in segments:
        if len(scores) <= win:
            if len(scores):
                found.append((a, float(scores.mean()), a, b))
            continue
        avg = np.convolve(scores, np.ones(win) / win, "valid")  # score of the window that starts at i / SCAN_FPS
        work = avg.copy()
        for _ in range(cap):
            i = int(work.argmax())
            if work[i] < 0:
                break
            found.append((a + i / SCAN_FPS, float(avg[i]), a, b))
            work[max(0, i - win + 1):i + win] = -1
    found.sort(key=lambda t: -t[1])
    return [t for t in found[:cap] if t[1] >= 0.75 * found[0][1]]  # only parts that are nearly as good as the best one

def choose_parts(info, length, limit):  # {video: [(start, score, a, b)]} with at most `limit` parts together
    parts = {p: best_parts(segments, length, min(6, 1 + int(sum(b - a for a, b in ranges) // 15)))
             for p, (_, _, ranges, segments) in info.items()}
    parts = {p: found for p, found in parts.items() if found}
    while sum(map(len, parts.values())) > limit:  # too many for the video: drop the weakest part
        more = [p for p, found in parts.items() if len(found) > 1]
        weakest = min(more or parts, key=lambda p: parts[p][-1][1])
        if len(parts[weakest]) > 1:
            parts[weakest].pop()
        else:
            del parts[weakest]
    return parts

def expand(files, clips):  # photos keep their place, the parts of one video are spread over the edit
    items = []
    for idx, p in enumerate(files):
        parts = clips.get(p, [p])
        items += [((idx + j * len(files) / len(parts)) % len(files), j, part) for j, part in enumerate(parts)]
    return [part for _, _, part in sorted(items, key=lambda t: t[:2])]

def clip_start(clip, seconds):  # start of the part, moved earlier when the video would end too soon
    return max(clip.floor, min(clip.start, clip.limit - seconds))

def clip_frames(clip, count, fps, size):  # `count` frames of the clip, shown whole on a blurred copy of itself
    first = clip_start(clip, count / fps)
    w, h = size
    graph = (f"[0:v]fps={fps},split[a][b];[a]scale={w // 8}:{h // 8},boxblur=2,scale={w}:{h},setsar=1[bg];"
             f"[b]scale={w}:{h}:force_original_aspect_ratio=decrease,setsar=1[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2")
    proc = subprocess.Popen([FFMPEG, "-v", "error", "-ss", str(first), "-t", str(clip.limit - first), "-i", str(clip.path),
                             "-filter_complex", graph, "-frames:v", str(count), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame, size_bytes = Image.new("RGB", size), w * h * 3
    try:
        for _ in range(count):
            raw = proc.stdout.read(size_bytes)
            if len(raw) == size_bytes:
                frame = Image.frombytes("RGB", size, raw)
            yield frame
    finally:
        proc.kill()
        proc.wait()

def mix_audio(cut, voices, seconds, rate=44100):  # the song plus the sound of the clips, saved as a wav file
    def decode(args):
        raw = subprocess.run([FFMPEG, "-v", "error", *args, "-f", "f32le", "-ac", "2", "-ar", str(rate), "-"],
                             capture_output=True).stdout
        return np.frombuffer(raw[:len(raw) // 8 * 8], np.float32).reshape(-1, 2)
    length = int(seconds * rate)
    song = decode([*cut, "-t", str(seconds)])[:length]
    mix, sound, duck = np.zeros((length, 2), np.float32), np.zeros((length, 2), np.float32), np.ones(length)
    mix[:len(song)] = song
    for clip, begin, shown in voices:
        first = clip_start(clip, shown)
        voice = decode(["-ss", str(first), "-t", str(min(shown, clip.limit - first)), "-i", str(clip.path), "-vn"])
        a = int(begin * rate)
        b = min(a + len(voice), length)
        if b > a:
            sound[a:b] += voice[:b - a]
            duck[a:b] = 0.35  # the song is quieter while a clip plays
    k = rate // 20  # change the volume over 50 ms, so there is no click
    cs = np.cumsum(np.insert(np.pad(duck, (k // 2, k - k // 2 - 1), "edge"), 0, 0))
    mix = np.clip(mix * ((cs[k:] - cs[:-k]) / k)[:, None] + sound, -1, 1)
    path = os.path.join(tempfile.gettempdir(), "montage_mix.wav")
    with wave.open(path, "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((mix * 32767).astype("<i2").tobytes())
    return path

def render(folder, audio, size, sort, start, end, out, progress, effects=None, audio_bpm=None, photo_bpm=None,
           first=None, last=None, hold_first=0, hold_last=0, enhance_a=0, chaos=0.7, vignette_a=0,
           mute=True, clip_seconds=2, trims=None, overlap=0.4, crf=23, fade_in=0.7, fade_out=0.7):
    if effects is None:
        effects = {name: 1 for name in DEFAULT_ON}  # effect -> strength (0 soft, 1 medium, 2 hard)
    amount = lambda name: STRENGTH[name][effects[name]] if name in effects else 0  # 0 = effect is off
    zoom_a, drift, shake_a, flash_a, whip_s, blend_s, split_a, collage_s = map(amount, [
        "Zoom on beat", "Slow drift zoom", "Shake", "White flash", "Whip pan", "Crossfade", "RGB split", "Collage"])
    on = "Fade in/out" in effects  # fade in and fade out have their own seconds
    fade_in_s, fade_out_s = (fade_in if on else 0), (fade_out if on else 0)
    chosen = [Path(p) for p in (first, last) if p]
    free = [p for p in Path(folder).iterdir() if not any(p.samefile(c) for c in chosen)]  # first/last are never used twice
    photos = sorted((p for p in free if p.suffix.lower() in PHOTO_EXT), key=sort[0])  # sort = (photo order, video order)
    clips_in_order = sorted((p for p in free if p.suffix.lower() in VIDEO_EXT), key=sort[1])
    total = len(photos) + len(clips_in_order)
    spots = {int((j + 0.5) * total / len(clips_in_order)): v for j, v in enumerate(clips_in_order)}  # videos spread evenly
    pics = iter(photos)
    files = [spots[k] if k in spots else next(pics) for k in range(total)]
    found = len(files) + len(chosen)
    y, seconds, cut = load_audio(audio, start, end)
    h1, h2 = (hold_first if first else 0), (hold_last if last else 0)  # seconds a held photo stays
    if h1 < 0 or h2 < 0 or h1 + h2 >= seconds:
        raise ValueError("The hold times don't fit in the video.")
    fps = 60 if "60 fps" in effects else FPS
    overlay = "Collage" in effects or any(name in effects for name in STYLES)  # videos go on top of the photo screens
    dur = max(1, int(clip_seconds * fps))  # how long a video stays on screen
    lead = [Path(first)] if first and not h1 else []  # without a hold they are timed like the others
    tail = [Path(last)] if last and not h2 else []
    step, extra = (60 / photo_bpm if photo_bpm else None), len(lead) + len(tail)
    videos = [p for p in files if p.suffix.lower() in VIDEO_EXT]
    clips = {}
    if videos:  # find the best parts, then every part takes k photo slots
        info = scan_all(videos, size, progress, trims or {})
        parts = choose_parts(info, clip_seconds, max(1, int(0.85 * (seconds - h1 - h2) / clip_seconds)))
        photos = len(files) - len(videos) + extra
        if photo_bpm:
            k = max(1, round(clip_seconds / step))
        elif photos:  # the photos share what is left of the time, so a clip stays about clip_seconds long
            k = max(1, round(clip_seconds * photos / (seconds - h1 - h2 - clip_seconds * sum(map(len, parts.values())))))
        else:
            k = 1
        clips = {p: [Clip(p, s, a, b, 1 if overlay else k, info[p][1], aspect_of(p)) for s, _, a, b in sorted(found_parts)]
                 for p, found_parts in parts.items()}
    rest = expand([p for p in files if p in clips or p.suffix.lower() in PHOTO_EXT], clips)
    slots_of = lambda item: item.slots if isinstance(item, Clip) else 1
    if photo_bpm:  # one slot per photo beat, stops when the photos or the time run out
        fit, kept, used = int(np.ceil((seconds - h1 - h2) / step - 1e-6)) - extra, 0, 0
        while kept < len(rest) and used + slots_of(rest[kept]) <= fit:
            used, kept = used + slots_of(rest[kept]), kept + 1
        rest = rest[:kept]
        seconds = min(seconds, h1 + h2 + (used + extra) * step)
    timed = lead + rest + tail
    ordered = ([Path(first)] if h1 else []) + timed + ([Path(last)] if h2 else [])
    weights = [slots_of(item) for item in ordered]
    n, m, total = len(ordered), sum(slots_of(item) for item in timed), int(seconds * fps + 1e-6)
    t0, t1 = h1, seconds - h2  # the timed photos fill the time between the two held photos
    room = int((t1 - t0) * fps + 1e-6)
    if not m:
        raise ValueError("No photos or videos found.")
    if m > room:
        raise ValueError(f"Too many photos and clips for a {t1 - t0:.0f} sec video (needs {m}, fits {room}).")

    if photo_bpm:
        starts = t0 + np.arange(m) * step
        grid = [*starts, t1]
    else:
        beats = librosa.beat.beat_track(y=y, sr=RATE, bpm=audio_bpm, units="time")[1]
        grid = [t0, *[b for b in beats if t0 + 0.2 < b < t1 - 0.2], t1]
        slots = len(grid) - 1
        bounds = np.arange(slots + 1) * m // slots  # how many photos come before each beat
        if "Speed ramp" in effects:  # loud parts get more photos, smoothed over ~8 beats so it changes gently
            loud = np.array([np.sqrt(np.mean(y[int(a * RATE):int(b * RATE)] ** 2)) for a, b in zip(grid, grid[1:])])
            kernel = np.hanning(19)[1:-1]
            loud = np.convolve(np.pad(loud, 8, mode="edge"), kernel / kernel.sum(), mode="valid")
            weight = np.cumsum([0, *(loud / (loud.max() or 1) + amount("Speed ramp"))])
            bounds = np.round(weight / weight[-1] * m).astype(int)
        if m <= slots:  # few photos: every cut is on a beat
            order = np.arange(m)
            beat = np.searchsorted(bounds, order, side="right") - 1 if "Speed ramp" in effects else order * slots // m
            beat = np.minimum(np.maximum.accumulate(beat - order) + order, slots - m + order)  # no beat twice
            starts = [grid[b] for b in beat]
        else:  # many photos: a burst per beat, first one on the beat
            starts = np.concatenate([np.linspace(grid[j], grid[j + 1], bounds[j + 1] - bounds[j], endpoint=False)
                                     for j in range(slots)])
    first_slot = np.cumsum([0] + [slots_of(item) for item in timed])[:-1]  # a clip starts at its first slot
    starts = ([0] if h1 else []) + [starts[j] for j in first_slot] + ([t1] if h2 else [])
    # turn times into frames, every photo gets 1 frame and every clip as many frames as slots
    offs = np.cumsum([0] + weights)[:-1]
    cuts = np.maximum.accumulate(np.round(np.array(starts) * fps).astype(int) - offs) + offs
    cuts = [*np.minimum(cuts, total - sum(weights) + offs), total]
    cuts[0] = 0  # the first photo starts right away
    hits = {round(b * fps): i for i, b in enumerate(grid[:-1])}  # frame -> beat number
    held = ({0} if h1 else set()) | ({n - 1} if h2 else set())

    fade_audio = ["-af", f"afade=t=out:st={max(total / fps - fade_out_s, 0)}:d={fade_out_s}"] if fade_out_s else []
    audio_in = cut
    voices = [(item, cuts[i] / fps, (cuts[i + 1] - cuts[i]) / fps) for i, item in enumerate(ordered)
              if isinstance(item, Clip) and item.sound]
    if voices and not mute:  # the song plus the sound of the clips
        progress(0, "Mixing sound")
        audio_in = ["-i", mix_audio(cut, voices, total / fps)]
    video = subprocess.Popen(
        [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}",
         "-r", str(fps), "-i", "-", *audio_in, "-map", "0:v", "-map", "1:a", "-t", str(total / fps), *fade_audio,
         "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", "-c:a", "aac", out],
        stdin=subprocess.PIPE)
    w, h = size
    white, black = Image.new("RGB", size, "white"), Image.new("RGB", size)
    step30 = 30 / fps  # keeps effects equally long at 30 and 60 fps
    punch = shake = flash = split = 0
    last_flash, previous, still = -fps, None, (None, None)  # still = the last frame written and its bytes
    board, flying, scene_end, mode = None, [], -1, None  # a scene is a collage or a pile of cards, 2 to 4 sec
    styles = [name for name in STYLES if name in effects]
    options = (["Collage"] if "Collage" in effects else []) + (["Pile"] if styles else [])  # kinds of scene
    collage = Collage(size, overlap, collage_s, fps, lambda im: look(im, enhance_a, vignette_a))
    progress(0, "Exporting")
    for i, path in enumerate(ordered):  # only this photo and the previous one are in memory
        clip = isinstance(path, Clip)
        begin, length = cuts[i], cuts[i + 1] - cuts[i]
        photo = None
        if not clip:
            with Image.open(path) as im:
                im.draft("RGB", (max(size), max(size)))  # loads big JPGs faster
                photo = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), size, Image.LANCZOS)
            photo = look(photo, enhance_a, vignette_a)
        full = i in held or not options  # held photos, and videos or photos without a screen, are shown whole
        if not full and begin >= scene_end:  # a new screen starts, 2 to 4 sec
            mode = random.choice(options)
            shot = photo
            if clip:  # the backdrop is the first frame of the video
                first_frame = clip_frames(path, 1, fps, size)
                shot = next(first_frame)
                first_frame.close()
            scene_end = begin + int(random.uniform(2, 4) * fps)
            if mode == "Pile":
                board, flying = backdrop(shot), []
                collage.clear_photos()
            else:
                collage.start(shot)
        frames = None
        if full:
            if clip:
                frames = clip_frames(path, length, fps, size)
        elif clip:
            collage.add(begin, dur, None, path)  # a video on top of the screen, for its own length
        elif mode == "Collage":
            collage.add(begin, length, photo)
        else:  # this photo becomes a card
            style = random.choice(styles)  # truly random, the randomness slider does not touch this
            card, x, y = make_card(photo, amount(style), chaos)
            if style == "Photo stack":  # stays on the pile
                board = board.copy()
                board.paste(card, (x, y), card)
            else:  # Rain and Shoot fly through and leave the screen
                start, end, air = launch(style, card, x, y, w, h, length / fps)
                flying.append((card, start, end, begin, begin + int(air * fps), style))
        whip = int(fps * whip_s) if previous and begin in hits else 0
        blend = min(int(fps * blend_s), length) if previous else 0
        for k, f in enumerate(range(begin, cuts[i + 1])):
            if "Smooth zoom" in effects:
                punch *= 0.85 ** step30
            else:
                punch = max(punch - zoom_a / 4 * step30, 0)
            shake, flash, split = shake * 0.7 ** step30, flash * 0.6 ** step30, split * 0.7 ** step30
            if f in hits:
                punch, shake, split = zoom_a, 1, 1
                if flash_a and hits[f] % 4 == 0 and f - last_flash >= fps:
                    flash, last_flash = flash_a, f
            if frames:
                photo = look(next(frames), enhance_a, vignette_a)
            if full:
                base = photo
            elif mode == "Collage":
                base = collage.frame(f)
            else:  # cards on the pile, the videos on top
                flying = [c for c in flying if c[4] > f]  # cards that left the screen are gone
                base = collage.paint(pile(board, flying, f) if flying else board, f)
            zoom = punch + shake_a * shake + min(k / fps * drift, 3 * drift)
            frame = base
            if zoom > 0.002:
                bx, by = w * zoom / 2, h * zoom / 2
                dx = 0.4 * shake_a * w * shake * np.sin(f * 2.5 * step30)
                dy = 0.4 * shake_a * h * shake * np.cos(f * 3.1 * step30)
                frame = base.resize(size, Image.BILINEAR, box=(bx + dx, by + dy, w - bx + dx, h - by + dy))  # bilinear is faster, the zoom moves anyway
            if k < whip:  # slide in with sideways blur
                offset = int(w * (1 - (k + 1) / (whip + 1)))
                canvas = Image.new("RGB", size)
                canvas.paste(previous, (offset - w, 0))
                canvas.paste(frame, (offset, 0))
                frame = canvas.resize((w // 20, h)).resize(size)
            elif k < blend:
                frame = Image.blend(previous, frame, (k + 1) / (blend + 1))
            if split_a and split * split_a * w / 1080 >= 1:
                frame = split_rgb(frame, int(split * split_a * w / 1080))
            if flash > 0.02:
                frame = Image.blend(frame, white, flash)
            if fade_in_s or fade_out_s:
                level = min(1, f / (fps * fade_in_s) if fade_in_s else 1, (total - 1 - f) / (fps * fade_out_s) if fade_out_s else 1)
                if level < 1:
                    frame = Image.blend(black, frame, level)
            data = still[1] if frame is still[0] else frame.tobytes()  # an unchanged frame is not converted again
            video.stdin.write(data)
            still = (frame, data)
            if f % 4 == 0:
                progress((f + 1) / total, "Exporting")
        previous = base
    collage.clear_photos()
    collage.tiles = []
    video.stdin.close()
    if video.wait():
        raise RuntimeError("Export failed, see the black window.")
    if audio_in is not cut:
        os.remove(audio_in[1])
    progress(1, "Exporting")
    return n, found

PREVIEW = (480, 270)  # size of the picture in the trim window
PREVIEW_FPS = 25

def popup(parent, title, text):  # a styled message instead of the plain system box
    win = ctk.CTkToplevel(parent)
    win.title(title)
    win.geometry("440x230")
    win.configure(fg_color=BG)
    win.transient(parent)
    ctk.CTkLabel(win, text=title, font=ctk.CTkFont(size=18, weight="bold"), text_color=TEXT).pack(anchor="w", padx=24, pady=(22, 6))
    ctk.CTkLabel(win, text=text, text_color=MUTED, wraplength=390, justify="left").pack(anchor="w", padx=24)
    ctk.CTkButton(win, text="OK", width=110, fg_color=ACCENT, hover_color=ACCENT_HOVER, command=win.destroy).pack(
        side="right", padx=24, pady=20)

def help_window(parent):  # the explanation of every part, in the same style as the rest
    win = ctk.CTkToplevel(parent)
    win.title("ClipSync help")
    win.geometry("620x700")
    win.configure(fg_color=BG)
    win.transient(parent)
    ctk.CTkLabel(win, text="How ClipSync works", font=ctk.CTkFont(size=20, weight="bold"), text_color=TEXT).pack(
        anchor="w", padx=24, pady=(22, 8))
    box = ctk.CTkTextbox(win, fg_color=CARD, text_color=TEXT, corner_radius=16, wrap="word", font=ctk.CTkFont(size=13))
    box.pack(fill="both", expand=True, padx=24, pady=(0, 12))
    box.insert("1.0", HELP + "\n\nTrim window: Space plays or pauses, I marks the start and O the end of a part, "
               "the arrow keys step one frame (Shift + arrows: one second), drag the grey strip on top to move through the video, right-click removes a part.")
    box.configure(state="disabled")
    ctk.CTkButton(win, text="Close", width=120, fg_color=ACCENT, hover_color=ACCENT_HOVER, command=win.destroy).pack(
        anchor="e", padx=24, pady=(0, 20))

def trim_window(root, folder, trims, note):  # pick the parts of each video that may be used, with a smooth preview
    videos = sorted((p for p in Path(folder).iterdir() if p.suffix.lower() in VIDEO_EXT), key=by_name) if folder else []
    if not videos:
        return popup(root, "No videos", "Pick a folder with videos first.")
    win = ctk.CTkToplevel(root)
    win.title("Trim videos")
    win.geometry("1040x680")
    win.minsize(980, 620)
    win.configure(fg_color=BG)
    win.transient(root)
    W, PAD = 700, 20
    FW, FH = PREVIEW
    length = {p: probe(p)[0] or 1 for p in videos}
    frame_len = {p: 1 / fps_of(p) for p in videos}  # one frame of each video, for the arrow keys
    cur = {"p": videos[0], "proc": None, "pos": 0.0, "seek": 0.0, "clock": 0.0, "playing": False, "want": None,
           "last": 0.0, "drag": None, "show": True, "n": 0, "closed": False, "in": None, "img": None}
    mark = lambda t: f"{int(t // 60)}:{int(t % 60):02d}"
    x_of = lambda t: PAD + t / length[cur["p"]] * W
    t_of = lambda x: min(max((x - PAD) / W, 0), 1) * length[cur["p"]]
    parts = lambda: trims.get(cur["p"], [])

    side = ctk.CTkScrollableFrame(win, width=250, fg_color=CARD, corner_radius=16)
    side.pack(side="left", fill="y", padx=(18, 0), pady=18)
    box = ctk.CTkFrame(win, fg_color=CARD, corner_radius=16)
    box.pack(side="left", fill="both", expand=True, padx=18, pady=18)
    buttons = {}
    for p in videos:
        buttons[p] = ctk.CTkButton(side, text=p.name, anchor="w", height=46, corner_radius=10, fg_color=CARD_LIGHT,
                                   hover_color=ACCENT_HOVER, text_color=TEXT, command=lambda p=p: select(p))
        buttons[p].pack(fill="x", padx=8, pady=3)
    title_label = ctk.CTkLabel(box, text="", font=ctk.CTkFont(size=17, weight="bold"), text_color=TEXT)
    title_label.pack(anchor="w", padx=22, pady=(18, 10))
    screen = ctk.CTkLabel(box, text="", width=FW, height=FH, fg_color="#000000", corner_radius=14)
    screen.pack(padx=22)
    controls = ctk.CTkFrame(box, fg_color="transparent")
    controls.pack(fill="x", padx=22, pady=12)
    play_button = ctk.CTkButton(controls, text="Play", width=110, fg_color=ACCENT, hover_color=ACCENT_HOVER,
                                command=lambda: toggle())
    play_button.pack(side="left")
    when_label = ctk.CTkLabel(controls, text="", text_color=MUTED, width=120)
    when_label.pack(side="left", padx=14)
    ctk.CTkButton(controls, text="Mark start  (I)", width=120, fg_color=CARD_LIGHT, hover_color=CARD_HOVER,
                  command=lambda: mark_in()).pack(side="left", padx=4)
    ctk.CTkButton(controls, text="Mark end  (O)", width=120, fg_color=CARD_LIGHT, hover_color=CARD_HOVER,
                  command=lambda: mark_out()).pack(side="left", padx=4)
    ctk.CTkButton(controls, text="Done", width=100, fg_color=ACCENT, hover_color=ACCENT_HOVER,
                  command=lambda: close()).pack(side="right")
    timeline = tk.Canvas(box, width=W + 2 * PAD, height=92, bg=CARD, highlightthickness=0)
    timeline.pack(padx=22)
    info_label = ctk.CTkLabel(box, text="", text_color=MUTED, wraplength=W + 40, justify="left")
    info_label.pack(anchor="w", padx=22, pady=(8, 4))
    actions = ctk.CTkFrame(box, fg_color="transparent")
    actions.pack(fill="x", padx=22, pady=(4, 6))
    ctk.CTkButton(actions, text="Clear this video", width=150, fg_color=CARD_LIGHT, hover_color=CARD_HOVER,
                  command=lambda: clear(False)).pack(side="left")
    ctk.CTkButton(actions, text="Clear all", width=110, fg_color=CARD_LIGHT, hover_color=CARD_HOVER,
                  command=lambda: clear(True)).pack(side="left", padx=8)
    ctk.CTkLabel(actions, text="Space play  ·  I / O mark a part  ·  arrows step a frame  ·  right-click removes",
                 text_color=MUTED).pack(side="left", padx=12)

    def stop():  # stop decoding the preview
        if cur["proc"]:
            cur["proc"].kill()
            cur["proc"].stdout.close()
            cur["proc"].wait()
            cur["proc"] = None

    def seek(t):  # decode the preview from second t
        stop()
        cur.update(seek=t, pos=t, clock=time.time(), n=0, show=True)
        cur["proc"] = subprocess.Popen([FFMPEG, "-v", "error", "-ss", str(t), "-i", str(cur["p"]), "-an", "-vf",
                                        f"fps={PREVIEW_FPS},scale={FW}:{FH}:force_original_aspect_ratio=decrease,"
                                        f"pad={FW}:{FH}:(ow-iw)/2:(oh-ih)/2", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

    def toggle():  # play or pause, the sound is not played here
        if cur["playing"]:
            cur["playing"] = False
            play_button.configure(text="Play")
            stop()
        else:
            if cur["pos"] >= length[cur["p"]] - 0.2:
                cur["pos"] = 0.0
            cur["playing"] = True
            play_button.configure(text="Pause")
            seek(cur["pos"])

    def step(delta):  # arrow keys move the playhead, Shift + arrows one second; stepping pauses the video
        if cur["playing"]:
            toggle()
        cur["pos"] = cur["want"] = min(max(cur["pos"] + delta, 0), length[cur["p"]])

    def mark_in():  # start of a part, at the playhead
        cur["in"] = cur["pos"]
        draw()

    def mark_out():  # end of the part, the part is kept if it is long enough
        if cur["in"] is None:
            return info_label.configure(text="Press I first to mark where the part starts.")
        a, b = sorted((cur["in"], cur["pos"]))
        cur["in"] = None
        if b - a >= 0.3:
            trims.setdefault(cur["p"], []).append([a, b])
            tidy()
        else:
            draw()

    def draw_head():  # the playhead, a thin white line
        timeline.delete("head")
        x = x_of(cur["pos"])
        timeline.create_line(x, 0, x, 72, fill="white", width=2, tags="head")
        timeline.create_oval(x - 4, 0, x + 4, 8, fill="white", outline="", tags="head")

    def tick():  # about 30 times a second: moves the picture and the playhead
        if cur["closed"]:
            return
        now = time.time()
        if cur["want"] is not None and now - cur["last"] > 0.12:  # scrubbing, decode at the new place
            cur["last"], t, cur["want"] = now, cur["want"], None
            seek(t)
        if cur["playing"]:
            cur["pos"] = cur["seek"] + (now - cur["clock"])
            if cur["pos"] >= length[cur["p"]]:
                cur["playing"] = False
                play_button.configure(text="Play")
                stop()
                cur["pos"] = length[cur["p"]]
            cur["show"] = True
        if cur["show"] and cur["proc"]:
            need = int((cur["pos"] - cur["seek"]) * PREVIEW_FPS) + 1 if cur["playing"] else cur["n"] + 1
            raw = None
            while cur["n"] < need:
                chunk = cur["proc"].stdout.read(FW * FH * 3)
                if len(chunk) < FW * FH * 3:
                    break
                raw, cur["n"] = chunk, cur["n"] + 1
            if raw:
                cur["img"] = ctk.CTkImage(light_image=Image.frombytes("RGB", (FW, FH), raw), size=(FW, FH))
                screen.configure(image=cur["img"])
            cur["show"] = cur["playing"]
        draw_head()
        when_label.configure(text=f"{mark(cur['pos'])} / {mark(length[cur['p']])}")
        win.after(33, tick)

    def draw():  # the timeline: the strip, the parts, the start marker and the time ticks
        timeline.delete("all")
        d = length[cur["p"]]
        step_s = next((s for s in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800) if d / s <= 14), 3600)
        timeline.create_rectangle(PAD, 4, PAD + W, 12, fill=CARD_HOVER, outline="")  # grey strip on top: move through
        timeline.create_rectangle(PAD, 22, PAD + W, 62, fill=CARD_LIGHT, outline="")
        for a, b in parts():
            timeline.create_rectangle(x_of(a), 22, x_of(b), 62, fill=ACCENT, outline="")
            for x in (x_of(a), x_of(b)):
                timeline.create_rectangle(x - 2, 16, x + 2, 68, fill="white", outline="")
        if cur["in"] is not None:
            timeline.create_line(x_of(cur["in"]), 14, x_of(cur["in"]), 70, fill="#4ADE80", width=3)
        for t in range(0, int(d) + 1, step_s):
            x = x_of(t)
            timeline.create_line(x, 72, x, 76, fill="#5A6172")
            timeline.create_text(x, 86, text=mark(t), fill=MUTED, font=("Segoe UI", 8))
        title_label.configure(text=cur["p"].name)
        used = parts()
        info_label.configure(text="Nothing selected: the whole video is used" if not used else
                             "Used: " + ", ".join(f"{mark(a)} to {mark(b)}" for a, b in sorted(used))
                             + f"   ({sum(b - a for a, b in used):.0f} sec)")
        draw_head()

    def refresh():  # the list on the left with the number of parts per video
        for p, b in buttons.items():
            count = len(trims.get(p, []))
            b.configure(text=p.name + (f"   {count} part{'s' if count > 1 else ''}" if count else ""),
                        fg_color=ACCENT if p == cur["p"] else CARD_LIGHT)
        note.set(f"{len(trims)} trimmed" if trims else "")
        draw()

    def tidy():  # drop tiny parts and join parts that touch
        merged = []
        for a, b in sorted(r for r in parts() if r[1] - r[0] >= 0.3):
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        if merged:
            trims[cur["p"]] = merged
        else:
            trims.pop(cur["p"], None)
        refresh()

    def press(e):  # on the grey strip: move the playhead, on the bar: make or change a part
        t = t_of(e.x)
        if e.y < 16:
            cur.update(drag="scrub", want=t, pos=t)
            return
        for r in parts():
            if abs(e.x - x_of(r[0])) <= 8:
                cur["drag"] = ("a", r, 0)
            elif abs(e.x - x_of(r[1])) <= 8:
                cur["drag"] = ("b", r, 0)
            elif r[0] < t < r[1]:
                cur["drag"] = ("move", r, t - r[0])
            else:
                continue
            break
        else:
            r = [t, t]
            trims.setdefault(cur["p"], []).append(r)
            cur["drag"] = ("new", r, t)

    def drag(e):
        if not cur["drag"]:
            return
        if cur["drag"] == "scrub":
            cur["want"] = cur["pos"] = t_of(e.x)
            return
        mode, r, anchor = cur["drag"]
        t = t_of(e.x)
        if mode == "a":
            r[0] = min(t, r[1])
        elif mode == "b":
            r[1] = max(t, r[0])
        elif mode == "new":
            r[:] = sorted((anchor, t))
        else:
            a = min(max(t - anchor, 0), length[cur["p"]] - (r[1] - r[0]))
            r[:] = [a, a + r[1] - r[0]]
        draw()

    def release(e):
        if cur["drag"] == "scrub":
            cur["drag"] = None
            cur["want"] = t_of(e.x)
        elif cur["drag"]:
            cur["drag"] = None
            tidy()

    def remove(e):  # right-click removes the part under the cursor
        t = t_of(e.x)
        trims[cur["p"]] = [r for r in parts() if not r[0] <= t <= r[1]]
        tidy()

    def select(p):  # another video: its own parts, from the start
        stop()
        cur.update(p=p, playing=False, pos=0.0)
        cur["in"] = None
        play_button.configure(text="Play")
        refresh()
        seek(0.0)

    def clear(everything):
        if everything:
            trims.clear()
        trims.pop(cur["p"], None)
        cur["in"] = None
        refresh()

    def close():
        cur["closed"] = True
        for key in keys:
            win.unbind_all(key)
        stop()
        note.set(f"{len(trims)} trimmed" if trims else "")
        win.destroy()

    timeline.bind("<Button-1>", press)
    timeline.bind("<B1-Motion>", drag)
    timeline.bind("<ButtonRelease-1>", release)
    for button in ("<Button-2>", "<Button-3>"):
        timeline.bind(button, remove)
    keys = {"<space>": lambda: toggle(), "i": lambda: mark_in(), "o": lambda: mark_out(),
            "<Left>": lambda: step(-frame_len[cur["p"]]), "<Right>": lambda: step(frame_len[cur["p"]]),
            "<Shift-Left>": lambda: step(-1), "<Shift-Right>": lambda: step(1)}
    for key, action in keys.items():  # bound to the whole app, so they work wherever the focus is in this window
        win.bind_all(key, lambda e, action=action: action() if not cur["closed"] else None)
    win.protocol("WM_DELETE_WINDOW", close)
    win.after(200, lambda: (win.lift(), win.focus_force()))
    refresh()
    seek(0.0)
    tick()

def main():
    ctk.set_appearance_mode("dark")
    root = ctk.CTk()
    root.title("ClipSync")
    root.geometry("1040x740")
    root.minsize(980, 700)
    root.configure(fg_color=BG)
    folder, audio, audio_name, media_info = tk.StringVar(), tk.StringVar(), tk.StringVar(), tk.StringVar(value="Choose a photo folder")
    shape, photo_order, video_order = tk.StringVar(value="9:16"), tk.StringVar(value="Name"), tk.StringVar(value="Name")
    start, end = tk.StringVar(value="0:00"), tk.StringVar(value="1:00")
    ticks = {name: tk.BooleanVar(value=name in DEFAULT_ON) for name in EFFECTS}
    levels = {name: tk.StringVar(value=labels(name)[1]) for name in STRENGTH}
    bpm = tk.StringVar()
    enh, vig, chaos, lap = tk.DoubleVar(value=0), tk.DoubleVar(value=0), tk.DoubleVar(value=70), tk.DoubleVar(value=40)
    ref, ref_name, view = tk.StringVar(), tk.StringVar(), {}
    speed, photo_bpm = tk.StringVar(value="Auto"), tk.StringVar()
    mute, clip_sec, status = tk.BooleanVar(value=True), tk.StringVar(value="2"), tk.StringVar(value="Pick a folder and a song to start")
    quality = tk.StringVar(value="Medium")
    fade_in, fade_out = tk.StringVar(value="0.7"), tk.StringVar(value="0.7")
    clock = {"label": None, "start": 0, "last": 0}
    trims, trim_note = {}, tk.StringVar()  # video -> [[start, end], ...] the parts that may be used
    audio.trace_add("write", lambda *_: audio_name.set(os.path.basename(audio.get())))

    def card(parent):
        return ctk.CTkFrame(parent, fg_color=CARD, corner_radius=16)

    def heading(parent, text):
        ctk.CTkLabel(parent, text=text, font=ctk.CTkFont(size=16, weight="bold"), text_color=TEXT).pack(
            anchor="w", padx=18, pady=(16, 6))

    def line(parent):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill="x", padx=18, pady=(0, 16))
        return frame

    def hint(parent, text):
        return ctk.CTkLabel(parent, text=text, text_color=MUTED)

    def secondary(parent, text, command, width=None):
        return ctk.CTkButton(parent, text=text, command=command, width=width or 140, fg_color=CARD_LIGHT,
                             hover_color=CARD_HOVER, text_color=TEXT)

    def pick_folder():
        chosen = filedialog.askdirectory()
        if chosen:
            folder.set(chosen)

    def count_media(*_):  # how many photos and videos the folder has, other folder means other trims
        trims.clear()
        trim_note.set("")
        path = Path(folder.get()) if folder.get() else None
        if path and path.is_dir():
            files = list(path.iterdir())
            photos = sum(p.suffix.lower() in PHOTO_EXT for p in files)
            videos = sum(p.suffix.lower() in VIDEO_EXT for p in files)
            media_info.set(f"{path.name}: {photos} photos, {videos} videos")

    folder.trace_add("write", count_media)

    def pick_audio():
        chosen = filedialog.askopenfilename()
        if chosen:
            audio.set(chosen)
            bpm.set("")  # a new song has a new BPM

    def check_bpm():
        if not audio.get():
            return popup(root, "Oops", "Pick an audio file first.")
        try:
            status.set("Checking BPM...")
            root.update()
            bpm.set(f"{detect_bpm(audio.get(), to_seconds(start.get()), to_seconds(end.get())):.1f}")
            status.set("BPM found. You can still type your own.")
        except Exception as error:
            popup(root, "Oops", str(error))

    def photo_row(parent, text):  # a photo that is always used first or last, with how long it stays
        path, name, hold = tk.StringVar(), tk.StringVar(), tk.StringVar()

        def pick():
            chosen = filedialog.askopenfilename(filetypes=[("Photos", "*.jpg *.jpeg *.png")])
            if chosen:
                path.set(chosen)
                name.set(os.path.basename(chosen))

        def clear():
            path.set("")
            name.set("")

        row = line(parent)
        ctk.CTkLabel(row, text=text, width=95, anchor="w", text_color=TEXT).pack(side="left")
        secondary(row, "Pick", pick, 80).pack(side="left")
        ctk.CTkLabel(row, textvariable=name, text_color=MUTED, width=170, anchor="w").pack(side="left", padx=10)
        ctk.CTkLabel(row, text="Hold (sec)", text_color=MUTED).pack(side="left")
        ctk.CTkEntry(row, textvariable=hold, width=70).pack(side="left", padx=8)
        secondary(row, "Clear", clear, 80).pack(side="left")
        return path, hold

    def show_preview():  # the reference photo before (left) and after (right) the photo settings
        view["job"] = None
        if not ref.get():
            return
        size = (1080, 1920) if shape.get() == "9:16" else (1080, 1080)
        try:
            if view.get("key") != (ref.get(), size):  # load and crop only when the photo or format changes
                with Image.open(ref.get()) as im:
                    im.draft("RGB", (max(size), max(size)))
                    view["base"] = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), size, Image.LANCZOS)
                view["key"] = (ref.get(), size)
            base = view["base"]
            after = look(base, enh.get() / 100, vig.get() / 100)
        except Exception as error:
            return popup(root, "Oops", str(error))
        pw = 260
        pair = Image.new("RGB", (pw * 2 + 10, pw * size[1] // size[0]), "white")
        for x, img in ((0, base), (pw + 10, after)):
            pair.paste(img.resize((pw, pair.height), Image.LANCZOS), (x, 0))
        if not (view.get("win") and view["win"].winfo_exists()):
            view["win"] = ctk.CTkToplevel(root)
            view["win"].title("Preview")
            view["win"].configure(fg_color=BG)
            view["win"].geometry(f"+{root.winfo_x() + root.winfo_width() + 10}+{root.winfo_y()}")
            ctk.CTkLabel(view["win"], text="Left: original, right: with your settings", text_color=MUTED).pack(
                padx=20, pady=(16, 8))
            view["label"] = ctk.CTkLabel(view["win"], text="")
            view["label"].pack(padx=20, pady=(0, 20))
        view["image"] = ctk.CTkImage(light_image=pair, size=pair.size)  # keep a reference or the picture disappears
        view["label"].configure(image=view["image"])

    def soon(*_):  # redraw the preview shortly after the last change
        if view.get("job"):
            root.after_cancel(view["job"])
        view["job"] = root.after(150, show_preview)

    def pick_ref():
        chosen = filedialog.askopenfilename(initialdir=folder.get() or None, filetypes=[("Photos", "*.jpg *.jpeg *.png")])
        if chosen:
            ref.set(chosen)
            ref_name.set(os.path.basename(chosen))
            show_preview()
            if view.get("win"):
                view["win"].lift()

    shape.trace_add("write", soon)

    def show(fraction, label):  # progress bar and the estimated time left
        now = time.time()
        if label != clock["label"]:
            clock.update(label=label, start=now)
        if fraction < 1 and now - clock["last"] < 0.2:
            return
        clock["last"] = now
        bar.set(fraction)
        left = (now - clock["start"]) * (1 - fraction) / fraction if fraction > 0.02 else 0
        text = f"{label}: {fraction * 100:.0f}%"
        if left >= 1:
            text += f", about {int(left // 60)} min {int(left % 60)} sec left" if left >= 60 else f", about {int(left)} sec left"
            text += f" (done around {time.strftime('%H:%M', time.localtime(now + left))})" if label == "Exporting" else ""
        status.set(text)
        root.update()

    def apply_style(name):  # sets the effects of a style, the other settings stay as they are
        desc, on = STYLE_PRESETS[name]
        for n in EFFECTS:
            ticks[n].set(n in on)
        chaos.set(90 if name == "Chaos" else 70)
        status.set(f"{name}: {desc}")

    def save_preset():  # every setting, and the trimmed parts by video file name
        out = filedialog.asksaveasfilename(defaultextension=".json", initialfile="clipsync_preset.json",
                                           filetypes=[("Preset", "*.json")])
        if not out:
            return
        data = {"folder": folder.get(), "audio": audio.get(), "shape": shape.get(), "photo_order": photo_order.get(),
                "video_order": video_order.get(), "start": start.get(), "end": end.get(), "bpm": bpm.get(),
                "speed": speed.get(), "photo_bpm": photo_bpm.get(), "mute": mute.get(), "clip_sec": clip_sec.get(),
                "quality": quality.get(), "fade_in": fade_in.get(), "fade_out": fade_out.get(), "enh": enh.get(),
                "vig": vig.get(), "chaos": chaos.get(), "overlap": lap.get(),
                "effects": {n: v.get() for n, v in ticks.items()}, "levels": {n: v.get() for n, v in levels.items()},
                "first": first.get(), "last": last.get(), "first_hold": first_hold.get(), "last_hold": last_hold.get(),
                "trims": {p.name: v for p, v in trims.items()}}
        Path(out).write_text(json.dumps(data, indent=1), encoding="utf-8")
        status.set(f"Preset saved: {os.path.basename(out)}")

    def load_preset():  # the trims are used for every video with the same file name in the folder
        path = filedialog.askopenfilename(filetypes=[("Preset", "*.json")])
        if not path:
            return
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for var, key in ((shape, "shape"), (photo_order, "photo_order"), (video_order, "video_order"), (start, "start"),
                         (end, "end"), (bpm, "bpm"), (speed, "speed"), (photo_bpm, "photo_bpm"), (mute, "mute"),
                         (clip_sec, "clip_sec"), (quality, "quality"), (fade_in, "fade_in"), (fade_out, "fade_out"),
                         (enh, "enh"), (vig, "vig"), (chaos, "chaos"), (lap, "overlap"), (audio, "audio"),
                         (first, "first"), (last, "last"), (first_hold, "first_hold"), (last_hold, "last_hold")):
            if key in data:
                var.set(data[key])
        for name, on in data.get("effects", {}).items():
            if name in ticks:
                ticks[name].set(on)
        for name, level in data.get("levels", {}).items():
            if name in levels:
                levels[name].set(level)
        folder.set(data.get("folder", ""))  # this clears the trims, they are added again below
        saved = data.get("trims", {})
        if folder.get() and Path(folder.get()).is_dir():
            trims.update({p: [list(r) for r in saved[p.name]] for p in Path(folder.get()).iterdir() if p.name in saved})
        trim_note.set(f"{len(trims)} trimmed" if trims else "")
        status.set(f"Preset loaded: {os.path.basename(path)}")

    def create():
        if not folder.get() or not audio.get():
            return popup(root, "Oops", "Pick a photo folder and an audio file first.")
        out = filedialog.asksaveasfilename(defaultextension=".mp4", initialfile="clipsync.mp4",
                                           filetypes=[("MP4 video", "*.mp4")])
        if not out:
            return
        if os.path.abspath(out) == os.path.abspath(audio.get()):
            return popup(root, "Oops", "Don't save over your audio file.")
        button.configure(state="disabled")
        bar.set(0)
        status.set("")
        try:
            if speed.get() == "Own" and not photo_bpm.get().strip():
                raise ValueError("Fill in your photo BPM, or pick Auto.")
            hold = lambda var: float(var.get().strip().replace(",", ".") or 0)
            picked = {name: labels(name).index(levels[name].get()) if name in STRENGTH else 1
                      for name in EFFECTS if ticks[name].get()}
            used, found = render(folder.get(), audio.get(), (1080, 1920) if shape.get() == "9:16" else (1080, 1080),
                   (SORTS[photo_order.get()], SORTS[video_order.get()]), to_seconds(start.get()), to_seconds(end.get()), out,
                   show, picked, to_bpm(bpm.get()),
                   to_bpm(photo_bpm.get()) if speed.get() == "Own" else None,
                   first.get() or None, last.get() or None, hold(first_hold), hold(last_hold), enh.get() / 100, chaos.get() / 100, vig.get() / 100,
                   mute.get(), max(float(clip_sec.get().strip().replace(",", ".") or 2), 0.3),
                   {p: [tuple(r) for r in v] for p, v in trims.items()}, lap.get() / 100, QUALITY[quality.get()], hold(fade_in), hold(fade_out))
            popup(root, "Done", f"Saved: {out}\nPhotos and video parts used: {used} (files found: {found})")
            status.set("Done. Your ClipSync video is ready.")
        except Exception as error:
            popup(root, "Oops", str(error))
        finally:
            button.configure(state="normal")

    # ---- header, bottom bar and tabs
    head = ctk.CTkFrame(root, fg_color="transparent")
    head.pack(fill="x", padx=26, pady=(18, 0))
    ctk.CTkLabel(head, text="ClipSync", font=ctk.CTkFont(size=28, weight="bold"), text_color=TEXT).pack(side="left")
    hint(head, "   Automatic photo and video edits, set it and create").pack(side="left", pady=(10, 0))
    secondary(head, "?", lambda: help_window(root), 40).pack(side="right")

    bottom = card(root)
    bottom.pack(fill="x", padx=24, pady=(10, 18), side="bottom")
    button = ctk.CTkButton(bottom, text="Create ClipSync", width=200, height=44, corner_radius=12, fg_color=ACCENT,
                           hover_color=ACCENT_HOVER, font=ctk.CTkFont(size=15, weight="bold"), command=create)
    button.pack(side="right", padx=16, pady=14)
    bar = ctk.CTkProgressBar(bottom, width=280, progress_color=ACCENT)
    bar.set(0)
    bar.pack(side="right", padx=8)
    ctk.CTkLabel(bottom, textvariable=status, text_color=MUTED).pack(side="left", padx=18)

    tabs = ctk.CTkTabview(root, fg_color=CARD, corner_radius=16, segmented_button_selected_color=ACCENT,
                          segmented_button_selected_hover_color=ACCENT_HOVER, segmented_button_unselected_color=CARD_LIGHT)
    tabs.pack(fill="both", expand=True, padx=24, pady=(14, 8))
    for name in ("Media", "Music", "Style", "Export"):
        tabs.add(name)

    # ---- Media
    m = tabs.tab("Media")
    box = card(m)
    box.pack(fill="x", padx=12, pady=12)
    heading(box, "Photos and videos")
    row = line(box)
    secondary(row, "Choose folder", pick_folder, 150).pack(side="left")
    ctk.CTkLabel(row, textvariable=media_info, text_color=TEXT).pack(side="left", padx=16)
    row = line(box)
    ctk.CTkLabel(row, text="Format", text_color=MUTED, width=110, anchor="w").pack(side="left")
    ctk.CTkSegmentedButton(row, values=["9:16", "1:1"], variable=shape).pack(side="left")
    row = line(box)
    ctk.CTkLabel(row, text="Photos order", text_color=MUTED, width=110, anchor="w").pack(side="left")
    ctk.CTkSegmentedButton(row, values=list(SORTS), variable=photo_order).pack(side="left")
    row = line(box)
    ctk.CTkLabel(row, text="Videos order", text_color=MUTED, width=110, anchor="w").pack(side="left")
    ctk.CTkSegmentedButton(row, values=list(SORTS), variable=video_order).pack(side="left")

    box = card(m)
    box.pack(fill="x", padx=12, pady=(0, 12))
    heading(box, "Videos")
    row = line(box)
    ctk.CTkSwitch(row, text="Mute videos", variable=mute).pack(side="left")
    ctk.CTkLabel(row, text="Clip length (sec)", text_color=MUTED).pack(side="left", padx=(24, 8))
    ctk.CTkEntry(row, textvariable=clip_sec, width=70).pack(side="left")
    secondary(row, "Trim videos", lambda: trim_window(root, folder.get(), trims, trim_note), 150).pack(side="left", padx=24)
    ctk.CTkLabel(row, textvariable=trim_note, text_color=MUTED).pack(side="left")

    box = card(m)
    box.pack(fill="x", padx=12, pady=(0, 12))
    heading(box, "Always first and last")
    first, first_hold = photo_row(box, "First photo")
    last, last_hold = photo_row(box, "Last photo")

    # ---- Music
    s = tabs.tab("Music")
    box = card(s)
    box.pack(fill="x", padx=12, pady=12)
    heading(box, "Song")
    row = line(box)
    secondary(row, "Choose audio", pick_audio, 150).pack(side="left")
    ctk.CTkLabel(row, textvariable=audio_name, text_color=TEXT).pack(side="left", padx=16)
    row = line(box)
    ctk.CTkLabel(row, text="Start (min:sec)", text_color=MUTED).pack(side="left")
    ctk.CTkEntry(row, textvariable=start, width=90).pack(side="left", padx=(8, 20))
    ctk.CTkLabel(row, text="End (min:sec)", text_color=MUTED).pack(side="left")
    ctk.CTkEntry(row, textvariable=end, width=90).pack(side="left", padx=8)

    box = card(s)
    box.pack(fill="x", padx=12, pady=(0, 12))
    heading(box, "Beat and speed")
    row = line(box)
    ctk.CTkLabel(row, text="Song BPM", text_color=MUTED).pack(side="left")
    ctk.CTkEntry(row, textvariable=bpm, width=90, placeholder_text="auto").pack(side="left", padx=8)
    secondary(row, "Check BPM", check_bpm, 130).pack(side="left", padx=8)
    row = line(box)
    ctk.CTkLabel(row, text="Photo speed", text_color=MUTED).pack(side="left")
    ctk.CTkSegmentedButton(row, values=["Auto", "Own"], variable=speed).pack(side="left", padx=8)
    ctk.CTkEntry(row, textvariable=photo_bpm, width=90, placeholder_text="photos/min").pack(side="left", padx=8)
    hint(row, "Auto follows the beat. Own uses your own photos per minute.").pack(side="left", padx=12)

    # ---- Style
    s = ctk.CTkScrollableFrame(tabs.tab("Style"), fg_color="transparent")
    s.pack(fill="both", expand=True)
    grid = ctk.CTkFrame(s, fg_color="transparent")
    grid.pack(fill="x", padx=6, pady=6)
    for i, (name, (desc, _)) in enumerate(STYLE_PRESETS.items()):
        ctk.CTkButton(grid, text=f"{name}\n{desc}", width=430, height=92, corner_radius=16, fg_color=CARD,
                      hover_color=ACCENT, text_color=TEXT, font=ctk.CTkFont(size=14),
                      command=lambda n=name: apply_style(n)).grid(row=i // 2, column=i % 2, padx=6, pady=6)
    box = card(s)
    box.pack(fill="x", padx=6, pady=(6, 12))
    heading(box, "Effects")
    effect_grid = ctk.CTkFrame(box, fg_color="transparent")
    effect_grid.pack(fill="x", padx=18)
    for i, name in enumerate(EFFECTS):
        cell = ctk.CTkFrame(effect_grid, fg_color="transparent")
        cell.grid(row=i % 5, column=i // 5, sticky="w", padx=(0, 28), pady=4)
        ctk.CTkCheckBox(cell, text=name, variable=ticks[name], width=170).pack(side="left")
        if name in STRENGTH:
            ctk.CTkSegmentedButton(cell, variable=levels[name], values=labels(name)).pack(side="left", padx=4)
    heading(box, "Look")
    sliders = ctk.CTkFrame(box, fg_color="transparent")
    sliders.pack(fill="x", padx=18)
    for text, var, command in (("Enhance", enh, soon), ("Vignette", vig, soon), ("Stack randomness", chaos, None),
                               ("Collage overlap", lap, None)):
        col = ctk.CTkFrame(sliders, fg_color="transparent")
        col.pack(side="left", fill="x", expand=True, padx=(0, 16))
        ctk.CTkLabel(col, text=text, text_color=MUTED).pack(anchor="w")
        ctk.CTkSlider(col, from_=0, to=100, variable=var, command=command, progress_color=ACCENT,
                      button_color=ACCENT, button_hover_color=ACCENT_HOVER).pack(fill="x", pady=(2, 10))
    row = line(box)
    ctk.CTkLabel(row, text="Fade in (sec)", text_color=MUTED).pack(side="left")
    ctk.CTkEntry(row, textvariable=fade_in, width=70).pack(side="left", padx=(8, 20))
    ctk.CTkLabel(row, text="Fade out (sec)", text_color=MUTED).pack(side="left")
    ctk.CTkEntry(row, textvariable=fade_out, width=70).pack(side="left", padx=8)
    secondary(row, "Reference photo", pick_ref, 160).pack(side="left", padx=20)
    ctk.CTkLabel(row, textvariable=ref_name, text_color=MUTED).pack(side="left")

    # ---- Export
    e = tabs.tab("Export")
    box = card(e)
    box.pack(fill="x", padx=12, pady=12)
    heading(box, "Quality")
    row = line(box)
    ctk.CTkSegmentedButton(row, values=list(QUALITY), variable=quality).pack(side="left")
    hint(row, "Higher quality makes a bigger file and a slightly slower export.").pack(side="left", padx=18)
    box = card(e)
    box.pack(fill="x", padx=12, pady=(0, 12))
    heading(box, "Presets")
    row = line(box)
    secondary(row, "Save preset", save_preset, 160).pack(side="left")
    secondary(row, "Load preset", load_preset, 160).pack(side="left", padx=12)
    hint(row, "Saves every setting, and the trimmed parts of each video.").pack(side="left", padx=8)

    soon()
    root.mainloop()

if __name__ == "__main__":
    main()
