"""Generate the image / audio / video sample fixtures for the eval dataset.

- image (aurora_sign.png): rendered with PIL — always works.
- audio (aurora_brief.wav): macOS `say` + `afconvert` if available, else skipped.
- video (aurora_demo.mp4): ffmpeg combines the sign image + the audio, else skipped.

Run once:  python eval/make_fixtures.py
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

DOCS = Path(__file__).parent / "sample_docs"

SIGN_TEXT = [
    "Aurora Robotics",
    "Visitor Check-In",
    "",
    "WiFi network: AuroraGuest",
    "WiFi password: AuroraGuest2024",
    "",
    "Emergency exit on Level 7",
]

NARRATION = (
    "Welcome to the Aurora Robotics product demo. "
    "Today we are showing the S R seven autonomous warehouse robot. "
    "The quarterly all hands meeting is scheduled for March third at ten a m "
    "in the main auditorium. Please bring your project updates."
)


def make_image() -> Path:
    from PIL import Image, ImageDraw, ImageFont

    DOCS.mkdir(parents=True, exist_ok=True)
    out = DOCS / "aurora_sign.png"
    img = Image.new("RGB", (900, 500), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 34)
    except OSError:
        font = ImageFont.load_default()
    y = 40
    for line in SIGN_TEXT:
        draw.text((50, y), line, fill="black", font=font)
        y += 55
    img.save(out)
    print(f"  wrote {out}")
    return out


def make_audio() -> Path | None:
    out = DOCS / "aurora_brief.wav"
    if not shutil.which("say"):
        print("  ! `say` not available (non-macOS?) — skipping audio fixture")
        return None
    aiff = DOCS / "_brief.aiff"
    subprocess.run(["say", "-o", str(aiff), NARRATION], check=True)
    if shutil.which("afconvert"):
        subprocess.run(["afconvert", str(aiff), str(out),
                        "-d", "LEI16", "-f", "WAVE"], check=True)
    elif shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-i", str(aiff), "-ar", "16000",
                        "-ac", "1", str(out)], check=True, capture_output=True)
    else:
        print("  ! no afconvert/ffmpeg to make WAV — skipping audio")
        aiff.unlink(missing_ok=True)
        return None
    aiff.unlink(missing_ok=True)
    print(f"  wrote {out}")
    return out


def make_video(image: Path, audio: Path | None) -> Path | None:
    out = DOCS / "aurora_demo.mp4"
    if not shutil.which("ffmpeg"):
        print("  ! ffmpeg not available — skipping video fixture")
        return None
    cmd = ["ffmpeg", "-y", "-loop", "1", "-i", str(image)]
    if audio and audio.exists():
        cmd += ["-i", str(audio), "-shortest"]
    else:
        cmd += ["-t", "6"]
    cmd += ["-vf", "scale=900:500", "-pix_fmt", "yuv420p", "-r", "5", str(out)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"  ! ffmpeg video build failed: {proc.stderr[-200:]}")
        return None
    print(f"  wrote {out}")
    return out


def main():
    print("Generating eval fixtures…")
    image = make_image()
    audio = make_audio()
    make_video(image, audio)
    print("Done.")


if __name__ == "__main__":
    sys.exit(main())
