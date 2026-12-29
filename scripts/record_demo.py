"""Record the running Streamlit app to media/demo.mp4 (needs Microsoft Edge and ffmpeg).

Start the app first:  streamlit run app.py --server.headless true
Then run:             python scripts/record_demo.py http://localhost:8501 "example 1" "example 2"
"""

import subprocess
import sys
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1]
SIZE = {"width": 1280, "height": 720}
OUTPUT = Path(__file__).resolve().parent.parent / "media"


def record(examples: list[str]) -> None:
    OUTPUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        # Load the model in a first page so the video starts on a ready app.
        warmup = browser.new_page()
        warmup.goto(URL)
        warmup.get_by_role("button", name="Check the answer").wait_for(timeout=300_000)
        warmup.close()

        context = browser.new_context(
            viewport=SIZE, record_video_dir=folder, record_video_size=SIZE
        )
        page = context.new_page()
        started = time.perf_counter()
        page.goto(URL)
        page.get_by_role("button", name="Check the answer").wait_for(timeout=60_000)
        blank = time.perf_counter() - started  # cut the loading screen from the video
        page.wait_for_timeout(1200)
        for n, name in enumerate(examples, start=1):
            page.get_by_role("combobox").click()
            page.wait_for_timeout(700)
            page.get_by_role("option", name=name).click()
            page.wait_for_timeout(3500)
            page.get_by_role("button", name="Check the answer").click()
            answer = page.locator(".answer")
            answer.wait_for(timeout=60_000)
            answer.scroll_into_view_if_needed()
            page.mouse.move(640, 400)
            page.mouse.wheel(0, 1000)
            page.wait_for_timeout(6000)
            page.screenshot(path=OUTPUT / f"demo-{n}.png")
            page.mouse.wheel(0, -2000)
            page.wait_for_timeout(700)
        video = page.video.path()
        context.close()
        browser.close()
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{blank:.2f}", "-i", video]
            + ["-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p"]
            + ["-movflags", "+faststart", str(OUTPUT / "demo.mp4")],
            check=True,
        )


if __name__ == "__main__":
    record(sys.argv[2:])
