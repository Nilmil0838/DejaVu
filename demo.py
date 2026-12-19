"""Watch an agent explore by day and dream by night.

Plays back a real training run: the steps, dreams and success rates are the
ones that happened, not an animation made for show.

python demo.py                       open a window (Space pauses, Esc quits)
python demo.py --gif docs/demo.gif   save a GIF instead
"""

from __future__ import annotations

import argparse
import os
import queue
import threading
from pathlib import Path
from typing import Iterator

import torch

from dejavu.dreams import NightConfig
from dejavu.env import GridWorldEnv
from dejavu.recording import DayRecord, record_training
from dejavu.training import TrainConfig


def records(seed: int, days: int) -> Iterator[DayRecord]:
    """Train in a background thread and yield each day as soon as it is ready."""
    ready: queue.Queue[DayRecord | BaseException] = queue.Queue()

    def work() -> None:
        try:
            record_training(seed, days, NightConfig(), ready.put)
        except BaseException as error:  # Re-raised in the main thread.
            ready.put(error)

    threading.Thread(target=work, daemon=True).start()
    for _ in range(days):
        item = ready.get()
        if isinstance(item, BaseException):
            raise item
        yield item


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--seed", type=int, default=0, help="also selects the grid")
    parser.add_argument("--days", type=int, default=16)
    parser.add_argument("--fps", type=int, default=12, help="steps shown per second")
    parser.add_argument("--day-steps", type=int, default=50, help="real steps shown per day")
    parser.add_argument("--dream-rounds", type=int, default=4)
    parser.add_argument("--dreams-at-once", type=int, default=8)
    parser.add_argument("--gif", type=Path, help="save a GIF here instead of opening a window")
    parser.add_argument("--gif-days", type=int, nargs="+", help="days to include in the GIF")
    args = parser.parse_args()

    if args.gif:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    from dejavu.visual import HEIGHT, WIDTH, Renderer, day_frames, night_frames

    torch.set_num_threads(1)
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("DejaVu")
    clock = pygame.time.Clock()
    day_length = TrainConfig().day_length
    renderer = Renderer(
        GridWorldEnv(layout_seed=args.seed).grid,
        args.days,
        f"Shows {min(args.day_steps, day_length)} of {day_length} steps and a few dreams per day",
    )
    images: list = []

    def show(frame) -> bool:
        """Draw one frame; return False when the viewer wants to quit."""
        renderer.draw(screen, frame)
        if args.gif:
            from PIL import Image

            if args.gif_days is None or frame.record.day in args.gif_days:
                image = Image.frombytes("RGB", (WIDTH, HEIGHT), pygame.image.tostring(screen, "RGB"))
                images.append(image.resize((WIDTH * 4 // 5, HEIGHT * 4 // 5)).quantize(128))
            return True
        pygame.display.flip()
        paused = False
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
                if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                    return False
                if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    paused = not paused
            clock.tick(args.fps)
            if not paused:
                return True

    def play() -> None:
        frame = None
        for record in records(args.seed, args.days):
            for frame in day_frames(record, args.day_steps):
                if not show(frame):
                    return
            for frame in night_frames(record, args.dream_rounds, args.dreams_at_once):
                if not show(frame):
                    return
            renderer.history.append(record.success_rate)
            print(f"day {record.day}: success {record.success_rate:.1%}", flush=True)
            if frame is not None and not show(frame):
                return
        # Hold the last picture until the viewer closes the window.
        while not args.gif and frame is not None and show(frame):
            pass

    play()
    pygame.quit()
    if args.gif:
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        images[0].save(
            args.gif, save_all=True, append_images=images[1:],
            duration=1000 // args.fps, loop=0, optimize=True,
        )
        print(f"saved {len(images)} frames to {args.gif}")


if __name__ == "__main__":
    main()
