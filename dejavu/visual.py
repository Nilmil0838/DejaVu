"""Pygame drawing for the demo. Draws recorded data; contains no learning code."""

from __future__ import annotations

from typing import Iterator, NamedTuple

import numpy as np
import pygame

from dejavu.env import GOAL, HAZARD, WALL, Cell
from dejavu.recording import DayRecord

Color = tuple[int, int, int]

WIDTH, HEIGHT = 900, 560
MARGIN, CELL = 24, 64
PANEL_X = MARGIN * 2 + CELL * 8


class Theme(NamedTuple):
    background: Color
    floor: Color
    line: Color
    wall: Color
    text: Color
    muted: Color
    accent: Color


DAY = Theme(
    (249, 249, 249), (255, 255, 255), (231, 231, 231), (150, 150, 150),
    (25, 25, 25), (102, 102, 102), (37, 125, 224),
)
NIGHT = Theme(
    (18, 18, 34), (28, 28, 50), (44, 44, 72), (84, 84, 112),
    (239, 239, 239), (164, 164, 184), (152, 135, 239),
)
GOAL_COLOR: Color = (0, 138, 23)
HAZARD_COLOR: Color = (220, 60, 61)


class Frame(NamedTuple):
    """One picture: who is where, and the trail each has left."""

    record: DayRecord
    night: bool
    trails: list[list[Cell]]


def day_frames(record: DayRecord, max_steps: int) -> Iterator[Frame]:
    """Show the agent's first ``max_steps`` real steps of the day."""
    shown = 0
    for episode in record.episodes:
        for end in range(2, len(episode) + 1):
            if shown == max_steps:
                return
            shown += 1
            yield Frame(record, False, [episode[max(0, end - 8) : end]])


def night_frames(record: DayRecord, rounds: int, at_once: int) -> Iterator[Frame]:
    """Show a few rounds of dreams, several at a time."""
    for start in range(0, min(rounds * at_once, len(record.dreams)), at_once):
        group = record.dreams[start : start + at_once]
        for end in range(1, max(map(len, group)) + 1):
            yield Frame(record, True, [path[:end] for path in group])


class Renderer:
    def __init__(self, grid: np.ndarray, total_days: int, dreams_note: str) -> None:
        pygame.font.init()
        self.grid = grid
        self.total_days = total_days
        self.dreams_note = dreams_note
        self.history: list[float] = []
        self.title_font = pygame.font.SysFont("segoeui,arial", 34, bold=True)
        self.font = pygame.font.SysFont("segoeui,arial", 19)
        self.small = pygame.font.SysFont("segoeui,arial", 15)

    def draw(self, surface: pygame.Surface, frame: Frame) -> None:
        theme = NIGHT if frame.night else DAY
        surface.fill(theme.background)
        self._draw_grid(surface, theme)
        self._draw_trails(surface, frame, theme)
        self._draw_panel(surface, frame, theme)

    @staticmethod
    def _center(cell: Cell) -> tuple[int, int]:
        return MARGIN + cell[1] * CELL + CELL // 2, MARGIN + cell[0] * CELL + CELL // 2

    def _draw_grid(self, surface: pygame.Surface, theme: Theme) -> None:
        for cell in np.ndindex(self.grid.shape):
            x, y = self._center(cell)
            box = pygame.Rect(x - CELL // 2, y - CELL // 2, CELL, CELL)
            tile = self.grid[cell]
            pygame.draw.rect(surface, theme.wall if tile == WALL else theme.floor, box)
            pygame.draw.rect(surface, theme.line, box, 1)
            if tile == GOAL:
                pygame.draw.circle(surface, GOAL_COLOR, (x, y), 22, 5)
                pygame.draw.circle(surface, GOAL_COLOR, (x, y), 9)
            elif tile == HAZARD:
                for sign in (1, -1):
                    pygame.draw.line(
                        surface, HAZARD_COLOR, (x - 15, y - 15 * sign), (x + 15, y + 15 * sign), 7
                    )

    def _draw_trails(self, surface: pygame.Surface, frame: Frame, theme: Theme) -> None:
        layer = pygame.Surface(surface.get_size(), pygame.SRCALPHA)
        alpha = 150 if frame.night else 255
        for trail in frame.trails:
            points = [self._center(cell) for cell in trail]
            if len(points) > 1:
                pygame.draw.lines(layer, (*theme.accent, 110), False, points, 6)
            pygame.draw.circle(layer, (*theme.accent, alpha), points[-1], 15)
            pygame.draw.circle(layer, (255, 255, 255, alpha), points[-1], 15, 2)
        surface.blit(layer, (0, 0))

    def _text(
        self, surface: pygame.Surface, font: pygame.font.Font, text: str, color: Color, y: int
    ) -> None:
        surface.blit(font.render(text, True, color), (PANEL_X, y))

    def _draw_panel(self, surface: pygame.Surface, frame: Frame, theme: Theme) -> None:
        record = frame.record
        title = f"{'Night' if frame.night else 'Day'} {record.day} of {self.total_days}"
        self._text(surface, self.title_font, title, theme.text, 20)
        if frame.night:
            lines = [
                "Dreaming inside the world model",
                f"Dreamed steps that match reality: {record.dream_accuracy:.1%}",
            ]
        else:
            lines = [
                "Exploring the real grid",
                f"Real steps by end of day: {record.real_steps:,}",
            ]
        self._text(surface, self.font, lines[0], theme.accent, 72)
        self._text(surface, self.font, lines[1], theme.text, 102)

        self._text(surface, self.font, "Success rate after each night", theme.text, 170)
        self._draw_chart(surface, theme)

        for i, line in enumerate(("Ring: goal     Cross: hazard     Grey: wall", self.dreams_note)):
            self._text(surface, self.small, line, theme.muted, 480 + 24 * i)

    def _draw_chart(self, surface: pygame.Surface, theme: Theme) -> None:
        left, right, top, bottom = PANEL_X + 46, WIDTH - MARGIN - 8, 214, 420
        for share in (0.0, 0.5, 1.0):
            y = round(bottom - share * (bottom - top))
            pygame.draw.line(surface, theme.line, (left, y), (right, y), 1)
            label = self.small.render(f"{share:.0%}", True, theme.muted)
            surface.blit(label, (left - 8 - label.get_width(), y - label.get_height() // 2))
        step = (right - left) / self.total_days
        points = [
            (round(left + step * (i + 1)), round(bottom - rate * (bottom - top)))
            for i, rate in enumerate(self.history)
        ]
        if len(points) > 1:
            pygame.draw.lines(surface, theme.accent, False, points, 3)
        if points:
            pygame.draw.circle(surface, theme.accent, points[-1], 5)
            label = self.small.render(f"{self.history[-1]:.0%}", True, theme.text)
            x = min(points[-1][0] - label.get_width() // 2, WIDTH - label.get_width() - 4)
            below = self.history[-1] > 0.85  # Keep clear of the chart title.
            surface.blit(label, (x, points[-1][1] + (10 if below else -26)))
        self._text(surface, self.small, "Greedy policy, tested from every start cell", theme.muted, 432)
