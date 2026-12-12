"""Don't Trust the Floor - Game Environment & Renderer.

Supports both headless fast simulation (for neuroevolution training)
and Pygame real-time rendering (multi-agent visualization or human play).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Sequence

import numpy as np

SCREEN_WIDTH = 800
SCREEN_HEIGHT = 500
FLOOR_Y = 400
FLOOR_HEIGHT = 24
NUM_TILES = 10
TILE_WIDTH = SCREEN_WIDTH // NUM_TILES

PLAYER_W = 24
PLAYER_H = 32
GRAVITY = 1350.0
MOVE_SPEED = 290.0
JUMP_SPEED = 520.0
DT = 1.0 / 60.0
MAX_EPISODE_SECONDS = 45.0
MAX_STEPS = int(MAX_EPISODE_SECONDS / DT)


class TileState(IntEnum):
    SAFE = 0
    WARNING = 1
    BROKEN = 2


@dataclass
class Tile:
    index: int
    state: TileState = TileState.SAFE
    timer: float = 0.0
    max_timer: float = 1.0

    @property
    def x(self) -> float:
        return float(self.index * TILE_WIDTH)

    @property
    def danger(self) -> float:
        if self.state == TileState.SAFE:
            return 0.0
        if self.state == TileState.BROKEN:
            return 1.0
        # Warning: ramp from 0.25 to 0.9 as timer approaches 0
        progress = 1.0 - max(0.0, min(1.0, self.timer / max(self.max_timer, 1e-5)))
        return 0.25 + 0.65 * progress


@dataclass
class Coin:
    x: float
    y: float
    radius: float = 10.0


@dataclass
class AgentState:
    agent_id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    on_ground: bool = False
    alive: bool = True
    steps_survived: int = 0
    coins_collected: int = 0
    jumps_made: int = 0
    distance_moved: float = 0.0
    collected_coin_ids: set[int] = field(default_factory=set)

    @property
    def fitness(self) -> float:
        # Reward survival, coins, and active exploration (capped small bonus)
        return (
            self.steps_survived * 0.1
            + self.coins_collected * 25.0
            + min(self.distance_moved * 0.005, 15.0)
        )


class DontTrustTheFloorEnv:
    """Deterministic multi-agent environment for Don't Trust the Floor."""

    OBS_SIZE = 15
    ACTION_SIZE = 3  # [move_left, move_right, jump]

    def __init__(self, num_agents: int = 1, seed: int | None = None) -> None:
        self.num_agents = num_agents
        self.rng = random.Random(seed)
        self.tiles: list[Tile] = []
        self.agents: list[AgentState] = []
        self.coins: list[tuple[int, Coin]] = []
        self.next_coin_id = 0
        self.step_count = 0
        self.elapsed_time = 0.0
        self.collapse_cooldown = 0.0
        self.coin_cooldown = 0.0
        self.reset(seed=seed)

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self.rng.seed(seed)

        self.tiles = [Tile(index=i) for i in range(NUM_TILES)]
        self.agents = []
        center_x = SCREEN_WIDTH * 0.5 - PLAYER_W * 0.5
        for i in range(self.num_agents):
            # Slight horizontal spread around center so agents look lively
            offset = 0.0 if self.num_agents == 1 else self.rng.uniform(-60.0, 60.0)
            self.agents.append(
                AgentState(
                    agent_id=i,
                    x=max(20.0, min(SCREEN_WIDTH - PLAYER_W - 20.0, center_x + offset)),
                    y=FLOOR_Y - PLAYER_H,
                    on_ground=True,
                )
            )

        self.coins = []
        self.next_coin_id = 0
        self.step_count = 0
        self.elapsed_time = 0.0
        self.collapse_cooldown = 0.8
        self.coin_cooldown = 0.5
        self._spawn_coin()

    def _spawn_coin(self) -> None:
        safe_tiles = [t for t in self.tiles if t.state == TileState.SAFE]
        if not safe_tiles:
            safe_tiles = [t for t in self.tiles if t.state != TileState.BROKEN]
        if not safe_tiles:
            return
        tile = self.rng.choice(safe_tiles)
        cx = tile.x + TILE_WIDTH * 0.5 + self.rng.uniform(-16.0, 16.0)
        cy = FLOOR_Y - self.rng.uniform(45.0, 130.0)
        self.coins.append((self.next_coin_id, Coin(x=cx, y=cy)))
        self.next_coin_id += 1

    def _update_floor(self, dt: float) -> None:
        difficulty = min(1.0, self.elapsed_time / 35.0)
        warning_duration = max(0.55, 1.35 - 0.65 * difficulty)
        broken_duration = max(1.4, 2.2 - 0.5 * difficulty)

        for tile in self.tiles:
            if tile.state == TileState.WARNING:
                tile.timer -= dt
                if tile.timer <= 0.0:
                    tile.state = TileState.BROKEN
                    tile.timer = broken_duration
                    tile.max_timer = broken_duration
            elif tile.state == TileState.BROKEN:
                tile.timer -= dt
                if tile.timer <= 0.0:
                    tile.state = TileState.SAFE
                    tile.timer = 0.0
                    tile.max_timer = 1.0

        self.collapse_cooldown -= dt
        if self.collapse_cooldown <= 0.0:
            safe_tiles = [t for t in self.tiles if t.state == TileState.SAFE]
            # Always keep at least 2 safe/warning tiles so survival is possible
            non_broken = [t for t in self.tiles if t.state != TileState.BROKEN]
            if len(safe_tiles) > 2 and len(non_broken) > 3:
                count = 1 if difficulty < 0.35 else self.rng.choice([1, 2])
                count = min(count, len(safe_tiles) - 2)
                chosen = self.rng.sample(safe_tiles, k=max(0, count))
                for t in chosen:
                    t.state = TileState.WARNING
                    t.timer = warning_duration
                    t.max_timer = warning_duration

            interval = max(0.35, 1.05 - 0.6 * difficulty)
            self.collapse_cooldown = interval

    def _tile_at_x(self, center_x: float) -> int:
        idx = int(center_x // TILE_WIDTH)
        return max(0, min(NUM_TILES - 1, idx))

    def _is_supported(self, agent: AgentState) -> bool:
        left_idx = self._tile_at_x(agent.x + 3.0)
        right_idx = self._tile_at_x(agent.x + PLAYER_W - 3.0)
        for idx in (left_idx, right_idx):
            if self.tiles[idx].state != TileState.BROKEN:
                return True
        return False

    def get_observation(self, agent: AgentState) -> np.ndarray:
        """Return a normalized 15-dim observation vector for one agent."""
        cx = agent.x + PLAYER_W * 0.5
        cy = agent.y + PLAYER_H * 0.5
        tile_idx = self._tile_at_x(cx)

        def tile_danger(offset: int) -> float:
            idx = tile_idx + offset
            if idx < 0 or idx >= NUM_TILES:
                return 1.0
            return self.tiles[idx].danger

        # Nearest safe tile relative x
        best_safe_dx = 0.0
        best_dist = 1e9
        for t in self.tiles:
            if t.state == TileState.SAFE:
                tcx = t.x + TILE_WIDTH * 0.5
                d = abs(tcx - cx)
                if d < best_dist:
                    best_dist = d
                    best_safe_dx = (tcx - cx) / SCREEN_WIDTH

        # Nearest uncollected coin relative dx, dy
        coin_dx = 0.0
        coin_dy = 0.0
        best_coin_dist = 1e9
        for cid, coin in self.coins:
            if cid in agent.collected_coin_ids:
                continue
            d = math.hypot(coin.x - cx, coin.y - cy)
            if d < best_coin_dist:
                best_coin_dist = d
                coin_dx = (coin.x - cx) / SCREEN_WIDTH
                coin_dy = (coin.y - cy) / SCREEN_HEIGHT

        return np.array(
            [
                cx / SCREEN_WIDTH,
                cy / SCREEN_HEIGHT,
                agent.vx / MOVE_SPEED,
                max(-1.0, min(1.0, agent.vy / JUMP_SPEED)),
                1.0 if agent.on_ground else 0.0,
                tile_danger(0),
                tile_danger(-1),
                tile_danger(1),
                tile_danger(-2),
                tile_danger(2),
                best_safe_dx,
                coin_dx,
                coin_dy,
                agent.x / SCREEN_WIDTH,
                (SCREEN_WIDTH - (agent.x + PLAYER_W)) / SCREEN_WIDTH,
            ],
            dtype=np.float32,
        )

    def get_all_observations(self) -> np.ndarray:
        """Batch observations for all agents: shape (num_agents, OBS_SIZE)."""
        obs = np.zeros((self.num_agents, self.OBS_SIZE), dtype=np.float32)
        for i, agent in enumerate(self.agents):
            if agent.alive:
                obs[i] = self.get_observation(agent)
        return obs

    def step(self, actions: Sequence[Sequence[bool | float]]) -> bool:
        """Advance simulation by one fixed frame DT.

        Returns True if at least one agent is still alive and MAX_STEPS not reached.
        """
        self.step_count += 1
        self.elapsed_time += DT
        self._update_floor(DT)

        # Coin spawning
        self.coin_cooldown -= DT
        if self.coin_cooldown <= 0.0 and len(self.coins) < 3:
            self._spawn_coin()
            self.coin_cooldown = 2.0

        alive_count = 0
        for agent, act in zip(self.agents, actions):
            if not agent.alive:
                continue

            move_left = bool(act[0] > 0.5) if not isinstance(act[0], bool) else act[0]
            move_right = bool(act[1] > 0.5) if not isinstance(act[1], bool) else act[1]
            jump = bool(act[2] > 0.5) if not isinstance(act[2], bool) else act[2]

            vx = 0.0
            if move_left and not move_right:
                vx = -MOVE_SPEED
            elif move_right and not move_left:
                vx = MOVE_SPEED
            agent.vx = vx

            if jump and agent.on_ground:
                agent.vy = -JUMP_SPEED
                agent.on_ground = False
                agent.jumps_made += 1

            prev_x = agent.x
            agent.x += agent.vx * DT
            agent.x = max(0.0, min(SCREEN_WIDTH - PLAYER_W, agent.x))
            agent.distance_moved += abs(agent.x - prev_x)

            prev_bottom = agent.y + PLAYER_H
            agent.vy += GRAVITY * DT
            agent.y += agent.vy * DT
            new_bottom = agent.y + PLAYER_H

            # Floor collision when falling onto non-broken tiles
            if agent.vy >= 0.0 and prev_bottom <= FLOOR_Y + 8.0 and new_bottom >= FLOOR_Y:
                if self._is_supported(agent):
                    agent.y = FLOOR_Y - PLAYER_H
                    agent.vy = 0.0
                    agent.on_ground = True
                else:
                    agent.on_ground = False
            elif agent.on_ground and not self._is_supported(agent):
                agent.on_ground = False

            # Coin collection
            acx = agent.x + PLAYER_W * 0.5
            acy = agent.y + PLAYER_H * 0.5
            for cid, coin in self.coins:
                if cid not in agent.collected_coin_ids:
                    if math.hypot(coin.x - acx, coin.y - acy) <= coin.radius + 16.0:
                        agent.collected_coin_ids.add(cid)
                        agent.coins_collected += 1

            # Death check: fell into lava/void
            if agent.y > SCREEN_HEIGHT - 28:
                agent.alive = False
            else:
                agent.steps_survived += 1
                alive_count += 1

        # Remove coins collected by all alive agents or keep up to 3 active
        if self.num_agents == 1 and self.agents[0].alive:
            self.coins = [
                (cid, c) for cid, c in self.coins if cid not in self.agents[0].collected_coin_ids
            ]

        return alive_count > 0 and self.step_count < MAX_STEPS

    def alive_count(self) -> int:
        return sum(1 for a in self.agents if a.alive)

    def best_agent(self) -> AgentState:
        return max(self.agents, key=lambda a: a.fitness)


class PygameRenderer:
    """Visual renderer for Don't Trust the Floor using Pygame."""

    BG_COLOR = (16, 20, 30)
    GRID_COLOR = (26, 32, 48)
    SAFE_COLOR = (56, 189, 120)
    SAFE_TOP = (94, 234, 160)
    WARN_COLOR = (245, 158, 11)
    WARN_URGENT = (239, 68, 68)
    LAVA_COLOR = (220, 38, 38)
    LAVA_GLOW = (251, 146, 60)
    COIN_COLOR = (250, 204, 21)
    AGENT_COLOR = (56, 189, 248)
    BEST_COLOR = (250, 204, 21)
    TEXT_COLOR = (241, 245, 249)
    MUTED_TEXT = (148, 163, 184)

    def __init__(self, caption: str = "Don't Trust the Floor - Neuroevolution AI") -> None:
        import pygame

        self.pygame = pygame
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption(caption)
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 18, bold=True)
        self.small_font = pygame.font.SysFont("consolas", 14)

    def poll_events(self) -> tuple[bool, dict[str, bool]]:
        """Process window events and return (running, key_flags)."""
        pygame = self.pygame
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False, {}
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False, {}

        keys = pygame.key.get_pressed()
        return True, {
            "left": bool(keys[pygame.K_LEFT] or keys[pygame.K_a]),
            "right": bool(keys[pygame.K_RIGHT] or keys[pygame.K_d]),
            "jump": bool(keys[pygame.K_UP] or keys[pygame.K_w] or keys[pygame.K_SPACE]),
            "fast": bool(keys[pygame.K_f]),
        }

    def render(
        self,
        env: DontTrustTheFloorEnv,
        hud_lines: Sequence[str] = (),
        fps: int = 60,
        highlight_best: bool = True,
    ) -> None:
        pygame = self.pygame
        screen = self.screen
        screen.fill(self.BG_COLOR)

        # Subtle background grid
        for gx in range(0, SCREEN_WIDTH, TILE_WIDTH):
            pygame.draw.line(screen, self.GRID_COLOR, (gx, 0), (gx, FLOOR_Y), 1)

        # Lava pit below the floor
        lava_rect = pygame.Rect(0, SCREEN_HEIGHT - 36, SCREEN_WIDTH, 36)
        pygame.draw.rect(screen, self.LAVA_COLOR, lava_rect)
        pygame.draw.line(
            screen, self.LAVA_GLOW, (0, SCREEN_HEIGHT - 36), (SCREEN_WIDTH, SCREEN_HEIGHT - 36), 3
        )

        # Floor tiles
        for tile in env.tiles:
            if tile.state == TileState.BROKEN:
                # Draw subtle dashed outline where tile used to be
                rect = pygame.Rect(int(tile.x) + 2, FLOOR_Y, TILE_WIDTH - 4, FLOOR_HEIGHT)
                pygame.draw.rect(screen, (45, 25, 35), rect, width=1, border_radius=4)
                continue

            rect = pygame.Rect(int(tile.x) + 2, FLOOR_Y, TILE_WIDTH - 4, FLOOR_HEIGHT)
            if tile.state == TileState.SAFE:
                pygame.draw.rect(screen, self.SAFE_COLOR, rect, border_radius=5)
                top_rect = pygame.Rect(int(tile.x) + 2, FLOOR_Y, TILE_WIDTH - 4, 5)
                pygame.draw.rect(screen, self.SAFE_TOP, top_rect, border_radius=3)
            elif tile.state == TileState.WARNING:
                blink = int(tile.timer * 14) % 2 == 0
                color = self.WARN_URGENT if (tile.timer < 0.35 and blink) else self.WARN_COLOR
                pygame.draw.rect(screen, color, rect, border_radius=5)
                # Progress bar showing time left before collapse
                ratio = max(0.0, min(1.0, tile.timer / max(tile.max_timer, 1e-5)))
                bar_w = int((TILE_WIDTH - 12) * ratio)
                bar_rect = pygame.Rect(int(tile.x) + 6, FLOOR_Y + 9, bar_w, 6)
                pygame.draw.rect(screen, (255, 255, 255), bar_rect, border_radius=2)

        # Coins
        for _, coin in env.coins:
            pygame.draw.circle(screen, self.COIN_COLOR, (int(coin.x), int(coin.y)), int(coin.radius))
            pygame.draw.circle(screen, (255, 255, 255), (int(coin.x) - 3, int(coin.y) - 3), 3)

        # Agents
        best = env.best_agent() if (highlight_best and env.agents) else None
        for agent in env.agents:
            if not agent.alive:
                continue
            is_best = best is not None and agent.agent_id == best.agent_id and len(env.agents) > 1
            rect = pygame.Rect(int(agent.x), int(agent.y), PLAYER_W, PLAYER_H)
            if is_best:
                pygame.draw.rect(screen, self.BEST_COLOR, rect, border_radius=6)
                pygame.draw.rect(screen, (255, 255, 255), rect, width=2, border_radius=6)
            elif len(env.agents) == 1:
                pygame.draw.rect(screen, self.AGENT_COLOR, rect, border_radius=6)
                pygame.draw.rect(screen, (255, 255, 255), rect, width=2, border_radius=6)
            else:
                # Semi-transparent surface for population swarm
                surf = pygame.Surface((PLAYER_W, PLAYER_H), pygame.SRCALPHA)
                pygame.draw.rect(surf, (56, 189, 248, 120), (0, 0, PLAYER_W, PLAYER_H), border_radius=6)
                pygame.draw.rect(
                    surf, (186, 230, 253, 180), (0, 0, PLAYER_W, PLAYER_H), width=1, border_radius=6
                )
                screen.blit(surf, (int(agent.x), int(agent.y)))

        # HUD
        y_off = 12
        for idx, line in enumerate(hud_lines):
            font = self.font if idx == 0 else self.small_font
            color = self.TEXT_COLOR if idx == 0 else self.MUTED_TEXT
            surf = font.render(line, True, color)
            screen.blit(surf, (14, y_off))
            y_off += 24 if idx == 0 else 20

        pygame.display.flip()
        if fps > 0:
            self.clock.tick(fps)

    def close(self) -> None:
        self.pygame.quit()
