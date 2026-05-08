"""Vegas Minesweeper: The Bankroll Edition.

A functional prototype that recasts Minesweeper as a sportsbook:
  * Each unrevealed square is a bet whose cost scales with safety.
  * Risky reveals pay larger dividends; mines burn 25% of the bankroll.
  * A constraint-propagation probability engine drives live American odds.
  * Right-click any cell to buy 3x3 insurance for 10% of the bankroll;
    if a mine is hit inside the insured area the penalty is voided and
    the player collects an indemnity payout.

Controls
--------
  Left click       -> place a bet (reveal a square)
  Shift + click    -> toggle a flag (declare 'mine' to inform the odds engine)
  Right click      -> buy 3x3 insurance centered on the cell
  R                -> restart
  Esc              -> quit
"""

from __future__ import annotations

import random
import sys

import pygame

# ---------- Configuration ----------
GRID_W, GRID_H = 16, 16
NUM_MINES = 40
CELL = 36
HUD_H = 132
WIDTH = GRID_W * CELL
HEIGHT = GRID_H * CELL + HUD_H

STARTING_BANKROLL = 1000.0
BASE_FEE = 20.0           # max click cost when P(mine) == 0
BASE_PAYOUT = 100.0       # scales the risk-weighted dividend
MIN_PAYOUT = 5.0          # floor so safe-looking squares still pay something
MINE_PENALTY_PCT = 0.25   # bankroll burn on an uninsured boom
INSURANCE_COST_PCT = 0.10
INDEMNITY_PAYOUT = 50.0

# Colors
BG = (24, 24, 32)
HUD_BG = (12, 12, 20)
HUD_LINE = (40, 40, 55)
GRID_LINE = (60, 60, 75)
COVERED = (90, 95, 110)
COVERED_HL = (130, 135, 155)
REVEALED = (200, 200, 210)
MINE_COLOR = (200, 40, 40)
INSURANCE_TINT = (255, 200, 60)
FLAG_COLOR = (220, 40, 40)
TEXT_LIGHT = (235, 235, 240)
TEXT_DIM = (160, 160, 175)
TEXT_DARK = (20, 20, 30)
GREEN = (60, 210, 110)
RED = (230, 70, 70)
ACCENT = (255, 200, 60)

NUMBER_COLORS = {
    1: (40, 90, 220),
    2: (40, 160, 60),
    3: (220, 60, 60),
    4: (130, 40, 180),
    5: (160, 90, 30),
    6: (40, 180, 200),
    7: (40, 40, 40),
    8: (90, 90, 90),
}


def neighbors(x: int, y: int):
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx, ny = x + dx, y + dy
            if 0 <= nx < GRID_W and 0 <= ny < GRID_H:
                yield nx, ny


def to_american(p_safe: float) -> int:
    """Convert probability of the 'safe' outcome to American odds."""
    p = max(1e-6, min(1 - 1e-6, p_safe))
    if p >= 0.5:
        return -int(round(100.0 * p / (1.0 - p)))
    return int(round(100.0 * (1.0 - p) / p))


def fmt_american(odds: int) -> str:
    return f"+{odds}" if odds > 0 else f"{odds}"


class Game:
    def __init__(self):
        self.bankroll = STARTING_BANKROLL
        self.last_payout = 0.0
        self.mines = [[False] * GRID_W for _ in range(GRID_H)]
        self.numbers = [[0] * GRID_W for _ in range(GRID_H)]
        self.revealed = [[False] * GRID_W for _ in range(GRID_H)]
        self.flagged = [[False] * GRID_W for _ in range(GRID_H)]
        self.insured = [[False] * GRID_W for _ in range(GRID_H)]
        self.placed = False
        self.game_over = False
        self.won = False
        self.message = "Click a square to place your first bet."
        prior = NUM_MINES / float(GRID_W * GRID_H)
        self.probs = [[prior] * GRID_W for _ in range(GRID_H)]

    # ----- Board setup -----
    def place_mines(self, sx: int, sy: int) -> None:
        forbidden = {(sx, sy)}
        for nx, ny in neighbors(sx, sy):
            forbidden.add((nx, ny))
        candidates = [
            (x, y) for y in range(GRID_H) for x in range(GRID_W) if (x, y) not in forbidden
        ]
        for x, y in random.sample(candidates, NUM_MINES):
            self.mines[y][x] = True
        for y in range(GRID_H):
            for x in range(GRID_W):
                if self.mines[y][x]:
                    continue
                self.numbers[y][x] = sum(1 for nx, ny in neighbors(x, y) if self.mines[ny][nx])
        self.placed = True

    # ----- Probability engine -----
    def calculate_odds(self, x: int | None = None, y: int | None = None) -> None:
        """Recompute P(mine) for every cell.

        Strategy: for each revealed numbered square, evaluate the local
        constraint (adjacent_mines - flagged_neighbors) / unrevealed_neighbors
        and average that pressure across the unrevealed cells it touches.
        Cells outside any constraint fall back to the global mine density.
        Flagged cells are pinned at 1.0; revealed cells at 0.0.
        """
        sums = [[0.0] * GRID_W for _ in range(GRID_H)]
        counts = [[0] * GRID_W for _ in range(GRID_H)]
        flagged_total = 0
        unrevealed_total = 0
        for yy in range(GRID_H):
            for xx in range(GRID_W):
                if self.flagged[yy][xx]:
                    flagged_total += 1
                if not self.revealed[yy][xx]:
                    unrevealed_total += 1
        for yy in range(GRID_H):
            for xx in range(GRID_W):
                if not self.revealed[yy][xx] or self.numbers[yy][xx] == 0:
                    continue
                unrev = []
                f = 0
                for nx, ny in neighbors(xx, yy):
                    if self.flagged[ny][nx]:
                        f += 1
                    elif not self.revealed[ny][nx]:
                        unrev.append((nx, ny))
                if not unrev:
                    continue
                local_p = (self.numbers[yy][xx] - f) / len(unrev)
                local_p = max(0.0, min(1.0, local_p))
                for nx, ny in unrev:
                    sums[ny][nx] += local_p
                    counts[ny][nx] += 1
        unrev_unflagged = max(1, unrevealed_total - flagged_total)
        global_p = max(0.0, (NUM_MINES - flagged_total) / unrev_unflagged)
        for yy in range(GRID_H):
            for xx in range(GRID_W):
                if self.revealed[yy][xx]:
                    self.probs[yy][xx] = 0.0
                elif self.flagged[yy][xx]:
                    self.probs[yy][xx] = 1.0
                elif counts[yy][xx] > 0:
                    self.probs[yy][xx] = sums[yy][xx] / counts[yy][xx]
                else:
                    self.probs[yy][xx] = global_p

    # ----- Bet pricing -----
    def cost_to_click(self, x: int, y: int) -> float:
        return BASE_FEE * (1.0 - self.probs[y][x])

    def expected_payout(self, x: int, y: int) -> float:
        return max(MIN_PAYOUT, BASE_PAYOUT * self.probs[y][x])

    # ----- Actions -----
    def reveal(self, x: int, y: int) -> None:
        if self.game_over or self.revealed[y][x] or self.flagged[y][x]:
            return
        if not self.placed:
            self.place_mines(x, y)
            self.calculate_odds(x, y)
        cost = self.cost_to_click(x, y)
        self.bankroll -= cost
        if self.mines[y][x]:
            self._handle_mine(x, y, cost)
        else:
            payout = self.expected_payout(x, y)
            self.bankroll += payout
            self.last_payout = payout - cost
            self._flood(x, y)
            self.message = f"SAFE  cost ${cost:,.2f}  +${payout:,.2f}"
        self._check_terminal()
        self.calculate_odds(x, y)

    def _handle_mine(self, x: int, y: int, cost: float) -> None:
        self.revealed[y][x] = True
        if self.insured[y][x]:
            self.bankroll += INDEMNITY_PAYOUT
            self.last_payout = INDEMNITY_PAYOUT - cost
            self.message = f"BOOM (insured)  indemnity +${INDEMNITY_PAYOUT:,.2f}"
            self.insured[y][x] = False
        else:
            penalty = self.bankroll * MINE_PENALTY_PCT
            self.bankroll -= penalty
            self.last_payout = -(penalty + cost)
            self.message = (
                f"BOOM uninsured  -${penalty:,.2f} ({MINE_PENALTY_PCT*100:.0f}% of bankroll)"
            )

    def _flood(self, x: int, y: int) -> None:
        stack = [(x, y)]
        seen: set[tuple[int, int]] = set()
        while stack:
            cx, cy = stack.pop()
            if (cx, cy) in seen:
                continue
            seen.add((cx, cy))
            if self.flagged[cy][cx] or self.mines[cy][cx]:
                continue
            self.revealed[cy][cx] = True
            if self.numbers[cy][cx] == 0:
                for nx, ny in neighbors(cx, cy):
                    if not self.revealed[ny][nx]:
                        stack.append((nx, ny))

    def buy_insurance(self, cx: int, cy: int) -> bool:
        if self.game_over or not self.placed:
            return False
        cost = self.bankroll * INSURANCE_COST_PCT
        if cost <= 0:
            return False
        self.bankroll -= cost
        self.insured[cy][cx] = True
        for nx, ny in neighbors(cx, cy):
            self.insured[ny][nx] = True
        self.last_payout = -cost
        self.message = f"Insurance bought 3x3 @({cx},{cy}) for ${cost:,.2f}"
        return True

    def toggle_flag(self, x: int, y: int) -> None:
        if self.revealed[y][x] or self.game_over:
            return
        self.flagged[y][x] = not self.flagged[y][x]
        self.calculate_odds(x, y)

    def _check_terminal(self) -> None:
        if self.bankroll <= 0:
            self.game_over = True
            self.message = "BUSTED. Bankroll wiped. Press R to rebuy."
            return
        for y in range(GRID_H):
            for x in range(GRID_W):
                if not self.mines[y][x] and not self.revealed[y][x]:
                    return
        self.game_over = True
        self.won = True
        self.message = "JACKPOT. Board cleared. Press R to play again."


# ---------- Rendering ----------
def draw_cell(surf, num_font, game: Game, x: int, y: int, hover: bool) -> None:
    rect = pygame.Rect(x * CELL, y * CELL + HUD_H, CELL, CELL)
    if game.revealed[y][x]:
        if game.mines[y][x]:
            pygame.draw.rect(surf, MINE_COLOR, rect)
            pygame.draw.circle(surf, (20, 20, 20), rect.center, CELL // 4)
        else:
            pygame.draw.rect(surf, REVEALED, rect)
            n = game.numbers[y][x]
            if n > 0:
                color = NUMBER_COLORS.get(n, TEXT_DARK)
                txt = num_font.render(str(n), True, color)
                surf.blit(txt, txt.get_rect(center=rect.center))
    else:
        color = COVERED_HL if hover else COVERED
        pygame.draw.rect(surf, color, rect)
        if game.insured[y][x]:
            pygame.draw.rect(surf, INSURANCE_TINT, rect.inflate(-4, -4), 2)
        if game.flagged[y][x]:
            pygame.draw.polygon(
                surf,
                FLAG_COLOR,
                [
                    (rect.centerx - 6, rect.centery - 8),
                    (rect.centerx + 8, rect.centery - 4),
                    (rect.centerx - 6, rect.centery),
                ],
            )
            pygame.draw.line(
                surf, (30, 30, 30),
                (rect.centerx - 6, rect.centery - 8),
                (rect.centerx - 6, rect.centery + 8), 2,
            )
    pygame.draw.rect(surf, GRID_LINE, rect, 1)


def draw_hud(surf, font, big_font, small_font, game: Game, hover_cell):
    pygame.draw.rect(surf, HUD_BG, (0, 0, WIDTH, HUD_H))
    pygame.draw.line(surf, HUD_LINE, (0, HUD_H - 1), (WIDTH, HUD_H - 1))

    pl = game.bankroll - STARTING_BANKROLL
    pl_color = GREEN if pl >= 0 else RED
    last_color = GREEN if game.last_payout >= 0 else RED

    bankroll_txt = big_font.render(f"Bankroll  ${game.bankroll:,.2f}", True, ACCENT)
    pl_txt = font.render(
        f"P/L  {'+' if pl >= 0 else ''}${pl:,.2f}", True, pl_color
    )
    last_txt = font.render(
        f"Last  {'+' if game.last_payout >= 0 else ''}${game.last_payout:,.2f}",
        True, last_color,
    )
    msg_txt = font.render(game.message, True, TEXT_LIGHT)

    surf.blit(bankroll_txt, (12, 6))
    surf.blit(pl_txt, (12, 40))
    surf.blit(last_txt, (180, 40))
    surf.blit(msg_txt, (12, 64))

    if hover_cell:
        x, y = hover_cell
        if not game.revealed[y][x]:
            p_mine = game.probs[y][x]
            p_safe = 1.0 - p_mine
            cost = game.cost_to_click(x, y)
            payout = game.expected_payout(x, y)
            ev = p_safe * payout - cost - p_mine * game.bankroll * MINE_PENALTY_PCT
            ev_color = GREEN if ev >= 0 else RED
            insured_tag = " [INS]" if game.insured[y][x] else ""
            line1 = font.render(
                f"({x:2d},{y:2d}){insured_tag}  P(mine) {p_mine*100:5.1f}%   "
                f"Odds(safe) {fmt_american(to_american(p_safe))}",
                True, TEXT_LIGHT,
            )
            line2 = small_font.render(
                f"Cost ${cost:5.2f}   Win ${payout:6.2f}   "
                f"EV ${ev:+7.2f}",
                True, ev_color,
            )
            surf.blit(line1, (12, 90))
            surf.blit(line2, (12, 112))
    else:
        hint = small_font.render(
            "L-click bet  *  Shift+L flag  *  R-click 3x3 insurance  *  R restart",
            True, TEXT_DIM,
        )
        surf.blit(hint, (12, 108))


def main() -> None:
    pygame.init()
    pygame.display.set_caption("Vegas Minesweeper: The Bankroll Edition")
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas,menlo,monospace", 16)
    small_font = pygame.font.SysFont("consolas,menlo,monospace", 14)
    big_font = pygame.font.SysFont("consolas,menlo,monospace", 26, bold=True)
    num_font = pygame.font.SysFont("consolas,menlo,monospace", 22, bold=True)
    game = Game()

    while True:
        mouse_x, mouse_y = pygame.mouse.get_pos()
        hover_cell = None
        if mouse_y >= HUD_H:
            cx = mouse_x // CELL
            cy = (mouse_y - HUD_H) // CELL
            if 0 <= cx < GRID_W and 0 <= cy < GRID_H:
                hover_cell = (cx, cy)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    game = Game()
                elif event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
            if event.type == pygame.MOUSEBUTTONDOWN and not game.game_over:
                if event.pos[1] < HUD_H:
                    continue
                cx = event.pos[0] // CELL
                cy = (event.pos[1] - HUD_H) // CELL
                if not (0 <= cx < GRID_W and 0 <= cy < GRID_H):
                    continue
                if event.button == 1:
                    if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                        game.toggle_flag(cx, cy)
                    else:
                        game.reveal(cx, cy)
                elif event.button == 3:
                    game.buy_insurance(cx, cy)

        screen.fill(BG)
        for y in range(GRID_H):
            for x in range(GRID_W):
                draw_cell(screen, num_font, game, x, y, hover=(hover_cell == (x, y)))
        draw_hud(screen, font, big_font, small_font, game, hover_cell)
        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
