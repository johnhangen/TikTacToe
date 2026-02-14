"""Pygame GUI: Play Quantum Tic-Tac-Toe against a trained AI."""

import sys
import time

import numpy as np
import pygame
import torch

from quantum_ttt.config import Config
from quantum_ttt.env import QuantumTTTEnv
from quantum_ttt.model import DualHeadDQN, select_action

# --------------- constants ---------------
WIDTH, HEIGHT = 600, 700
BOARD_TOP = 120
CELL = 150
BOARD_SIZE = CELL * 3
LINE_W = 4

# colours
BG = (30, 30, 30)
GRID = (80, 80, 80)
CELL_EMPTY = (50, 50, 50)
RED = (220, 60, 60)
BLUE = (60, 120, 220)
WHITE = (240, 240, 240)
DIM_WHITE = (180, 180, 180)
HOVER_TINT = (80, 80, 80)
OVERLAY_BG = (0, 0, 0, 180)
BTN_BG = (70, 70, 70)
BTN_HOVER = (100, 100, 100)
YELLOW_GLOW = (255, 255, 80)

AI_DELAY = 0.5  # seconds
Q_LOW = (220, 60, 60)    # red  — worst Q
Q_HIGH = (60, 200, 60)   # green — best Q
Q_MID = (220, 200, 60)   # yellow — middle


def _q_colour(val: float, lo: float, hi: float) -> tuple[int, int, int]:
    """Map a Q-value to a red-yellow-green gradient."""
    if hi - lo < 1e-6:
        return Q_MID
    t = max(0.0, min(1.0, (val - lo) / (hi - lo)))
    if t < 0.5:
        s = t * 2
        return (int(Q_LOW[0] + (Q_MID[0] - Q_LOW[0]) * s),
                int(Q_LOW[1] + (Q_MID[1] - Q_LOW[1]) * s),
                int(Q_LOW[2] + (Q_MID[2] - Q_LOW[2]) * s))
    else:
        s = (t - 0.5) * 2
        return (int(Q_MID[0] + (Q_HIGH[0] - Q_MID[0]) * s),
                int(Q_MID[1] + (Q_HIGH[1] - Q_MID[1]) * s),
                int(Q_MID[2] + (Q_HIGH[2] - Q_MID[2]) * s))


def get_q_values(model: DualHeadDQN, obs: np.ndarray, phase: int
                 ) -> np.ndarray:
    """Return raw Q-values for the given phase head."""
    with torch.no_grad():
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        measure_q, place_q = model(obs_t)
        if phase == 0:
            return measure_q[0].numpy()
        return place_q[0].numpy()


def load_model(path: str = "policy_net.pt") -> DualHeadDQN:
    cfg = Config()
    model = DualHeadDQN(cfg)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def cell_rect(col: int, row: int) -> pygame.Rect:
    x = (WIDTH - BOARD_SIZE) // 2 + col * CELL
    y = BOARD_TOP + row * CELL
    return pygame.Rect(x, y, CELL, CELL)


def draw_cup(surf: pygame.Surface, rect: pygame.Rect, colour: tuple):
    cx, cy = rect.center
    r = CELL // 4
    # cup body (trapezoid-ish)
    pygame.draw.circle(surf, colour, (cx, cy), r)
    pygame.draw.rect(surf, colour, (cx - r, cy, r * 2, r // 2))
    # rim highlight
    pygame.draw.circle(surf, (*colour[:3],), (cx, cy), r, 3)


def draw_x(surf: pygame.Surface, rect: pygame.Rect):
    m = 30
    colour = RED
    pygame.draw.line(surf, colour, (rect.left + m, rect.top + m),
                     (rect.right - m, rect.bottom - m), 6)
    pygame.draw.line(surf, colour, (rect.right - m, rect.top + m),
                     (rect.left + m, rect.bottom - m), 6)


def draw_o(surf: pygame.Surface, rect: pygame.Rect):
    cx, cy = rect.center
    pygame.draw.circle(surf, BLUE, (cx, cy), CELL // 4, 5)


def _draw_cell_value(surf, rect, val, alpha=255):
    """Draw a cell's piece. If alpha < 255, draw onto a temp surface."""
    if val == 0:
        return
    if alpha < 255:
        tmp = pygame.Surface((rect.w, rect.h), pygame.SRCALPHA)
        tmp_rect = pygame.Rect(0, 0, rect.w, rect.h)
        if val == 1:
            draw_cup(tmp, tmp_rect, RED)
        elif val == 2:
            draw_cup(tmp, tmp_rect, BLUE)
        elif val == 3:
            draw_x(tmp, tmp_rect)
        elif val == 4:
            draw_o(tmp, tmp_rect)
        tmp.set_alpha(alpha)
        surf.blit(tmp, rect.topleft)
    else:
        if val == 1:
            draw_cup(surf, rect, RED)
        elif val == 2:
            draw_cup(surf, rect, BLUE)
        elif val == 3:
            draw_x(surf, rect)
        elif val == 4:
            draw_o(surf, rect)


def draw_board(surf: pygame.Surface, board: np.ndarray, hover_cell: int | None,
               valid_cells: set[int], phase: int, is_human_turn: bool,
               q_values: np.ndarray | None = None, q_font: pygame.font.Font | None = None,
               collapse_anim: dict | None = None):
    # precompute Q colour range for valid cells only
    q_lo = q_hi = 0.0
    if q_values is not None and phase == 1 and valid_cells:
        valid_qs = [q_values[i] for i in valid_cells]
        q_lo, q_hi = min(valid_qs), max(valid_qs)

    # collapse animation timing
    anim_cells = {}
    anim_phase_str = None  # "blink" or "glow"
    anim_glow_alpha = 0
    if collapse_anim is not None:
        elapsed = time.time() - collapse_anim["start"]
        duration = collapse_anim["duration"]
        anim_cells = collapse_anim["cells"]
        if elapsed < duration * 0.5:
            anim_phase_str = "blink"
        else:
            anim_phase_str = "glow"
            glow_progress = (elapsed - duration * 0.5) / (duration * 0.5)
            anim_glow_alpha = max(0, int(200 * (1.0 - glow_progress)))

    for idx in range(9):
        r, c = divmod(idx, 3)
        rect = cell_rect(c, r)

        # cell background
        bg = CELL_EMPTY
        if is_human_turn and phase == 1 and idx in valid_cells:
            if idx == hover_cell:
                bg = HOVER_TINT
            else:
                bg = (60, 60, 60)
        pygame.draw.rect(surf, bg, rect)
        pygame.draw.rect(surf, GRID, rect, LINE_W)

        # collapse animation for this cell
        if idx in anim_cells and collapse_anim is not None:
            old_val, new_val = anim_cells[idx]
            elapsed = time.time() - collapse_anim["start"]
            if anim_phase_str == "blink":
                # alternate old value and empty every 60ms
                cycle = int(elapsed / 0.06)
                if cycle % 2 == 0:
                    _draw_cell_value(surf, rect, old_val)
                # else draw nothing (empty blink)
            else:
                # glow phase: draw final value with yellow glow border
                _draw_cell_value(surf, rect, new_val)
                if anim_glow_alpha > 0:
                    glow_rect = rect.inflate(-4, -4)
                    glow_surf = pygame.Surface((glow_rect.w, glow_rect.h), pygame.SRCALPHA)
                    pygame.draw.rect(glow_surf, (*YELLOW_GLOW, anim_glow_alpha),
                                     (0, 0, glow_rect.w, glow_rect.h), 4, border_radius=4)
                    surf.blit(glow_surf, glow_rect.topleft)
            continue

        # normal cell contents
        val = board[idx]
        _draw_cell_value(surf, rect, val)

        # Q-value overlay (place phase, valid cells only)
        if q_values is not None and phase == 1 and idx in valid_cells and q_font:
            qv = q_values[idx]
            colour = _q_colour(qv, q_lo, q_hi)
            txt = q_font.render(f"{qv:+.2f}", True, colour)
            surf.blit(txt, txt.get_rect(centerx=rect.centerx,
                                        bottom=rect.bottom - 8))


def draw_button(surf: pygame.Surface, rect: pygame.Rect, text: str,
                font: pygame.font.Font, hover: bool) -> None:
    colour = BTN_HOVER if hover else BTN_BG
    pygame.draw.rect(surf, colour, rect, border_radius=8)
    pygame.draw.rect(surf, WHITE, rect, 2, border_radius=8)
    label = font.render(text, True, WHITE)
    surf.blit(label, label.get_rect(center=rect.center))


def draw_checkbox(surf: pygame.Surface, rect: pygame.Rect, checked: bool,
                  label: str, font: pygame.font.Font):
    pygame.draw.rect(surf, WHITE, rect, 2, border_radius=4)
    if checked:
        inner = rect.inflate(-8, -8)
        pygame.draw.rect(surf, Q_HIGH, inner, border_radius=2)
    lbl = font.render(label, True, WHITE)
    surf.blit(lbl, (rect.right + 10, rect.y + 3))


def cell_from_pos(pos: tuple[int, int]) -> int | None:
    x, y = pos
    bx = (WIDTH - BOARD_SIZE) // 2
    by = BOARD_TOP
    if bx <= x < bx + BOARD_SIZE and by <= y < by + BOARD_SIZE:
        col = (x - bx) // CELL
        row = (y - by) // CELL
        return row * 3 + col
    return None


def _take_snapshot(env: QuantumTTTEnv) -> dict:
    return {
        "board": env.board.copy(),
        "player": env.current_player,
        "phase": env.phase,
        "steps": env.steps,
    }


def _restore_snapshot(env: QuantumTTTEnv, snap: dict):
    env.board[:] = snap["board"]
    env.current_player = snap["player"]
    env.phase = snap["phase"]
    env.steps = snap["steps"]


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Quantum Tic-Tac-Toe")
    clock = pygame.time.Clock()

    title_font = pygame.font.SysFont("consolas", 32, bold=True)
    info_font = pygame.font.SysFont("consolas", 22)
    btn_font = pygame.font.SysFont("consolas", 20, bold=True)
    overlay_font = pygame.font.SysFont("consolas", 48, bold=True)
    q_font = pygame.font.SysFont("consolas", 16, bold=True)
    gear_font = pygame.font.SysFont("segoe ui symbol", 24)
    setting_font = pygame.font.SysFont("consolas", 18)
    small_font = pygame.font.SysFont("consolas", 14)

    model = load_model()
    cfg = Config()
    env = QuantumTTTEnv(cfg)
    env.reset()

    game_over = False
    result_text = ""
    ai_pending = False
    ai_move_time = 0.0

    # --- new state ---
    ai_epsilon = 0.0
    human_player = 0         # 0 = red, 1 = blue
    watch_mode = False
    history: list[dict] = []
    collapse_anim = None     # or {"start": float, "cells": {idx: (old, new)}, "duration": 0.6}

    # settings state
    show_settings = False
    show_q_values = False
    dragging_slider = False
    gear_rect = pygame.Rect(WIDTH - 44, 10, 34, 34)

    # settings panel — expanded to ~250px tall
    settings_panel = pygame.Rect(WIDTH - 240, 50, 230, 220)
    sp_x = settings_panel.x + 10
    sp_y = settings_panel.y + 12
    row_h = 36

    q_toggle_rect = pygame.Rect(sp_x, sp_y, 26, 26)
    blue_toggle_rect = pygame.Rect(sp_x, sp_y + row_h, 26, 26)
    watch_toggle_rect = pygame.Rect(sp_x, sp_y + row_h * 2, 26, 26)

    # slider
    slider_label_y = sp_y + row_h * 3
    slider_track_x = sp_x + 10
    slider_track_w = 170
    slider_track_y = slider_label_y + 22
    slider_track_rect = pygame.Rect(slider_track_x, slider_track_y - 6, slider_track_w, 12)

    edit_board_btn = pygame.Rect(sp_x, sp_y + row_h * 4 + 12, 210, 32)

    # board editor state
    edit_mode = False
    edit_board = np.zeros(9, dtype=np.int8)
    edit_player = 0   # 0=red, 1=blue
    edit_phase = 0    # 0=measure, 1=place
    CELL_CYCLE = [0, 1, 2, 3, 4]  # empty, red cup, blue cup, X, O
    CELL_LABELS = {0: "Empty", 1: "Red Cup", 2: "Blue Cup", 3: "X (Red)", 4: "O (Blue)"}

    # editor UI rects (below board)
    editor_panel_y = BOARD_TOP + BOARD_SIZE + 15
    player_toggle_btn = pygame.Rect(WIDTH // 2 - 200, editor_panel_y, 180, 36)
    phase_toggle_btn = pygame.Rect(WIDTH // 2 + 20, editor_panel_y, 180, 36)
    play_from_btn = pygame.Rect(WIDTH // 2 - 200, editor_panel_y + 50, 180, 40)
    cancel_edit_btn = pygame.Rect(WIDTH // 2 + 20, editor_panel_y + 50, 180, 40)

    # button rects for measure phase
    btn_w, btn_h = 160, 50
    btn_y = BOARD_TOP + BOARD_SIZE + 30
    skip_btn = pygame.Rect(WIDTH // 2 - btn_w - 20, btn_y, btn_w, btn_h)
    collapse_btn = pygame.Rect(WIDTH // 2 + 20, btn_y, btn_w, btn_h)
    play_again_btn = pygame.Rect(WIDTH // 2 - 100, HEIGHT // 2 + 40, 200, 50)

    # undo button (top-left)
    undo_btn = pygame.Rect(10, 15, 80, 34)

    def reset_game():
        nonlocal game_over, result_text, ai_pending, ai_move_time, collapse_anim
        env.reset()
        game_over = False
        result_text = ""
        ai_pending = False
        ai_move_time = 0.0
        collapse_anim = None
        history.clear()

    def is_human_turn_now() -> bool:
        if watch_mode:
            return False
        return env.current_player == human_player and not ai_pending

    def is_ai_turn_now() -> bool:
        if watch_mode:
            return True
        return env.current_player != human_player

    def do_step(action: int) -> tuple[bool, str]:
        """Execute env.step with snapshot + collapse animation detection."""
        nonlocal collapse_anim
        snap = _take_snapshot(env)
        history.append(snap)

        pre_board = env.board.copy()
        _, _, done, info = env.step(action)

        # detect collapse: phase==0 and action==1
        if snap["phase"] == 0 and action == 1 and info.get("valid", True):
            changed = {}
            for i in range(9):
                if pre_board[i] != env.board[i]:
                    changed[i] = (int(pre_board[i]), int(env.board[i]))
            if changed:
                collapse_anim = {
                    "start": time.time(),
                    "cells": changed,
                    "duration": 0.6,
                }

        if not info.get("valid", True):
            # invalid move — pop snapshot
            history.pop()

        rt = ""
        if done:
            rt = _result_text(env, human_player, watch_mode)
        return done, rt

    running = True
    while running:
        mouse_pos = pygame.mouse.get_pos()
        hover_cell = cell_from_pos(mouse_pos)

        # check collapse animation expiry
        if collapse_anim is not None:
            elapsed = time.time() - collapse_anim["start"]
            if elapsed >= collapse_anim["duration"]:
                collapse_anim = None

        animating = collapse_anim is not None

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                break

            # slider dragging (always handle mouse motion/up for slider)
            if event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                dragging_slider = False
            if event.type == pygame.MOUSEMOTION and dragging_slider:
                rel_x = max(0, min(slider_track_w, event.pos[0] - slider_track_x))
                ai_epsilon = 0.5 * (rel_x / slider_track_w)

            if animating:
                continue  # skip all input during animation

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                # --- board editor mode ---
                if edit_mode:
                    clicked = cell_from_pos(event.pos)
                    if clicked is not None:
                        cur = int(edit_board[clicked])
                        nxt = CELL_CYCLE[(CELL_CYCLE.index(cur) + 1) % len(CELL_CYCLE)]
                        edit_board[clicked] = nxt
                        continue
                    if player_toggle_btn.collidepoint(event.pos):
                        edit_player = 1 - edit_player
                        continue
                    if phase_toggle_btn.collidepoint(event.pos):
                        edit_phase = 1 - edit_phase
                        continue
                    if play_from_btn.collidepoint(event.pos):
                        # apply custom position and start game
                        env.board[:] = edit_board
                        env.current_player = edit_player
                        env.phase = edit_phase
                        env.steps = 0
                        game_over = False
                        result_text = ""
                        ai_pending = False
                        collapse_anim = None
                        history.clear()
                        edit_mode = False
                        show_settings = False
                        continue
                    if cancel_edit_btn.collidepoint(event.pos):
                        edit_mode = False
                        continue
                    continue

                # settings gear
                if gear_rect.collidepoint(event.pos):
                    show_settings = not show_settings
                    continue

                if show_settings and settings_panel.collidepoint(event.pos):
                    if q_toggle_rect.collidepoint(event.pos):
                        show_q_values = not show_q_values
                        continue
                    if blue_toggle_rect.collidepoint(event.pos):
                        human_player = 1 - human_player
                        reset_game()
                        continue
                    if watch_toggle_rect.collidepoint(event.pos):
                        watch_mode = not watch_mode
                        reset_game()
                        continue
                    if slider_track_rect.collidepoint(event.pos):
                        dragging_slider = True
                        rel_x = max(0, min(slider_track_w, event.pos[0] - slider_track_x))
                        ai_epsilon = 0.5 * (rel_x / slider_track_w)
                        continue
                    if edit_board_btn.collidepoint(event.pos):
                        edit_mode = True
                        edit_board[:] = env.board
                        edit_player = env.current_player
                        edit_phase = env.phase
                        show_settings = False
                        continue
                    continue

                if game_over:
                    if play_again_btn.collidepoint(event.pos):
                        reset_game()
                    continue

                # undo button
                if (undo_btn.collidepoint(event.pos) and len(history) > 0
                        and is_human_turn_now() and not watch_mode):
                    # undo last move(s) — pop AI move then human move
                    if len(history) > 0:
                        # if it's human turn, the last entry is AI's move (or human's if AI hasn't gone)
                        # pop until it's human's turn again
                        _restore_snapshot(env, history.pop())
                        # if still AI turn after undo, pop one more
                        while history and env.current_player != human_player:
                            _restore_snapshot(env, history.pop())
                        game_over = False
                        result_text = ""
                        ai_pending = False
                        collapse_anim = None
                    continue

                # only accept clicks on human turn (not in watch mode)
                if not is_human_turn_now():
                    continue

                valid = env.get_valid_actions()

                if env.phase == 0:
                    # measure phase — check buttons
                    if skip_btn.collidepoint(event.pos) and 0 in valid:
                        done, rt = do_step(0)
                        if done:
                            game_over = True
                            result_text = rt
                    elif collapse_btn.collidepoint(event.pos) and 1 in valid:
                        done, rt = do_step(1)
                        if done:
                            game_over = True
                            result_text = rt
                else:
                    # place phase — check board click
                    clicked = cell_from_pos(event.pos)
                    if clicked is not None and clicked in valid:
                        done, rt = do_step(clicked)
                        if done:
                            game_over = True
                            result_text = rt

            # right-click: cycle cell backwards in editor
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 3 and edit_mode:
                clicked = cell_from_pos(event.pos)
                if clicked is not None:
                    cur = int(edit_board[clicked])
                    nxt = CELL_CYCLE[(CELL_CYCLE.index(cur) - 1) % len(CELL_CYCLE)]
                    edit_board[clicked] = nxt

        # --- AI turn logic (skip during animation and edit mode) ---
        if animating or edit_mode:
            pass
        elif not game_over and is_ai_turn_now() and not ai_pending:
            ai_pending = True
            ai_move_time = time.time() + AI_DELAY

        if not edit_mode and not animating and ai_pending and time.time() >= ai_move_time:
            ai_pending = False
            valid = env.get_valid_actions()
            obs = env._get_obs()
            action = select_action(model, obs, env.phase, valid, ai_epsilon)
            done, rt = do_step(action)
            # retry once if invalid
            if not done and len(history) > 0 and not history[-1].get("_valid", True):
                history.pop()
                valid = env.get_valid_actions()
                obs = env._get_obs()
                action = select_action(model, obs, env.phase, valid, ai_epsilon)
                done, rt = do_step(action)
            if done:
                game_over = True
                result_text = rt

        # ---------- draw ----------
        screen.fill(BG)

        if edit_mode:
            # --- editor UI ---
            title = title_font.render("Board Editor", True, WHITE)
            screen.blit(title, title.get_rect(centerx=WIDTH // 2, y=15))

            hint = info_font.render("Click cells to cycle pieces", True, DIM_WHITE)
            screen.blit(hint, hint.get_rect(centerx=WIDTH // 2, y=55))
            hint2 = q_font.render("Left=fwd  Right=back", True, DIM_WHITE)
            screen.blit(hint2, hint2.get_rect(centerx=WIDTH // 2, y=82))

            # draw the editable board
            for idx in range(9):
                r, c = divmod(idx, 3)
                rect = cell_rect(c, r)
                bg = HOVER_TINT if idx == hover_cell else CELL_EMPTY
                pygame.draw.rect(screen, bg, rect)
                pygame.draw.rect(screen, GRID, rect, LINE_W)
                val = edit_board[idx]
                _draw_cell_value(screen, rect, val)
                # label in corner
                lbl = q_font.render(CELL_LABELS[val], True, DIM_WHITE)
                screen.blit(lbl, (rect.x + 6, rect.y + 4))

            # player toggle
            p_col = RED if edit_player == 0 else BLUE
            p_txt = "Player: Red" if edit_player == 0 else "Player: Blue"
            pygame.draw.rect(screen, BTN_HOVER if player_toggle_btn.collidepoint(mouse_pos) else BTN_BG,
                             player_toggle_btn, border_radius=8)
            pygame.draw.rect(screen, p_col, player_toggle_btn, 2, border_radius=8)
            lbl = btn_font.render(p_txt, True, p_col)
            screen.blit(lbl, lbl.get_rect(center=player_toggle_btn.center))

            # phase toggle
            ph_txt = "Phase: Measure" if edit_phase == 0 else "Phase: Place"
            pygame.draw.rect(screen, BTN_HOVER if phase_toggle_btn.collidepoint(mouse_pos) else BTN_BG,
                             phase_toggle_btn, border_radius=8)
            pygame.draw.rect(screen, WHITE, phase_toggle_btn, 2, border_radius=8)
            lbl = btn_font.render(ph_txt, True, WHITE)
            screen.blit(lbl, lbl.get_rect(center=phase_toggle_btn.center))

            # play / cancel buttons
            draw_button(screen, play_from_btn, "Play From Here", btn_font,
                        play_from_btn.collidepoint(mouse_pos))
            draw_button(screen, cancel_edit_btn, "Cancel", btn_font,
                        cancel_edit_btn.collidepoint(mouse_pos))

            pygame.display.flip()
            clock.tick(60)
            continue

        # title
        title = title_font.render("Quantum Tic-Tac-Toe", True, WHITE)
        screen.blit(title, title.get_rect(centerx=WIDTH // 2, y=15))

        # undo button (only when there's history and it's human's turn, not watch mode)
        if len(history) > 0 and is_human_turn_now() and not watch_mode and not game_over:
            draw_button(screen, undo_btn, "Undo", small_font,
                        undo_btn.collidepoint(mouse_pos))

        # turn / phase info
        if not game_over:
            move_num = len(history)
            if watch_mode:
                p_name = "Red (AI)" if env.current_player == 0 else "Blue (AI)"
                turn_str = f"Move {move_num} \u2014 {p_name}"
                turn_col = RED if env.current_player == 0 else BLUE
            else:
                is_human = is_human_turn_now()
                turn_label_str = "Your Turn" if is_human else "AI Thinking..."
                turn_str = f"Move {move_num} \u2014 {turn_label_str}"
                turn_col = WHITE if is_human else DIM_WHITE
            phase_str = "Measure Phase" if env.phase == 0 else "Place Phase"

            turn_label = info_font.render(turn_str, True, turn_col)
            phase_label = info_font.render(phase_str, True, DIM_WHITE)
            screen.blit(turn_label, turn_label.get_rect(centerx=WIDTH // 2, y=60))
            screen.blit(phase_label, phase_label.get_rect(centerx=WIDTH // 2, y=88))

        # compute Q-values if enabled
        cur_q = None
        if show_q_values and not game_over:
            cur_q = get_q_values(model, env._get_obs(), env.phase)

        # board
        valid_set = set(env.get_valid_actions()) if env.phase == 1 else set()
        human_turn_now = is_human_turn_now() and not game_over
        draw_board(screen, env.board, hover_cell, valid_set, env.phase,
                   human_turn_now, cur_q, q_font, collapse_anim)

        # measure phase buttons (human turn only, or display in watch mode)
        show_measure_btns = (not game_over and env.phase == 0 and not animating
                             and is_human_turn_now())
        if show_measure_btns:
            draw_button(screen, skip_btn, "Skip", btn_font,
                        skip_btn.collidepoint(mouse_pos))
            draw_button(screen, collapse_btn, "Collapse!", btn_font,
                        collapse_btn.collidepoint(mouse_pos))
            # Q-values on measure buttons
            if cur_q is not None:
                q_lo, q_hi = cur_q.min(), cur_q.max()
                for i, btn in enumerate([skip_btn, collapse_btn]):
                    qv = cur_q[i]
                    colour = _q_colour(qv, q_lo, q_hi)
                    txt = q_font.render(f"Q={qv:+.2f}", True, colour)
                    screen.blit(txt, txt.get_rect(centerx=btn.centerx,
                                                   top=btn.bottom + 4))

        # settings gear icon
        gear_col = WHITE if show_settings else DIM_WHITE
        gear_label = gear_font.render("\u2699", True, gear_col)
        screen.blit(gear_label, gear_label.get_rect(center=gear_rect.center))

        # settings panel
        if show_settings:
            pygame.draw.rect(screen, (45, 45, 45), settings_panel, border_radius=8)
            pygame.draw.rect(screen, GRID, settings_panel, 2, border_radius=8)

            # Q-value checkbox
            draw_checkbox(screen, q_toggle_rect, show_q_values, "Show Q-Values", setting_font)

            # Play as Blue checkbox
            draw_checkbox(screen, blue_toggle_rect, human_player == 1, "Play as Blue", setting_font)

            # Watch AI vs AI checkbox
            draw_checkbox(screen, watch_toggle_rect, watch_mode, "Watch AI vs AI", setting_font)

            # AI Difficulty slider
            lbl = setting_font.render("AI Difficulty", True, WHITE)
            screen.blit(lbl, (sp_x, slider_label_y))

            # track
            pygame.draw.rect(screen, (100, 100, 100), slider_track_rect, border_radius=4)
            # filled portion
            knob_x = slider_track_x + int(slider_track_w * (ai_epsilon / 0.5))
            filled_rect = pygame.Rect(slider_track_x, slider_track_y - 6,
                                      knob_x - slider_track_x, 12)
            pygame.draw.rect(screen, BLUE, filled_rect, border_radius=4)
            # knob
            pygame.draw.circle(screen, WHITE, (knob_x, slider_track_y), 8)

            # labels
            hard_lbl = small_font.render("Hard", True, DIM_WHITE)
            easy_lbl = small_font.render("Easy", True, DIM_WHITE)
            screen.blit(hard_lbl, (slider_track_x, slider_track_y + 10))
            screen.blit(easy_lbl, (slider_track_x + slider_track_w - easy_lbl.get_width(),
                                   slider_track_y + 10))

            # edit board button
            draw_button(screen, edit_board_btn, "Edit Board...", setting_font,
                        edit_board_btn.collidepoint(mouse_pos))

        # game-over overlay
        if game_over:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill(OVERLAY_BG)
            screen.blit(overlay, (0, 0))

            res_label = overlay_font.render(result_text, True, WHITE)
            screen.blit(res_label, res_label.get_rect(centerx=WIDTH // 2,
                                                       centery=HEIGHT // 2 - 20))
            draw_button(screen, play_again_btn, "Play Again", btn_font,
                        play_again_btn.collidepoint(mouse_pos))

        pygame.display.flip()
        clock.tick(60)

    pygame.quit()
    sys.exit()


def _result_text(env: QuantumTTTEnv, human_player: int = 0,
                 watch_mode: bool = False) -> str:
    winner = env._check_win()
    if watch_mode:
        if winner == 3:
            return "Red Wins!"
        elif winner == 4:
            return "Blue Wins!"
        return "Draw!"
    # human vs AI
    human_symbol = 3 if human_player == 0 else 4  # red=X=3, blue=O=4
    if winner == human_symbol:
        return "You Win!"
    elif winner is not None and winner != human_symbol:
        return "AI Wins!"
    return "Draw!"


if __name__ == "__main__":
    main()
