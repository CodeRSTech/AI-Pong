"""Arcade window and dashboard presentation for a Pong game."""

from typing import TYPE_CHECKING

import arcade
import numpy as np

from src.audio import SoundEffects
from src.components.colors import (
    ARENA_BACKGROUND, ARENA_LINE, GRAY, PANEL_BACKGROUND, PANEL_BORDER,
    PLAYER_ACCENT, TEXT_MUTED, TEXT_PRIMARY, WEIGHT_NEGATIVE, WEIGHT_POSITIVE,
)
from src.ga.player import ACTION_LABELS, OBSERVATION_LABELS, effective_action
from src.timing import simulation_delta
from src.training_phase import TrainingPhase
from src.utils import logger

if TYPE_CHECKING:
    from src.game import Game


def _display_progress(game: "Game") -> tuple[str, float | None]:
    """Describe progress through the current timed game, not its wall time."""
    if game.training_update_callback is not None:
        if game.training_phase == TrainingPhase.VALIDATION.value:
            label = f"Validation {game.validation_scenario}/{game.validation_count}"
        elif game.training_phase == TrainingPhase.GAMEPLAY.value:
            label = TrainingPhase.GAMEPLAY.value
        else:
            return game.training_phase, None
    else:
        label = TrainingPhase.STANDALONE.value
    if game.timeout == -1:
        return f"{label} (unlimited)", None
    return label, min(1.0, max(0.0, game.time_running / game.timeout))


class _PongWindow(arcade.Window):
    """
    Arcade window that can either run a standalone epoch or host a training lifecycle.
    """

    network_node_radius = 11
    network_panel_margin_x = 105
    network_panel_margin_y = 60
    network_fallback_architecture = [7, 10, 8, 3]
    network_input_labels = OBSERVATION_LABELS
    network_output_labels = ACTION_LABELS

    def __init__(self, game_ref: "Game"):
        """Create the window and initialize presentation state for a game."""
        self.game = game_ref
        update_rate = 1.0 / (self.game.fps * self.game.speed)
        super().__init__(
            width=self.game.play_width + self.game.panel_width,
            height=self.game.height,
            title="Pong 2D (Arcade)",
            update_rate=update_rate
        )
        if self.game.sound_enabled:
            self.game._sound_effects = SoundEffects()
            # Lock the visible zone before stepping so event routing never consumes RNG.
            self.game.get_display_zone()
        self.set_update_rate(update_rate)
        arcade.set_background_color(ARENA_BACKGROUND)
        self.time_running = 0.0  # seconds
        self._exiting = False
        self.network_panel_visible = True
        self.score_overlay_visible = True
        self._nn_cache_key = None
        self._nn_layers_positions = None
        # Cache for Text objects to avoid per-frame draw_text calls
        self._text_cache = {}

    def on_close(self):
        """Notify the training lifecycle before closing the window."""
        try:
            if self.game.training_close_callback is not None:
                self.game.training_close_callback()
        finally:
            super().on_close()

    def on_key_press(self, symbol: int, modifiers: int) -> None:
        """Toggle the dashboard with N or the tester score overlay with S."""
        if symbol == arcade.key.N:
            self.network_panel_visible = not self.network_panel_visible
            width = self.game.play_width
            if self.network_panel_visible:
                width += self.game.panel_width
            self.set_size(width, self.game.height)
        elif symbol == arcade.key.S and self.game.display_score:
            self.score_overlay_visible = not self.score_overlay_visible

    def on_draw(self):
        """Draw the current arena, training status, and optional player dashboard."""
        # Clear the back buffer for this frame
        self.clear()

        # To keep the UI Neural Net panel working, do one manual un-batched
        # pass just to populate the cached state of the displayed player.
        display_player = self.game.get_display_player()
        display_zone = self.game.get_display_zone()
        if self.network_panel_visible and display_player and display_zone:
            display_player.think(display_player.look(display_zone))

        window_h = self.height

        self._draw_arena()

        # Render only the elite zone; the rest of the population remains headless.
        if display_zone is not None:
            display_zone.render_to(window_h)

        if self.game.training_update_callback is not None:
            self._draw_training_status()

        status = self.game.validation_status
        if status and status.reached:
            success_color = (40, 220, 110)
            left, right = 3, self.game.play_width - 3
            bottom, top = 3, self.height - 3
            arcade.draw_line(left, bottom, right, bottom, success_color, 4)
            arcade.draw_line(left, top, right, top, success_color, 4)
            arcade.draw_line(left, bottom, left, top, success_color, 4)
            arcade.draw_line(right, bottom, right, top, success_color, 4)
            arcade.draw_text(
                f"VALIDATION REACHED (gen {status.generation}) - "
                f"wins {status.win_rate:.0%}, shutouts {status.shutout_rate:.0%}",
                self.game.play_width // 2,
                self.height - 56,
                success_color,
                13,
                anchor_x="center",
                anchor_y="center",
                bold=True,
            )

        if self.game.num_zones == 1 and self.game.display_score and self.score_overlay_visible:
            scores = self.game.players[0].scores
            score_text = f"Player:{scores.player}  CPU:{scores.cpu}"
            arcade.draw_text(
                score_text,
                self.game.play_width // 2,
                self.height // 2,
                (*TEXT_PRIMARY, 150),
                18,
                anchor_x="center",
                anchor_y="center",
            )

        if self.network_panel_visible:
            self._draw_network_panel()

    def _draw_training_status(self) -> None:
        """Keep lifecycle transitions legible while the same window stays active."""
        game = self.game
        phase = f"Generation {game.generation + 1} - {game.training_phase}"
        arcade.draw_text(
            phase,
            game.play_width // 2,
            self.height - 20,
            TEXT_PRIMARY,
            14,
            anchor_x="center",
            anchor_y="center",
            bold=True,
        )
        if game.validation_count:
            wins, losses, ties = game.validation_record
            detail = (
                f"Scenario {game.validation_scenario}/{game.validation_count}  "
                f"Score {game.training_scores.player}-"
                f"{game.training_scores.cpu}  "
                f"W/L/T {wins}/{losses}/{ties}"
            )
        else:
            detail = (
                f"Player {game.training_scores.player}  "
                f"CPU {game.training_scores.cpu}"
            )
        arcade.draw_text(
            detail,
            game.play_width // 2,
            self.height - 42,
            TEXT_PRIMARY,
            12,
            anchor_x="center",
            anchor_y="center",
        )

    def _draw_arena(self) -> None:
        """Draw the render-only court markings behind the active play zone."""
        width = self.game.play_width
        height = self.height
        arcade.draw_lrbt_rectangle_filled(
            0, width, 0, height, ARENA_BACKGROUND
        )
        arcade.draw_lrbt_rectangle_outline(
            4, width - 4, 4, height - 4, ARENA_LINE, 2
        )
        center_x = width / 2
        arcade.draw_circle_outline(
            center_x, height / 2, min(width, height) * 0.12, ARENA_LINE, 2
        )
        # Use short dashes instead of a solid divider to match the court's center mark.
        for y in range(12, height, 24):
            arcade.draw_line(
                center_x, y, center_x, min(y + 12, height), ARENA_LINE, 2
            )

    def on_update(self, delta_time: float):
        """Advance the attached training lifecycle or standalone game."""
        if self._exiting:
            return

        game = self.game
        if game.training_update_callback is not None:
            game.training_update_callback(delta_time)
            return

        steps_per_frame = game.steps_per_frame
        step_delta = simulation_delta(game.fps, game.speed, steps_per_frame)
        game.run_steps(steps_per_frame, step_delta)
        self.time_running = game.time_running

        if game.is_finished:
            self._exiting = True
            arcade.exit()

    def _draw_network_panel(self) -> None:
        """Draw the displayed player's network and diagnostics."""
        panel_left = self.game.play_width
        panel_right = self.game.play_width + self.game.panel_width
        label_margin = 40  # more spacing so labels don't collide with nodes

        # 1. Background
        # --------------------------------------------------------------------------------------------------------------
        arcade.draw_lrbt_rectangle_filled(
            panel_left, panel_right, 0, self.height, PANEL_BACKGROUND
        )
        arcade.draw_line(panel_left, 0, panel_left, self.height, PANEL_BORDER, 2)

        # 2. Title & Legend (create Text once and reuse to avoid warning)
        #    Also draw a color swatch for the displayed player's paddle.
        # --------------------------------------------------------------------------------------------------------------
        title_y = self.height - 30
        dz = self.game.get_display_zone()
        swatch_color = getattr(dz.ai_paddle, "color", PLAYER_ACCENT) if dz else PLAYER_ACCENT
        swatch_w, swatch_h = 28, 16
        swatch_left = panel_left + 16
        swatch_right = swatch_left + swatch_w
        swatch_bottom = title_y - swatch_h / 2
        swatch_top = title_y + swatch_h / 2
        arcade.draw_lrbt_rectangle_filled(swatch_left, swatch_right, swatch_bottom, swatch_top, swatch_color)

        title_x = swatch_right + 8

        if "nn_title" not in self._text_cache:
            self._text_cache["nn_title"] = arcade.Text(
                "Player Dashboard", title_x, title_y,
                TEXT_PRIMARY, 16, bold=True
            )
            self._text_cache["legend_1"] = arcade.Text(
                "Blue: positive | Coral: negative | Thickness: magnitude",
                panel_left + 16, self.height - 60, TEXT_MUTED, 10
            )
        else:
            self._text_cache["nn_title"].x = title_x
            self._text_cache["nn_title"].y = title_y

        self._text_cache["nn_title"].draw()
        # self._text_cache["legend_1"].draw()

        architecture = self.game.get_display_architecture()
        if not architecture:
            # Robust fallback so the panel still renders even if the net isn't ready yet
            architecture = self.network_fallback_architecture

        # 3. Dynamic Spacing Logic (wider margins so text doesn't overlap diagram)
        # --------------------------------------------------------------------------------------------------------------
        cache_key = (tuple(architecture), self.height, self.game.panel_width)
        needs_rebuild = (
                self._nn_layers_positions is None
                or len(self._nn_layers_positions) != len(architecture)
                or self._nn_cache_key != cache_key
        )
        if needs_rebuild:
            self._nn_cache_key = cache_key
            margin_x = self.network_panel_margin_x
            margin_y = self.network_panel_margin_y
            usable_w = self.game.panel_width - (2 * margin_x)
            diagram_bottom = min(200, self.height / 2)
            usable_h = max(0, self.height - margin_y - diagram_bottom)
            layer_gap = usable_w / max(1, len(architecture) - 1)
            max_nodes = max(architecture)
            node_step = usable_h / (max_nodes - 1) if max_nodes > 1 else 0
            center_y = diagram_bottom + usable_h / 2

            self._nn_layers_positions = []
            for idx, nodes in enumerate(architecture):
                x = panel_left + margin_x + idx * layer_gap
                if nodes > 1:
                    ys = [
                        center_y + (j - (nodes - 1) / 2) * node_step
                        for j in range(nodes)
                    ]
                else:
                    ys = [center_y]
                self._nn_layers_positions.append([(x, y) for y in ys])

            # Rebuild static label Text objects for inputs/outputs (one-time per rebuild)
            input_labels = self.network_input_labels
            output_labels = self.network_output_labels
            self._text_cache["in_labels"] = []
            self._text_cache["out_labels"] = []
            for i, (x, y) in enumerate(self._nn_layers_positions[0]):
                if i < len(input_labels):
                    self._text_cache["in_labels"].append(
                        arcade.Text(input_labels[i], x - label_margin, y, TEXT_MUTED, 11,
                                    anchor_x="right", anchor_y="center")
                    )
            for i, (x, y) in enumerate(self._nn_layers_positions[-1]):
                if i < len(output_labels):
                    self._text_cache["out_labels"].append(
                        arcade.Text(output_labels[i], x + label_margin, y, TEXT_MUTED, 11,
                                    anchor_x="left", anchor_y="center", bold=True)
                    )

            arch_text = " → ".join(str(n) for n in architecture)
            self._text_cache["arch"] = arcade.Text(
                arch_text, panel_left + 16, diagram_bottom - 25, TEXT_MUTED, 12
            )

        layers_positions = self._nn_layers_positions
        player = self.game.get_display_player()
        net = getattr(player, "neural_net", None)
        acts = getattr(net, "last_activations", None) if net else None

        # 4. Draw Weights (Connections) — skip if net is missing or has no layers
        # --------------------------------------------------------------------------------------------------------------
        if net and getattr(net, "layers", None) and len(net.layers) > 0:
            weights = []
            max_abs_w = 1e-8
            for seq in net.layers:
                linear = seq[0]
                linear_weights = linear.weight.detach().cpu().numpy()
                weights.append(linear_weights)
                max_abs_w = max(max_abs_w, float(abs(linear_weights).max()))

            positive_color = WEIGHT_POSITIVE
            negative_color = WEIGHT_NEGATIVE
            min_weight_thickness, max_weight_thickness = 0.5, 2.0

            signals = []
            max_abs_signal = 0.0
            for layer_i, linear_weights in enumerate(weights):
                if acts is None or layer_i >= len(acts):
                    signals.append(None)
                    continue
                source_activations = acts[layer_i][0][:linear_weights.shape[1]]
                layer_signals = linear_weights[:, :len(source_activations)] * source_activations
                signals.append(layer_signals)
                if layer_signals.size:
                    max_abs_signal = max(max_abs_signal, float(np.abs(layer_signals).max()))

            for layer_i, linear_weights in enumerate(weights):
                layer_signals = signals[layer_i]
                if layer_signals is None:
                    continue
                source_nodes = layers_positions[layer_i]
                destination_nodes = layers_positions[layer_i + 1]
                for dst_j, (x2, y2) in enumerate(destination_nodes):
                    for src_i, (x1, y1) in enumerate(source_nodes):
                        if src_i >= layer_signals.shape[1]:
                            continue
                        w = float(linear_weights[dst_j, src_i])
                        t = abs(w) / max_abs_w
                        thickness = min_weight_thickness + t * (max_weight_thickness - min_weight_thickness)
                        color = positive_color if w >= 0 else negative_color
                        alpha = (
                            round(255 * abs(float(layer_signals[dst_j, src_i])) / max_abs_signal)
                            if max_abs_signal else 0
                        )
                        arcade.draw_line(x1, y1, x2, y2, (*color, alpha), thickness)

        # 5. Draw Neurons (with Activations) — always render nodes based on positions
        # --------------------------------------------------------------------------------------------------------------
        network_node_radius = self.network_node_radius
        active_out_idx = None
        if net and getattr(net, "last_output_binary", None) is not None:
            try:
                lob = net.last_output_binary
                if lob.ndim == 2 and lob.shape[0] >= 1 and lob.shape[1] == len(ACTION_LABELS):
                    active_out_idx = effective_action(*(bool(value) for value in lob[0]))
            except Exception:
                logger.opt(exception=True).error("ERROR:\n"
                                                 "Unknown error while reading `last_output_binary` of Neural Network.\n"
                                                 "setting `active_out_idx` to `None`")
                active_out_idx = None

        active_color = PLAYER_ACCENT
        inactive_color = (74, 91, 112)

        for layer_idx, nodes in enumerate(layers_positions):
            layer_act = acts[layer_idx][0] if (acts is not None and layer_idx < len(acts)) else None
            for j, (x, y) in enumerate(nodes):
                if layer_act is not None and j < len(layer_act):
                    val = float(layer_act[j])
                    intensity = int(100 + 155 * min(1.0, abs(val)))
                    node_color = (
                        (*WEIGHT_POSITIVE, intensity)
                        if val >= 0
                        else (*WEIGHT_NEGATIVE, intensity)
                    )
                else:
                    node_color = TEXT_MUTED

                if layer_idx == len(layers_positions) - 1:
                    if active_out_idx is not None and j == active_out_idx:
                        # Draw a larger circle with alpha=80, draw the smaller circle on top of that
                        arcade.draw_circle_filled(x, y, network_node_radius + 4, (*active_color[:3], 80))
                        arcade.draw_circle_filled(x, y, network_node_radius, active_color)
                        continue
                    else:
                        node_color = inactive_color

                arcade.draw_circle_filled(x, y, network_node_radius, node_color)

        # 6. Labels
        for t in self._text_cache.get("in_labels", []):
            t.draw()

        flash_on = (int(self.time_running * 5) % 2) == 0
        for i, (x, y) in enumerate(layers_positions[-1]):
            if i < len(self._text_cache.get("out_labels", [])):
                is_active = (active_out_idx == i)
                if is_active:
                    bg_col = (255, 235, 100) if flash_on else (255, 180, 60)
                    txt_col = (20, 20, 20) if flash_on else (0, 0, 0)
                    pad_w, pad_h = 60, 24
                    left = x + label_margin
                    right = left + pad_w
                    bottom = y - pad_h / 2
                    top = y + pad_h / 2
                    arcade.draw_lrbt_rectangle_filled(left, right, bottom, top, bg_col)
                    self._text_cache["out_labels"][i].color = txt_col
                else:
                    self._text_cache["out_labels"][i].color = TEXT_MUTED
                self._text_cache["out_labels"][i].draw()

        # 7. Architecture summary
        self._text_cache["arch"].draw()
        _PongWindow._draw_player_diagnostics(self, player)
        if hasattr(self.game, "time_running"):
            _PongWindow._draw_progress(self)

    def _draw_player_diagnostics(self, player) -> None:
        """Show live counters for the player visible in the adjacent court."""
        if player is None or getattr(player, "scores", None) is None:
            return
        scores = player.scores
        zone = self.game.get_display_zone()
        cpu_moves = str(zone.cpu_moves) if zone is not None and zone.ai_player is player else "n/a"
        total_moves = scores.left_moves + scores.right_moves
        lines = (
            "Displayed player",
            f"Score  AI {scores.player}  CPU {scores.cpu}     "
            f"Hits  AI {scores.player_hits}  CPU {scores.cpu_hits}",
            f"Moves  AI {total_moves} (left {scores.left_moves}  right {scores.right_moves})  CPU {cpu_moves}",
            f"Hit streak  {player.current_hit_streak} (best {scores.hit_streak})     "
            f"Win streak  {player.current_win_streak} (best {scores.winning_streak})",
        )
        for index, value in enumerate(lines):
            key = f"player_diagnostics_{index}"
            if key not in self._text_cache:
                self._text_cache[key] = arcade.Text(
                    value, self.game.play_width + 16, 146 - index * 22,
                    TEXT_PRIMARY if index == 0 else TEXT_MUTED, 11, bold=index == 0,
                )
            else:
                self._text_cache[key].text = value
            self._text_cache[key].draw()

    def _draw_progress(self) -> None:
        """Draw the current timed game's progress below the player statistics."""
        label, progress = _display_progress(self.game)
        caption = f"{label}: {progress:.0%}" if progress is not None else label
        key = "player_dashboard_progress"
        if key not in self._text_cache:
            self._text_cache[key] = arcade.Text(
                caption, self.game.play_width + 16, 31, TEXT_MUTED, 10,
            )
        else:
            self._text_cache[key].text = caption
        self._text_cache[key].draw()
        left = self.game.play_width + 16
        right = self.game.play_width + self.game.panel_width - 16
        arcade.draw_lrbt_rectangle_filled(left, right, 12, 22, PANEL_BORDER)
        if progress is not None and progress > 0:
            arcade.draw_lrbt_rectangle_filled(left, left + (right - left) * progress, 12, 22, PLAYER_ACCENT)


