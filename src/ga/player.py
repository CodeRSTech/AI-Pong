# src/player.py
"""
AI Player driven by a tiny neural network.
"""
import math
import uuid
from numbers import Integral

import numpy as np
from src.ga.network import NeuralNet
from src.utils.functions import squash


OBSERVATION_LABELS = (
    "Ball Dx",
    "Ball Dy",
    "Paddle x",
    "Ball Px",
    "Ball Py",
    "Ball Vx",
    "Ball Vy",
)
ACTION_LABELS = ("Left", "Stay", "Right")
FITNESS_VARIANTS = ("legacy", "score-priority")


def effective_action(move_left: bool, stay: bool, move_right: bool) -> int:
    """Return the index of the effective action in ACTION_LABELS."""
    if stay or move_left == move_right:
        return 1
    return 0 if move_left else 2


class IndividualPlayer:
    """
    Class for an Individual (AI) in the Population.
    """

    def __init__(self):
        self.uid = None
        self.origin = "initial"
        self.source_uid = None
        self.parent_1_uid = None
        self.parent_2_uid = None
        self.crossover_cut_points = None
        self.age = 0
        self.current_hit_streak = 0
        self.max_hit_streak = 0
        self.current_win_streak = 0
        self.max_win_streak = 0
        self.fit_scores = None
        self.scores = None
        self.neural_net = None
        
        self.create_neural_net()
        self.reset_defaults()

    def create_neural_net(self):
        self.neural_net = NeuralNet()
        self.neural_net.add_layer(7, 10, activation='tanh')  # coarse intercept features
        self.neural_net.add_layer(10, 8, activation='relu')  # fine adjustment / gating
        self.neural_net.add_layer(8, 3, activation='binary')  # Left / Stay / Right decisions

    @staticmethod
    def look(zone) -> np.ndarray:
        inputs = np.empty(7)
        IndividualPlayer.look_into(zone, inputs)
        return inputs

    @staticmethod
    def look_into(zone, inputs: np.ndarray) -> None:
        """Fill a reusable seven-value observation buffer."""
        ball = zone.ball
        ai_paddle = zone.ai_paddle

        ball_distance_x = ball.pos_x - ai_paddle.pos_x
        ball_distance_y = ball.pos_y - ai_paddle.pos_y

        ball_speed = math.hypot(ball.speed.x, ball.speed.y)

        zone_width = zone.WIDTH
        zone_height = zone.HEIGHT

        # Normalize inputs relative to zone dimensions
        inputs[0] = ball_distance_x / zone_width
        inputs[1] = ball_distance_y / zone_height
        inputs[2] = (ai_paddle.pos_x * 2.0 - zone_width) / zone_width
        inputs[3] = (ball.pos_x * 2.0 - zone_width) / zone_width
        inputs[4] = (ball.pos_y * 2.0 - zone_height) / zone_height
        inputs[5] = ball.speed.x / ball_speed
        inputs[6] = ball.speed.y / ball_speed

    def think(self, inputs_list) -> np.ndarray:
        """
        Feed-forward decision using the neural network.
        """
        outputs = self.neural_net.predict(inputs_list)
        return outputs

    def apply_move(self, zone, move_left: bool, stay: bool, move_right: bool) -> bool:
        """
        Perform a move based on directly supplied boolean actions from the Batch Brain.
        """
        player_paddle = zone.ai_paddle
        speed = zone.speed

        action = effective_action(move_left, stay, move_right)
        if action == 1:
            return not (stay or (move_left and move_right))

        move_distance = max(2.0, float(speed))
        half = player_paddle.width / 2.0
        min_x = half
        max_x = zone.WIDTH - half

        intended_dir = 0
        if action == 0:
            intended_dir = -1
        elif action == 2:
            intended_dir = 1

        if intended_dir == -1:
            new_pos = max(min_x, player_paddle.pos_x - move_distance)
            if new_pos == player_paddle.pos_x:
                # No movement occurred
                pass
            else:
                player_paddle.pos_x = new_pos
                self.scores['Left Moves'] += 1

        elif intended_dir == 1:
            new_pos = min(max_x, player_paddle.pos_x + move_distance)
            if new_pos == player_paddle.pos_x:
                # No movement occurred
                pass
            else:
                player_paddle.pos_x = new_pos
                self.scores['Right Moves'] += 1
        return True

    def add_hit_to_streak(self) -> None:
        """Update the streak counter."""
        self.current_hit_streak += 1
        self.scores['Hit Streak'] = max(self.max_hit_streak, self.current_hit_streak)

    # NEW! Winning streak. Counts the number of consecutive wins.
    def add_win_to_streak(self) -> None:
        """Update the streak counter."""
        self.current_win_streak += 1
        self.scores['Winning Streak'] = max(self.max_win_streak, self.current_win_streak)

    def calculate_fitness(self, variant: str = "legacy") -> float:
        """Calculate fitness using the requested variant.

        Args:
            variant: ``legacy`` (default) or experimental ``score-priority``.

        Returns:
            Numeric fitness, also stored with its decomposition on the player.

        Raises:
            ValueError: If the variant or score-priority inputs are invalid.
        """
        if variant not in FITNESS_VARIANTS:
            raise ValueError(f"Unknown fitness variant {variant!r}; choose from {FITNESS_VARIANTS}.")
        self.fitness_variant = variant
        if variant == "legacy":
            return self._calculate_legacy_fitness()
        return self._calculate_score_priority_fitness()

    def _calculate_legacy_fitness(self) -> float:
        """Retain the original weighted, score-ratio-multiplied fitness."""
        score = self.scores
        player_score, cpu_score = score["Player"], score["CPU"]
        left, right = score["Left Moves"], score["Right Moves"]
        moves = left + right
        moves_ratio = min(left, right) / max(left, right) if left > 0 and right > 0 else 0.0
        hits = score["Player Hits"]
        score_ratio = player_score / (cpu_score + 1)
        ratio_multiplier = (score_ratio + 1) ** 2
        victory_multiplier = 1.0 + player_score / 100.0 if player_score > 1 and cpu_score == 0 else 1.0
        gap_score = (player_score - cpu_score) * 17
        move_bonus = squash(moves, 1000) * 2 ** (2 * moves_ratio)
        hits_score = hits * (hits / (score["CPU Hits"] + 1)) * 2
        hit_streak_score = score["Hit Streak"] * 2.5
        win_streak_score = squash(score["Winning Streak"], 5)
        subtotal = gap_score + move_bonus + hits_score + hit_streak_score + win_streak_score
        fitness = subtotal * ratio_multiplier * victory_multiplier
        self.scores["fitness"] = fitness
        self.fit_scores = {
            "Gap": gap_score, "Move-bonus": move_bonus, "Hits": hits_score,
            "Hits-streak": hit_streak_score, "Winning-streak": win_streak_score,
            "Score Ratio": score_ratio, "Total Moves": moves, "Move Ratio": moves_ratio,
            "Fitness": int(fitness),
        }
        self.fitness_decomposition = {
            "gap_score": gap_score, "move_bonus": move_bonus, "hits_score": hits_score,
            "hits_streak_score": hit_streak_score, "winning_streak_score": win_streak_score,
            "pre_multiplier_sum": subtotal, "score_ratio_multiplier": ratio_multiplier,
            "victory_bonus_multiplier": victory_multiplier, "fitness": fitness,
            "move_bonus_share": move_bonus / max(abs(subtotal), 1e-9),
            "had_negative_pre_multiplier": subtotal < 0,
        }
        return fitness

    def _calculate_score_priority_fitness(self) -> float:
        """Rank gap, CPU points, then bounded returns and CPU-calibrated movement."""
        score = self.scores
        count_keys = ("Player", "CPU", "Left Moves", "Right Moves", "Player Hits", "CPU Hits",
                      "Hit Streak", "Winning Streak")
        for key in count_keys:
            if (isinstance(score[key], bool) or not isinstance(score[key], Integral)
                    or not 0 <= score[key] <= 2**31 - 1):
                raise ValueError(f"{key} must be a nonnegative integer no greater than 2**31 - 1.")
        score = {key: int(score[key]) for key in count_keys}
        if (not math.isfinite(self.movement_baseline_rate) or not 0 <= self.movement_baseline_rate <= 1
                or isinstance(self.movement_physical_steps, bool)
                or not isinstance(self.movement_physical_steps, Integral)
                or not 0 <= self.movement_physical_steps <= 2**31 - 1):
            raise ValueError("Movement calibration requires a rate in [0, 1] and a valid nonnegative step count.")
        player_score, cpu_score = score["Player"], score["CPU"]
        gap = player_score - cpu_score
        moves = score["Left Moves"] + score["Right Moves"]
        hits = score["Player Hits"]
        streak = score["Hit Streak"]
        expected_moves = self.movement_baseline_rate * self.movement_physical_steps
        movement = min(1.0, moves / expected_moves) if expected_moves > 0 else 0.0
        returns = hits / (hits + cpu_score + 1)
        consistency = streak / (streak + 1)

        # The entire lower-priority budget fits strictly between adjacent CPU scores.
        cpu_preference = 0.5 / (cpu_score + 1)
        tie_budget = 0.25 / ((cpu_score + 1) * (cpu_score + 2))
        if math.ulp(gap + cpu_preference) >= tie_budget:
            raise ValueError("Score counts exceed the numeric range supported by fitness ranking.")
        hits_score = tie_budget * 0.7 * returns
        streak_score = tie_budget * 0.2 * consistency
        move_bonus = tie_budget * 0.1 * movement
        fitness = gap + cpu_preference + hits_score + streak_score + move_bonus
        self.scores["fitness"] = fitness
        self.fit_scores = {
            "Score Ratio": player_score / (cpu_score + 1),
            "Total Moves": moves,
            "Move Ratio": min(score["Left Moves"], score["Right Moves"]) /
            max(score["Left Moves"], score["Right Moves"], 1),
        }
        self.fitness_decomposition = {
            "gap_score": gap,
            "cpu_preference": cpu_preference,
            "tie_budget": tie_budget,
            "hits_score": hits_score,
            "hits_streak_score": streak_score,
            "move_bonus": move_bonus,
            "movement_baseline_rate": self.movement_baseline_rate,
            "movement_expected_moves": expected_moves,
            "fitness": fitness,
        }
        return fitness

    def increase_age(self) -> int:
        """Increase age by one."""
        self.age += 1
        return self.age

    # NEW! Separate method for retrieving fitness value.
    def get_fitness(self) -> float:
        """Get the fitness."""
        return self.scores['fitness']

    def get_scores(self) -> str:
        """Describe the actual fitness components and raw match results."""
        parts = self.fitness_decomposition
        if parts is None:
            raise RuntimeError("Calculate fitness before displaying its breakdown.")
        if self.fitness_variant == "legacy":
            return (
                f"Fitness: {parts['fitness']:.8f}\n"
                f"Scores -> Player: {self.scores['Player']}, CPU: {self.scores['CPU']}\n"
                f"Fitness math: ({parts['gap_score']:.8f} <gap> + "
                f"{parts['move_bonus']:.8f} <movement> + {parts['hits_score']:.8f} <hits> + "
                f"{parts['hits_streak_score']:.8f} <hit streak> + "
                f"{parts['winning_streak_score']:.8f} <winning streak>) * "
                f"{parts['score_ratio_multiplier']:.8f} <score ratio> * "
                f"{parts['victory_bonus_multiplier']:.8f} <victory>\n"
            )
        return (
            f"Fitness: {parts['fitness']:.8f}\n"
            f"Scores -> Player: {self.scores['Player']}, CPU: {self.scores['CPU']}\n"
            f"Fitness math: {parts['gap_score']} <gap> + "
            f"{parts['cpu_preference']:.8f} <CPU preference> + "
            f"{parts['hits_score']:.8f} <returns> + "
            f"{parts['hits_streak_score']:.8f} <hit streak> + "
            f"{parts['move_bonus']:.8f} <movement>\n"
            f"Moves: {self.fit_scores['Total Moves']}, "
            f"CPU reference: {parts['movement_expected_moves']:.2f}\n"
        )

    def reset_hit_streak(self) -> None:
        """Reset the streak counter."""
        self.max_hit_streak = max(self.max_hit_streak, self.current_hit_streak)
        self.current_hit_streak = 0

    # Winning streak. Counts the number of consecutive wins.
    def reset_winning_streak(self) -> None:
        """Reset the streak counter."""
        self.max_win_streak = max(self.max_win_streak, self.current_win_streak)
        self.current_win_streak = 0

    def reset_scores(self) -> None:
        """
        Specifically, reset game-play stats without wiping UID or Age.
        """
        self.current_hit_streak = 0
        self.max_hit_streak = 0
        self.current_win_streak = 0
        self.max_win_streak = 0
        self.scores = {
            'Player': 0,
            'CPU': 0,
            'Left Moves': 0,
            'Right Moves': 0,
            'Player Hits': 0,
            'CPU Hits': 0,
            'Hit Streak': 0,
            'Winning Streak': 0,
            'fitness': 0,
        }
        self.fit_scores = None
        self.fitness_decomposition = None
        self.fitness_variant = None
        self.movement_baseline_rate = 0.0
        self.movement_physical_steps = 0

    def reset_defaults(self) -> None:
        """
        Reset stats and assign new UID for brand-new offspring/pupils.
        """
        self.uid = uuid.uuid4()
        self.age = 0
        self.reset_scores()  # Call the new helper here

    def __str__(self) -> str:
        """Readable identity."""
        return 'Player = {0}; fitness = {1}'.format(self.uid, self.scores['fitness'])

    def __repr__(self):
        return 'Player = {0}; fitness = {1}'.format(self.uid, self.scores['fitness'])