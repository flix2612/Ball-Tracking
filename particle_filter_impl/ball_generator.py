from dataclasses import dataclass
from typing import List

import numpy as np

from particle_filter_impl.ball import Ball


@dataclass
class BallGenerationConfig:
    """
    Configuration class for defining the parameter ranges used for generating random balls.

    Attributes:
        x_range: Range [min, max] for the x position
        y_range: Range [min, max] for the y position
        angle_range: Range [min, max] for the angle in degrees
        speed_range: Range [min, max] for the speed
    """
    x_range: tuple[int, int]
    y_range: tuple[int, int]
    angle_range: tuple[int, int]
    speed_range: tuple[int, int]


def generate_balls(num_balls: int, config: BallGenerationConfig) -> list[Ball]:
    """
    Generate a defined number of balls.
    :param num_balls: how many balls should be generated
    :param config: configuration for the generated parameters for the balls
    :return: list of generated balls
    """
    balls = []
    for i in range(num_balls):
        x = np.random.uniform(low=config.x_range[0], high=config.y_range[1])
        y = np.random.uniform(low=config.y_range[0], high=config.y_range[1])
        angle = np.random.uniform(low=config.angle_range[0], high=config.angle_range[1])
        speed = np.random.uniform(low=config.speed_range[0], high=config.speed_range[1])
        ball = Ball((x, y), angle, speed)
        balls.append(ball)
        print(f"Ball {i}: {ball}")
    return balls
