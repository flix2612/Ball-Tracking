import numpy as np


class Ball:
    def __init__(self, launch_position: tuple[float, float], launch_angle: float, launch_speed: float):
        """
        Wrapper class for the properties of a simulated ball.
        :param launch_position: x and y coordinates of the ball's starting position
        :param launch_angle: angle (in degrees) at which the ball is thrown
        :param launch_speed: speed at which the ball is thrown
        """
        self.launch_position = launch_position
        self.launch_angle = launch_angle

        launch_angle_rad = np.radians(launch_angle)
        self.velocity_x = launch_speed * np.cos(launch_angle_rad)
        self.velocity_y = launch_speed * np.sin(launch_angle_rad)
