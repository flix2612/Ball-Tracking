import numpy as np

from particle_filter_impl.ball import Ball


class TrueStateModel:
    GRAVITY: float = 9.81

    def __init__(self, balls: list[Ball], time_step: float):
        """
        Model which creates the true trajectories of a given array of balls.
        :param balls: Balls the model creates trajectories for
        :param time_step: Time step in which the balls move
        """

        self.time_step = time_step
        self.num_balls = len(balls)
        self.balls = balls

        self.state = np.zeros((len(balls), 4))
        for i, ball in enumerate(balls):
            self.state[i][0] = ball.launch_position[0]
            self.state[i][1] = ball.launch_position[1]
            self.state[i][2] = ball.velocity_x
            self.state[i][3] = ball.velocity_y

    def next(self) -> np.ndarray:
        """
        Moves the state of all the balls to the next one
        :return: (n x 4) array with n the number of balls
        """
        for i in range(self.num_balls):
            # Don't transition to a new state, when ball hit the ground
            if self.state[i][1] <= 0:
                continue

            self.state[i][0] += self.state[i][2] * self.time_step
            self.state[i][1] += self.state[i][3] * self.time_step - 1 / 2 * TrueStateModel.GRAVITY * self.time_step ** 2
            self.state[i][3] -= self.time_step * TrueStateModel.GRAVITY

        return self.state.copy()
