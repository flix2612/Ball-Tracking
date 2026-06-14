import numpy as np

from particle_filter_impl.ball import Ball
from particle_filter_impl.true_state_model import TrueStateModel


class SensorModel:
    def __init__(self, balls: list[Ball],
                 time_step: float,
                 noise_mean: float,
                 noise_scale: float,
                 first_observation_error: int | None = None,
                 gaps: list[tuple[float, float]] = None,
                 skip_steps: int = 0):
        """
        Sensor providing noisy observations with outages and gaps.
        :param balls: Balls the sensor should observe
        :param time_step: Time step in which the balls move
        :param noise_mean: Mean of the noise added to the true position of the balls
        :param noise_scale: Standard deviation of the noise added to the true positions of the balls
        :param first_observation_error: first observation values will be returned as + or - this value
        :param gaps: Timespans in which no observations are taken
        :param skip_steps: Number of time-steps in between 2 observations (skips skip_steps observations)
        """
        self.time_step = time_step
        self.time = 0
        self.num_balls = len(balls)
        self.true_state_model: TrueStateModel = TrueStateModel(balls, time_step)
        self.noise_mean: float = noise_mean
        self.noise_scale: float = noise_scale
        self.first_observation_error: int = first_observation_error
        self.gap_iterator = iter(gaps if gaps is not None else [])
        self.gap_start, self.gap_end = self.next_gap()
        self.skip_steps = skip_steps + 1
        self.num_steps = 0

        print("\nInitial ball states:")
        print("--------------------")
        for i, state in enumerate(self.true_state_model.state):
            print(f"Ball {i}: x={state[0]:.2f}, y={state[1]:.2f}, vx={state[2]:.2f}, vy={state[3]:.2f}")

    def next(self) -> np.ndarray | None:
        """
        Advances the sensor model by one time step and returns noisy observations of the balls' positions.

        :returns: Noisy observed positions of the balls (shape: num_balls x 2), or None if the observation
            is skipped due to a gap or skip step.
        """
        self.num_steps += 1
        self.time += self.time_step

        noise = np.random.normal(loc=self.noise_mean, scale=self.noise_scale, size=(self.num_balls, 2))
        if self.first_observation_error is not None and self.num_steps == 1:
            noise = np.sign(noise) * self.first_observation_error
        state = self.true_state_model.next()[:, :2] + noise

        np.random.shuffle(state)  # Randomize the order of observations for each step

        # Return no observation if this observation step is skipped
        if self.skip_steps is not None and self.num_steps % self.skip_steps != 0:
            return None

        # Return no observation if time-step is in between a gap
        if self.gap_start is not None and self.gap_end is not None:
            if self.gap_start < self.time < self.gap_end:
                return None
            elif self.time > self.gap_end:
                self.gap_start, self.gap_end = self.next_gap()

        return state

    def next_gap(self) -> tuple[float | None, float | None]:
        """
        Iterates through the defined gaps
        :return: Start and end time tuple of the gap or None if no more gaps left
        """
        gap_start, gap_end = None, None
        try:
            gap_start, gap_end = next(self.gap_iterator)
        finally:
            return gap_start, gap_end
