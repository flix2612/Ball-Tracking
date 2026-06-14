import os

os.environ["OMP_NUM_THREADS"] = "1"
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.stats import multivariate_normal
from sklearn.mixture import GaussianMixture


@dataclass
class ParticleFilterConfig:
    observation_area_x: int
    observation_area_y: int
    num_balls: int
    num_particles: int
    time_step: float
    cov_evaluation: np.ndarray
    cov_transition_noise: np.ndarray
    proposal_x: Callable[[], np.ndarray]
    proposal_y: Callable[[], np.ndarray]
    proposal_velocity_x: Callable[[], np.ndarray]
    proposal_velocity_y: Callable[[], np.ndarray]
    use_first_observation: bool = False


class ParticleFilter:
    GRAVITY: float = 9.81

    def __init__(self, config: ParticleFilterConfig):
        self.config: ParticleFilterConfig = config

        self.particles = None
        self.weights = None

        # Step 1: Create particle set S_0 for initial density p(q_0)
        self._initialize_particles()
        self._initialize_weights()

        self.is_first_observation = config.use_first_observation

    def step(self, observation):
        """
        resample, propagate and update weights according to observation
        if observation is None, skip resampling and noise
        redistribute particle positions on first observation
        :param observation: Observation from the sensor, np.ndarray[balls][positions], positions as x and y
        :return: updated particles, weights, estimated positions
        """
        if self.is_first_observation:
            self._handle_first_observation(observation)
            self.is_first_observation = False
        else:
            if observation is not None:
                self._resample_particles()
            self._propagate_particles(apply_noise=observation is not None)
            self._update_weights(observation)
        return self.particles, self.weights, self._get_estimated_positions()

    def _handle_first_observation(self, observation):
        """
        spread particle positions evenly across all balls from observation
        :param observation: Observation from the sensor, np.ndarray[balls][positions], positions as x and y
        :return: updated particles, weights, estimated positions
        """
        if observation is not None:
            self._set_multiple_particle_positions(observation)
            self._apply_noise_on_particles()

        return self.particles, self.weights, self._get_estimated_positions()

    def _resample_particles(self):
        """
        Sample particles multinomial according to weights.
        """
        cumulative_ranges = np.cumsum(self.weights)
        cumulative_ranges[-1] = 1  # weights should sum to one, avoiding rounding errors
        random_numbers = np.random.uniform(size=self.config.num_particles)  # random values from 0 to 1
        indices = np.searchsorted(cumulative_ranges, random_numbers)  # finds index for random value
        self.particles = self.particles[indices]

    def _propagate_particles(self, apply_noise: bool = True):
        """
        applies transition model to particles which is the physics of the ball here and optionally noise
        :param apply_noise: whether to apply noise on particles, default: True
        """
        active = (self.particles[:, 1] > 0).astype(float)  # If y < 0 ball hits the floor and propagation should stop
        dt = self.config.time_step
        self.particles[:, 0] += self.particles[:, 2] * dt * active
        self.particles[:, 1] += (self.particles[:, 3] * dt - 0.5 * self.GRAVITY * dt ** 2) * active
        self.particles[:, 3] += (-self.GRAVITY * dt) * active
        if apply_noise:
            self._apply_noise_on_particles()
        self.particles[:, 1] = np.maximum(0, self.particles[:,
                                             1])  # While not the true trajectory, set y to 0 if propagated or noise is lower

    def _update_weights(self, observation):
        """
        sets particle weights according to observation or resets the weights if observation is None
        Scores each particle for each obseravtion. Normalizes and sums the weights for each ball giving each ball the same weights for the particles
        :param observation: Observation from the sensor, np.ndarray[balls][positions], positions as x and y
        """
        if observation is not None:
            likelihoods = np.zeros((self.particles.shape[0], observation.shape[0]))

            # Score each particle for each observation
            for i, p in enumerate(self.particles):
                for j, o in enumerate(observation):
                    likelihoods[i, j] = multivariate_normal(p[:2], self.config.cov_evaluation).pdf(o)

            # Normalize to [0,1] for each ball
            col_sums = np.sum(likelihoods, axis=0) + 1e-30  # Add small number to prevent division by 0
            normalised_likelihoods = likelihoods / col_sums

            # Combine ball weights -> instead of sampling for each ball, let each ball influence weights equally
            weights = np.sum(normalised_likelihoods, axis=1)

            # Normalize to [0,1]
            self.weights = weights / (np.sum(weights) + 1e-30)

    def _get_estimated_positions(self):
        """
        get estimated positions from particles for each ball using Gaussian mixture model
        :return: means of gaussian clouds for each ball as np.ndarray[balls, positions] positions as x and y
        """
        # find a combination of gaussian clouds that suits particles and balls
        gmm = GaussianMixture(n_components=self.config.num_balls)
        gmm.fit(self.particles[:, :2])
        return gmm.means_

    def _initialize_particles(self):
        """
        set particles to provided values from config
        """
        self.particles = np.zeros((self.config.num_particles, 4))

        self.particles[:, 0] = self.config.proposal_x()
        self.particles[:, 1] = self.config.proposal_y()
        self.particles[:, 2] = self.config.proposal_velocity_x()
        self.particles[:, 3] = self.config.proposal_velocity_y()

    def _initialize_weights(self):
        """
        set weights equal and normalized for all particles
        """
        self.weights = np.ones((self.config.num_particles, 1)) / self.config.num_particles

    def _apply_noise_on_particles(self):
        """
        apply normal distributed noise to particles with covariance from config
        """
        self.particles += np.random.multivariate_normal(mean=np.zeros(4),
                                                        cov=self.config.cov_transition_noise,
                                                        size=self.config.num_particles)

    def _set_multiple_particle_positions(self, positions):
        """
        set the x and y position of particles evenly for each position
        :param positions: np.ndarray[balls][positions], positions as x and y
        """
        balls = positions.shape[0]
        particles_per_ball = int(self.particles.shape[0] / balls)

        for i in range(0, balls):
            self.particles[i * particles_per_ball:(i + 1) * particles_per_ball, 0] = positions[i][0]
            self.particles[i * particles_per_ball:(i + 1) * particles_per_ball, 1] = positions[i][1]

    def get_particle_means(self):
        return np.mean(self.particles, axis=0)

    def _get_effective_sample_size(self):
        return 1 / np.sum(self.weights ** 2)

    def _get_position(self):
        return np.average(self.particles, axis=0, weights=self.weights.ravel())
