import matplotlib.cm as cm
import numpy as np
from matplotlib import pyplot as plt


class MatplotlibVisualization:
    def __init__(self):
        """
        Provide visualization for the particle filter simulations using Matplotlib.
        Plots the true trajectories, observations, and particle distributions.
        """
        self.fig, self.ax = plt.subplots()
        self.scatter_particles = self.ax.scatter([], [], s=1)
        self.scatter_observations = self.ax.scatter([], [], c="orange")
        self.scatter_best_estimates = self.ax.scatter([], [], c="red", s=5)
        self.time_text = self.ax.text(0.02, 0.95, '', transform=self.ax.transAxes)
        # self.ax.set_xlim(-5, 55)
        # self.ax.set_ylim(-5, 55)
        plt.ion()
        plt.show()

        self.first_visualization = True

    def visualize_true_trajectories(self, true_positions: np.ndarray) -> None:
        """
        Draws lines in plot for the true trajectories of the balls.
        """
        num_balls = true_positions[0].shape[0]
        for i in range(num_balls):
            self.ax.plot(true_positions[:, i, 0], true_positions[:, i, 1], linestyle='--')

    def visualize_step(self,
                       particles: np.ndarray,
                       observation: np.ndarray | None,
                       estimated_positions: np.ndarray | None,
                       time: float,
                       weights: np.ndarray | None = None) -> None:
        """
        Visualize the state of a single step.
        :param particles: states of all particles
        :param observation: ball position observations
        :param estimated_positions: ball positions estimated by the particle filter
        :param time: time, the step was generated
        :param weights: the particle weights
        """
        if observation is not None:
            self.scatter_observations.set_offsets(observation)

        self.scatter_particles.set_offsets(particles[:, :2])

        if weights is not None:
            # Normalize weights between 0 and 1 for gradient visualization
            normalized_weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-9)
            cmap = cm.get_cmap('plasma')
            colors = cmap(normalized_weights)
            self.scatter_particles.set_facecolors(colors)

        if estimated_positions is not None:
            self.scatter_best_estimates.set_offsets(estimated_positions.reshape(-1, 2))

        self.time_text.set_text(f"t = {time:.2f}s")

        if self.first_visualization:
            plt.pause(1)
        else:
            plt.pause(0.5)

        self.first_visualization = False
