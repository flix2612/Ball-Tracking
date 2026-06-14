import numpy as np

from particle_filter_impl.particle_filter import ParticleFilter
from particle_filter_impl.sensor_model import SensorModel
from particle_filter_impl.simulation_visualization import MatplotlibVisualization
from particle_filter_impl.true_state_model import TrueStateModel


class Simulation:
    def __init__(self,
                 true_state_model: TrueStateModel,
                 sensor_model: SensorModel,
                 particle_filter: ParticleFilter,
                 end_time: float):
        """
        Simulates and visualizes the true trajectories, observations, particles and their estimates of n balls.

        :param true_state_model: The model used to generate the true trajectories of the balls.
        :param sensor_model: The model used to simulate the sensor observations of the balls.
        :param end_time: The time at which the simulation stops.
        """
        self.true_state_model = true_state_model
        self.sensor_model = sensor_model
        self.particle_filter = particle_filter
        self.end_time = end_time
        self.visualization = MatplotlibVisualization()

    def run(self):
        """
        Runs the simulation and visualizes it.
        """

        # Collect all true positions of the balls to draw the true trajectories
        true_positions = []
        for _ in np.arange(0, self.end_time, self.particle_filter.config.time_step):
            true_positions.append(self.true_state_model.next())
        true_positions = np.array(true_positions)
        self.visualization.visualize_true_trajectories(true_positions)

        # Visualize the initial particles
        self.visualization.visualize_step(self.particle_filter.particles,
                                          None,
                                          None,
                                          self.sensor_model.time)

        # Run the simulation of the balls with observations and particles
        estimated_positions = []
        for t in np.arange(0, self.end_time, self.particle_filter.config.time_step):
            # Printing for experimenting with one ball
            if len(self.true_state_model.balls) == 1:
                self.print_model_error(self.particle_filter.get_particle_means(), t)
            observation = self.sensor_model.next()
            particles, _, estimates = self.particle_filter.step(observation)
            estimated_positions.append(estimates)
            self.visualization.visualize_step(particles,
                                              observation,
                                              np.array(estimated_positions),
                                              self.sensor_model.time,
                                              self.particle_filter.weights)

    def print_model_error(self, particle_avg, t):
        """
        Compares the true velocity state with the true model state for a single ball
        :param particle_avg: particle avg for all states (position x, y and velocity x, y)
        :param t: current timestep in the simulation
        """
        vy_estimate = (particle_avg[1] - self.true_state_model.balls[0].launch_position[
            1] + 0.5 * self.particle_filter.GRAVITY * t ** 2) / t
        if t == 0:
            vy_estimate = particle_avg[3]
        error_vx, error_vy = self.true_state_model.balls[0].velocity_x - particle_avg[2], self.true_state_model.balls[
            0].velocity_y - vy_estimate
        print(
            f"\ntrue   vx: {self.true_state_model.balls[0].velocity_x:.3f},\t vy: {self.true_state_model.balls[0].velocity_y:.3f}")
        print(f"model  vx: {particle_avg[2]:.3f},\t vy: {vy_estimate:.3f}")
        print(f"error: vx: {float(error_vx):.3f},\t vy: {float(error_vy):.3f}")
