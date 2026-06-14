import numpy as np

from particle_filter_impl import Ball, ParticleFilterConfig, ParticleFilter, SensorModel, Simulation, TrueStateModel, \
    define_seed, generate_balls, BallGenerationConfig

if __name__ == "__main__":
    define_seed(manual_seed=27445441)

    # Simulation Parameters
    observation_area = 50
    time_step = 0.05
    end_time = 8

    random_balls = generate_balls(10, BallGenerationConfig(x_range=(10, 40), y_range=(10, 40), angle_range=(0, 360),
                                                           speed_range=(5, 20)))
    balls = [
        Ball((25, 20), 200, 15),
        Ball((0, 30), 45, 15),
        Ball((0, 20), 45, 15),
    ] if len(random_balls) == 0 else random_balls

    true_state_model = TrueStateModel(balls, time_step)
    sensor_model = SensorModel(balls=balls,
                               time_step=time_step,
                               noise_mean=0,
                               noise_scale=0.5,
                               first_observation_error=None,
                               skip_steps=0,
                               gaps=[(1, 2)])

    # Particle Filter Parameters
    num_particles = 3000
    config = ParticleFilterConfig(
        observation_area_x=observation_area,
        observation_area_y=observation_area,
        num_balls=len(balls),
        num_particles=num_particles,
        time_step=time_step,
        cov_evaluation=np.identity(2) * 2,
        cov_transition_noise=np.identity(4) * np.array([0.1, 0.1, 1, 1]),
        proposal_x=lambda: np.random.uniform(low=-2, high=observation_area + 2, size=num_particles),
        proposal_y=lambda: np.random.uniform(low=-2, high=observation_area + 2, size=num_particles),
        proposal_velocity_x=lambda: np.random.uniform(low=-25, high=25, size=num_particles),
        proposal_velocity_y=lambda: np.random.uniform(low=-25, high=25, size=num_particles),
        use_first_observation=True
        # use this here for performance reasons to be able to get results with less particles
    )
    particle_filter = ParticleFilter(config)

    # All combined in Simulation
    simulation = Simulation(true_state_model=true_state_model,
                            sensor_model=sensor_model,
                            particle_filter=particle_filter,
                            end_time=end_time)
    simulation.run()
