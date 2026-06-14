import numpy as np

from particle_filter_impl import define_seed, Ball, TrueStateModel, SensorModel, \
    ParticleFilterConfig, ParticleFilter, Simulation

if __name__ == "__main__":
    define_seed(manual_seed=13117236)

    # Simulation Parameters
    observation_area = 50
    time_step = 0.05
    end_time = 8

    balls = [
        Ball((25, 25), 169, 20),
        Ball((25, 25), 70, 10),
        Ball((25, 25), 45, 15),
    ]

    true_state_model = (TrueStateModel(balls, time_step))
    sensor_model = SensorModel(balls=balls,
                               time_step=time_step,
                               noise_mean=0,
                               noise_scale=0.5,
                               first_observation_error=None,
                               skip_steps=0,
                               gaps=[(1, 2.5)])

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
        proposal_velocity_x=lambda: np.random.uniform(low=-25, high=25,
                                                      size=num_particles),
        proposal_velocity_y=lambda: np.random.uniform(low=-25, high=25,
                                                      size=num_particles),
        use_first_observation=False
    )
    particle_filter = ParticleFilter(config)

    # All combined in Simulation
    simulation = Simulation(true_state_model=true_state_model,
                            sensor_model=sensor_model,
                            particle_filter=particle_filter,
                            end_time=end_time)
    simulation.run()
