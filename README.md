# Reasoning and Decision Making under Uncertainty - Portfolio 2

**by Felix Bauer (10001087) and Julian Sehne (5120051)**

This repository contains our implementation of the second Portfolio assignment.
To run the code, execute [main.py](main.py), or launch one of the predefined scenarios described in the test scenarios
section below.

## Task

Realize an implementation of the Particle Filter in a programming language of your choice for a
simulation of the ball-throwing example from the lecture slides. The task of your Particle Filter is
to estimate the positions and velocity vectors of n ≥ 1 balls flying simultaneously only from the
observed erroneous positions over time.

## Our approach

### Ball and Particle State

Each particle in our filter represents the state of a single ball. The state is a 4-dimensional vector containing:

- `state[0]`: x-position of the ball/particle
- `state[1]`: y-position of the ball/particle
- `state[2]`: x-velocity of the ball/particle
- `state[3]`: y-velocity of the ball/particle

The same structure is used for both, the simulated balls and their corresponding particles.

### Observation model

Observations of the trajectories of the balls are generated using the sensor implemented
in [Sensor Model](particle_filter_impl/sensor_model.py).
This sensor retrieves the true ball positions at each timestep from the
[True State Model](particle_filter_impl/true_state_model.py) and adds normally distributed noise to simulate sensor
inaccuracy.
For each step it returns the observations as a list of the positions in following format:

- `observation[n][0]`: observed x-position of the n-th ball
- `observation[n][1]`: observed y-position of then n-th ball

### Transition model

Each particle is transitioned according to the physics of a thrown ball,
with added noise to prevent particle degeneration and to allow for recovery from inaccurate initial estimates:

- x-position-update: $ x_{t+1} = x_t + \Delta t \cdot [y_{t} > 0] + noise$
- y-position-update: $ y_{t+1} = y_t + (v_{x,t} \cdot \Delta t - 0.5 \cdot g^2)  \cdot [y_{t} > 0] + noise$
- x-velocity-update: $ v_{x,t+1} = v_{x,t} $
- y-velocity-update: $ v_{x,t+1} = v_{x,t} - g \cdot \Delta t \cdot [y_{t} > 0] $

### Particle evaluation

The main challenge of this portfolio is to find a way to track not one but multiple balls at the same time.
Our solution for this challenge is the following:

- Every particle represents one state
- At evaluation time of the particles, we calculate the likelihood of each ball observation for every particle,
  resulting in an (n, m) likelihood matrix
    - n: Number of particles
    - m: Number of observations
- Each cell represents the likelihood of the observation given the rows particle

Based on this likelihood matrix, the particle weights are recalculated in the following way:

1. Normalize the likelihoods of each observation (columns), so that each ball gets the same amount of importance in
2. Sum the likelihoods over the rows
3. Normalize the summed likelihoods to obtain the new weights

## Test Scenarios

The following scenarios can be executed using `python -m` (otherwise it throws an import error):

For that navigate into the project folder and execute for example:
`python -m particle_filter_impl.scenarios.different_starting_positions`

- [Different starting positions](particle_filter_impl/scenarios/different_starting_positions.py)
- [Similar starting positions](particle_filter_impl/scenarios/similar_starting_positions.py)
- [Crossing trajectories](particle_filter_impl/scenarios/crossing_trajectories.py)
- [Different directions](particle_filter_impl/scenarios/different_directions.py)
- [Different angles](particle_filter_impl/scenarios/different_angles.py)
- [Many, many balls](particle_filter_impl/scenarios/many_balls.py)

Within these scenarios those parameter-variations are interesting to have a look at:

- More/less particles
- Smaller/larger variance in noise and evaluation
- Missing observation steps and gaps
- Very noisy observations
- Smaller/larger variance in particle initialization
- Use of first observation as initial distribution mean