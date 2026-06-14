import numpy as np

def define_seed(manual_seed=None):
    """
    prints the seed used for np.random
    :param manual_seed: provide custom seed for testing
    :return: returns the active seed
    """
    random_seed = int(np.random.randint(0,1e8))
    active_seed = random_seed if manual_seed is None else manual_seed
    np.random.seed(active_seed)
    print(f"random seed: {random_seed}" if manual_seed is None else f"manual seed: {manual_seed}")
    return active_seed