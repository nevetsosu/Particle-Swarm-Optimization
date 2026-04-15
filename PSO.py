import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# FITNESS FUNCTIONS
def rastrigin(X):
    """
    X: numpy.array of particles 
    """
    return 20 + np.sum(
        X**2 - 10 * np.cos(2 * np.pi * X),
        axis=1
    )

def noise(X, noise_std: float, rng=None):
    """
    X: numpy.array of particles 
    noise_std: How noisy it should be starting from 0.0 (Typically [0.0, 1.0])
    rng: An rng map, typically instanciated with numpy.random.default_rng()
    """
    if rng is None:
        rng = np.random.default_rng()
    noise = rng.normal(0,noise_std, size=X.shape[0])

    return noise

# STOP CONDITIONS
def fixed_iterations(pso, iterations, particle_history=None, stats_history=None):
    """
    pso: PSO Object
    iterations: Number of iterations to run the simulation
    particle_history: An array of particle grid data from PSO.X
    stats_history: A Dictionary of shape:
    {
        gBest: Array of particles,
        gBestSCore: Array of numbers
    }
    """
    for i in range(iterations):
        pso.next()

        if particle_history:
            particle_history.append(pso.X)
        if stats_history:
            stats_history["gBest"].append(pso.gBest)
            stats_history["gBestScore"].append(pso.gBest_score)

def best_stagnation(pso, stop_iterations, particle_history=None, stats_history=None):
    """
    pso: PSO Object
    iterations: Number of iterations to run the simulation
    particle_history: An array of particle grid data from PSO.X
    stats_history: A Dictionary of shape:
    {
        gBest: Array of particles,
        gBestSCore: Array of numbers
    }
    """
    stagnant_steps = 0
    gBest_idx = pso.gBest_idx

    while (stagnant_steps < stop_iterations):
        pso.next()

        if gBest_idx == pso.gBest_idx:
            stagnant_steps += 1
        else:
            stagnant_steps = 0
        gBest_idx = pso.gBest_idx

        if particle_history:
            particle_history.append(pso.X)
        if stats_history:
            stats_history["gBest"].append(pso.gBest)
            stats_history["gBestScore"].append(pso.gBest_score)

# PSO CLASS
class PSO():
    def __init__(self, swarm_size: int, v_max, dim: int, bounds: tuple, objective_function, W: float = 1, C1: float = 2, C2: float = 2):
        """
        swarm_size: positive integer representing the swarm size
        v_max: A numpy.array the same shape as a single particle representing the max velocity.
        dim: positive integer representing number of dimensions of a single particle
        bounds: A 2-Tuple represented by: (LOW, HIGH). Both LOW and HIGH are d length numpy.arrays where d is the number of dimensions. 
        objective_function: A function that takes a numpy.array of particles and calculates the objective score of each.
                            Returns an array of the same size, where particles instead map to objective scores.
        W: inertia weight (Typically [0.0, 1.0])
        C1: The cognitive weight (Typically 2)
        C2: The social weight (Typically 2)
        """
        self.step = 0
        self.swarm_size = swarm_size
        self.dim = dim
        self.v_max = v_max
        self.func = objective_function
        self.w = W
        self.c1 = C1
        self.c2 = C2
        self.low, self.high = bounds

        # initialize particles
        if bounds != ():
            self.X = np.random.uniform(low=self.low, high=self.high, size=(swarm_size, dim))
        else:
            self.X = np.random.uniform(size=(swarm_size, dim))

        # initialize velocities
        self.V = np.random.uniform(-v_max, v_max, size=(swarm_size, dim))

        # Update Personal
        self.pBests = self.X.copy()
        self.pBest_scores = self.evaluate(self.pBests)

        # Update Global
        self.gBest_idx = np.argmin(self.pBest_scores)
        self.gBest = self.X[self.gBest_idx]
        self.gBest_score = self.pBest_scores[self.gBest_idx]

    def evaluate(self, X):
        return self.func(X)
    
    def next(self) -> bool:
        # Generate random values
        r1 = np.random.uniform(size=(self.swarm_size, self.dim))
        r2 = np.random.uniform(size=(self.swarm_size, self.dim))

        # Update candidates
        self.V = self.w * self.V + self.c1*r1*(self.pBests-self.X) + self.c2*r2*(self.gBest-self.X)
        self.V = np.clip(self.V, -self.v_max, self.v_max)
        self.X = self.X + self.V
        self.X = np.clip(self.X, self.low, self.high)

        # Update Personal
        fitness = self.evaluate(self.X)
        improved = fitness < self.pBest_scores
        self.pBest_scores[improved] = fitness[improved]
        self.pBests[improved] = self.X[improved]

        # update Global
        self.gBest_idx = np.argmin(self.pBest_scores)
        self.gBest = self.pBests[self.gBest_idx]
        self.gBest_score = self.pBest_scores[self.gBest_idx]

        # update step
        self.step += 1
        return True

def animate_pso(particle_history, stats_history, bounds, contour_data, interval=200):
    (Xg, Yg, Z) = contour_data
    (xlow, ylow), (xhigh, yhigh) = bounds

    fig, ax = plt.subplots()
    ax.set_xlim(xlow, xhigh)
    ax.set_ylim(ylow, yhigh)

    im = ax.imshow(
        Z,
        extent=[Xg.min(), Xg.max(), Yg.min(), Yg.max()],
        origin='lower',
        cmap="magma",
        aspect='auto',
        alpha=0.75
    )
    fig.colorbar(im, ax=ax)
    ax.axis(False)

    points = ax.scatter([], [])
    best = ax.scatter([], [], c="yellow", s=50)
    def update(frame):
        X = particle_history[frame]
        X_best = [stats_history["gBest"][frame]]

        points.set_offsets(X)
        best.set_offsets(X_best)
        ax.set_title(f"Iteration {frame}")
        return points, best

    anim = FuncAnimation(
        fig,
        func=update,
        frames=len(particle_history),
        interval=interval,
        repeat=False,
    )
    plt.close(fig)
    return anim

