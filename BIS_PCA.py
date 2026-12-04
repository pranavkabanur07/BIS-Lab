
import numpy as np
import matplotlib.pyplot as plt

# Parameters
ROWS = 100
COLS = 100
ITERATIONS = 100
STEP = 0.5

# Initialize grid
np.random.seed(42)

grid = np.random.uniform(
    -10, 10, (ROWS, COLS)
).astype(np.float32)

# Objective function
def fitness(x):
    return (x - 3) ** 2

# Store convergence history
best_fitness_history = []
best_x_history = []

# Initial global best
best_x = grid.flat[np.argmin(fitness(grid))]
best_value = fitness(best_x)

# Parallel Cellular Algorithm
for iteration in range(ITERATIONS):

    # Find neighboring cells
    up = np.roll(grid, 1, axis=0)
    down = np.roll(grid, -1, axis=0)
    left = np.roll(grid, 1, axis=1)
    right = np.roll(grid, -1, axis=1)

    # Collect neighbors
    neighbors = np.stack([
        grid, up, down, left, right
    ])

    # Calculate fitness
    neighbor_fitness = fitness(neighbors)

    # Select best neighbor
    best_index = np.argmin(
        neighbor_fitness, axis=0
    )

    best_neighbor = np.take_along_axis(
        neighbors,
        best_index[None, :, :],
        axis=0
    )[0]

    # Local search
    candidates = np.stack([
        best_neighbor,
        best_neighbor + STEP,
        best_neighbor - STEP
    ])

    candidate_fitness = fitness(candidates)

    best_candidate = np.take_along_axis(
        candidates,
        np.argmin(candidate_fitness, axis=0)[None, :, :],
        axis=0
    )[0]

    # Update all cells
    grid = best_candidate

    # Preserve global best
    current_index = np.argmin(fitness(grid))
    current_x = grid.flat[current_index]
    current_value = fitness(current_x)

    if current_value < best_value:
        best_x = current_x
        best_value = current_value

    grid[0, 0] = best_x

    # Record convergence
    best_fitness_history.append(float(best_value))
    best_x_history.append(float(best_x))

    # Reduce search step
    STEP *= 0.95

# Final result
print("Parallel Cellular Algorithm")
print("Execution: CPU using NumPy")
print("Optimal X:", best_x)
print("Minimum Fitness:", best_value)
print("Iterations:", ITERATIONS)

# Plot graphs
x = np.linspace(-10, 10, 500)
y = fitness(x)

plt.figure(figsize=(12, 5))

# Graph 1: Objective Function
plt.subplot(1, 2, 1)
plt.plot(x, y, label="f(x) = (x-3)^2")
plt.scatter(best_x, best_value, label="Optimal Solution")
plt.xlabel("X")
plt.ylabel("Fitness")
plt.title("Objective Function")
plt.legend()
plt.grid()

# Graph 2: Convergence
plt.subplot(1, 2, 2)
plt.plot(
    range(1, ITERATIONS + 1),
    best_fitness_history,
    label="Best Fitness"
)
plt.xlabel("Iterations")
plt.ylabel("Fitness")
plt.title("Convergence Graph")
plt.legend()
plt.grid()

plt.tight_layout()
plt.show()
