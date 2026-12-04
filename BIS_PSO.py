
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# Generator cost coefficients
a = np.array([0.004, 0.006, 0.009])
b = np.array([5.3, 5.5, 5.8])
c = np.array([100, 120, 150])

# Generator power limits (MW)
P_min = np.array([50, 50, 50])
P_max = np.array([200, 150, 200])

# Total power demand
P_demand = 500

# PSO parameters
particles = 40
iterations = 100
dimensions = 3

w = 0.7       # Inertia weight
c1 = 1.5      # Cognitive coefficient
c2 = 1.5      # Social coefficient

# Repair generation values to satisfy power balance
def repair(position):
    position = np.clip(position, P_min, P_max)

    for _ in range(10):
        difference = P_demand - np.sum(position)

        if abs(difference) < 1e-8:
            break

        if difference > 0:
            available = P_max - position
        else:
            available = position - P_min

        total_available = np.sum(available)

        if total_available < 1e-10:
            break

        adjustment = min(abs(difference), total_available)
        position += np.sign(difference) * (
            available / total_available
        ) * adjustment

    return position

# Calculate total generation cost
def cost_function(P):
    return np.sum(a * P**2 + b * P + c)

# Initialize particle positions
positions = np.random.uniform(
    P_min, P_max, (particles, dimensions)
)

for i in range(particles):
    positions[i] = repair(positions[i])

# Initialize velocities
velocities = np.random.uniform(
    -5, 5, (particles, dimensions)
)

# Personal best
pbest = positions.copy()
pbest_cost = np.array([
    cost_function(p) for p in positions
])

# Global best
best_index = np.argmin(pbest_cost)
gbest = pbest[best_index].copy()
gbest_cost = pbest_cost[best_index]

history = []

# PSO optimization
for iteration in range(iterations):

    for i in range(particles):

        r1 = np.random.rand(dimensions)
        r2 = np.random.rand(dimensions)

        # Update velocity
        velocities[i] = (
            w * velocities[i]
            + c1 * r1 * (pbest[i] - positions[i])
            + c2 * r2 * (gbest - positions[i])
        )

        # Update position
        positions[i] += velocities[i]

        # Maintain generator limits and power balance
        positions[i] = repair(positions[i])

        # Calculate new cost
        current_cost = cost_function(positions[i])

        # Update personal best
        if current_cost < pbest_cost[i]:
            pbest[i] = positions[i].copy()
            pbest_cost[i] = current_cost

        # Update global best
        if current_cost < gbest_cost:
            gbest = positions[i].copy()
            gbest_cost = current_cost

    history.append(gbest_cost)

# Display results
print("\nPARTICLE SWARM OPTIMIZATION")
print("---------------------------")

for i in range(dimensions):
    print(f"Generator {i+1}: {gbest[i]:.2f} MW")

print(f"\nTotal Power Generated: {np.sum(gbest):.2f} MW")
print(f"Power Demand: {P_demand} MW")
print(f"Total Generation Cost: {gbest_cost:.2f} $/hour")

# Graph 1: Convergence
plt.figure(figsize=(8, 5))
plt.plot(range(1, iterations + 1), history)
plt.xlabel("Iteration")
plt.ylabel("Best Generation Cost ($/hour)")
plt.title("PSO - Economic Dispatch Convergence")
plt.grid()
plt.show()

# Graph 2: Generator power distribution
plt.figure(figsize=(8, 5))
plt.bar(
    ["Generator 1", "Generator 2", "Generator 3"],
    gbest
)
plt.axhline(
    P_demand / 3,
    linestyle="--",
    label="Equal-share reference"
)
plt.xlabel("Generators")
plt.ylabel("Power Generation (MW)")
plt.title("Optimal Power Distribution Using PSO")
plt.legend()
plt.grid(axis="y")
plt.show()
