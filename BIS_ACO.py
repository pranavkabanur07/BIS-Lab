import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

cities = np.array([
    [10, 20], [20, 40], [40, 30], [50, 60],
    [70, 20], [80, 50], [60, 80], [30, 70]
])
n_cities = len(cities)

distance = np.linalg.norm(cities[:, None, :] - cities[None, :, :], axis=2)

n_ants, n_iterations = 30, 100
alpha, beta = 1.0, 5.0
evaporation, Q = 0.5, 100.0
pheromone = np.ones((n_cities, n_cities))

best_route = None
best_distance = float("inf")
best_history = []

def route_length(route):
    return sum(distance[route[i], route[i + 1]] for i in range(len(route) - 1))

for iteration in range(n_iterations):
    all_routes, all_lengths = [], []

    for _ in range(n_ants):
        start = np.random.randint(n_cities)
        route = [start]
        unvisited = set(range(n_cities))
        unvisited.remove(start)

        while unvisited:
            current = route[-1]
            choices = list(unvisited)
            desirability = np.array([
                pheromone[current, city] ** alpha *
                (1.0 / (distance[current, city] + 1e-10)) ** beta
                for city in choices
            ])
            probabilities = desirability / desirability.sum()
            next_city = np.random.choice(choices, p=probabilities)
            route.append(next_city)
            unvisited.remove(next_city)

        route.append(start)
        length = route_length(route)
        all_routes.append(route)
        all_lengths.append(length)

        if length < best_distance:
            best_distance = length
            best_route = route.copy()

    pheromone *= (1 - evaporation)

    for route, length in zip(all_routes, all_lengths):
        deposit = Q / length
        for i in range(len(route) - 1):
            a, b = route[i], route[i + 1]
            pheromone[a, b] += deposit
            pheromone[b, a] += deposit

    best_history.append(best_distance)

print("ANT COLONY OPTIMIZATION - TSP")
print("--------------------------------")
print("Best Route:", " -> ".join(map(str, best_route)))
print(f"Shortest Distance: {best_distance:.2f} units")

plt.figure(figsize=(8, 6))
route_points = cities[best_route]
plt.plot(route_points[:, 0], route_points[:, 1], "o-")
for i, (cx, cy) in enumerate(cities):
    plt.annotate(f"City {i}", (cx, cy), xytext=(5, 5), textcoords="offset points")
plt.title("ACO - Best Travelling Salesman Route")
plt.xlabel("X Coordinate")
plt.ylabel("Y Coordinate")
plt.grid(True)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(range(1, n_iterations + 1), best_history)
plt.xlabel("Iteration")
plt.ylabel("Shortest Distance")
plt.title("ACO Convergence Graph")
plt.grid(True)
plt.tight_layout()
plt.show()
