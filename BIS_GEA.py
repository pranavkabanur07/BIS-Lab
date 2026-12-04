
import numpy as np
import random
import matplotlib.pyplot as plt

np.random.seed(42)
random.seed(42)

# Dataset
x = np.linspace(-3, 3, 100)
y = x**2 + 2*x + 1

# GEP settings
HEAD = 7
TAIL = HEAD + 1
LENGTH = HEAD + TAIL
FUNCTIONS = ["+", "-", "*", "/"]
TERMINALS = ["x", "1", "2"]

# Generate random chromosome
def create_chromosome():
    head = [random.choice(FUNCTIONS + TERMINALS)
            for _ in range(HEAD)]
    tail = [random.choice(TERMINALS)
            for _ in range(TAIL)]
    return head + tail

# Convert chromosome into expression tree
def decode(chromosome):
    pos = [0]

    def build():
        if pos[0] >= len(chromosome):
            return ("1",)

        symbol = chromosome[pos[0]]
        pos[0] += 1

        if symbol in FUNCTIONS:
            return (symbol, build(), build())

        return (symbol,)

    return build()

# Evaluate expression tree
def evaluate(tree, x):
    op = tree[0]

    if op == "x":
        return x
    if op == "1":
        return np.ones_like(x)
    if op == "2":
        return np.full_like(x, 2.0)

    a = evaluate(tree[1], x)
    b = evaluate(tree[2], x)

    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    if op == "/":
        return a / np.where(abs(b) < 1e-6, 1.0, b)

# Display mathematical expression
def expression(tree):
    if len(tree) == 1:
        return tree[0]

    return "(" + expression(tree[1]) + " " + tree[0] + " " + expression(tree[2]) + ")"

# Fitness using RMSE
def fitness(chromosome):
    try:
        prediction = evaluate(decode(chromosome), x)

        if not np.all(np.isfinite(prediction)):
            return 1e9

        return np.sqrt(np.mean((y - prediction)**2))

    except (ArithmeticError, ValueError, OverflowError):
        return 1e9

# Tournament selection
def selection(population):
    candidates = random.sample(population, 4)
    return min(candidates, key=fitness)

# Crossover
def crossover(p1, p2):
    point = random.randint(1, HEAD - 1)
    return p1[:point] + p2[point:HEAD] + p1[HEAD:]

# Mutation
def mutation(chromosome, rate=0.08):
    child = chromosome.copy()

    for i in range(LENGTH):
        if random.random() < rate:
            allowed = FUNCTIONS + TERMINALS if i < HEAD else TERMINALS
            child[i] = random.choice(allowed)

    return child

# Initialize population
population = [create_chromosome() for _ in range(100)]
generations = 80
history = []

# Evolution process
for generation in range(generations):

    population.sort(key=fitness)
    history.append(fitness(population[0]))

    new_population = [population[0].copy()]

    while len(new_population) < 100:
        p1 = selection(population)
        p2 = selection(population)

        child = crossover(p1, p2)
        child = mutation(child)

        new_population.append(child)

    population = new_population

# Best solution
population.sort(key=fitness)
best = population[0]
best_tree = decode(best)

prediction = evaluate(best_tree, x)
best_rmse = fitness(best)

print("Target Equation: y = x^2 + 2x + 1")
print("Best Expression:", expression(best_tree))
print("RMSE:", best_rmse)

# Actual vs predicted graph
plt.figure(figsize=(8, 5))
plt.plot(x, y, label="Actual Data")
plt.plot(x, prediction, "--", label="GEP Prediction")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Symbolic Regression using GEP")
plt.legend()
plt.grid()
plt.show()

# Convergence graph
plt.figure(figsize=(8, 5))
plt.plot(range(1, generations + 1), history)
plt.xlabel("Generation")
plt.ylabel("Best RMSE")
plt.title("GEP Convergence")
plt.grid()
plt.show()
