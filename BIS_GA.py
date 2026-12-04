
import numpy as np
import random
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)

np.random.seed(42)
random.seed(42)

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Split into training, validation and testing data
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.4, random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42,
    stratify=y_temp
)

# Standardize features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

n_features = X.shape[1]

# GA parameters
population_size = 30
generations = 30
mutation_rate = 0.05

# Generate binary chromosomes
def create_chromosome():
    chromosome = np.random.randint(0, 2, n_features)
    if np.sum(chromosome) == 0:
        chromosome[np.random.randint(n_features)] = 1
    return chromosome

# Evaluate feature subset
def fitness(chromosome):
    selected = np.where(chromosome == 1)[0]

    if len(selected) == 0:
        return 0

    model = LogisticRegression(max_iter=2000)
    model.fit(X_train[:, selected], y_train)

    prediction = model.predict(X_val[:, selected])
    accuracy = accuracy_score(y_val, prediction)

    # Reward accuracy and fewer selected features
    score = accuracy - 0.01 * (len(selected) / n_features)
    return score

# Tournament selection
def selection(population):
    candidates = random.sample(population, 3)
    return max(candidates, key=fitness)

# Single-point crossover
def crossover(parent1, parent2):
    point = random.randint(1, n_features - 1)
    child = np.concatenate((
        parent1[:point], parent2[point:]
    ))
    return child

# Mutation
def mutation(chromosome):
    child = chromosome.copy()

    for i in range(n_features):
        if random.random() < mutation_rate:
            child[i] = 1 - child[i]

    if np.sum(child) == 0:
        child[np.random.randint(n_features)] = 1

    return child

# Initialize population
population = [
    create_chromosome() for _ in range(population_size)
]

best_fitness_history = []
best_feature_history = []

# Genetic Algorithm
for generation in range(generations):

    population.sort(key=fitness, reverse=True)

    best = population[0]
    best_fitness_history.append(fitness(best))
    best_feature_history.append(np.sum(best))

    # Preserve best chromosome (elitism)
    new_population = [best.copy()]

    while len(new_population) < population_size:
        parent1 = selection(population)
        parent2 = selection(population)

        child = crossover(parent1, parent2)
        child = mutation(child)

        new_population.append(child)

    population = new_population

# Find best feature subset
population.sort(key=fitness, reverse=True)
best_chromosome = population[0]

selected_features = np.where(best_chromosome == 1)[0]

# Train final classifier
final_model = LogisticRegression(max_iter=2000)
final_model.fit(
    X_train[:, selected_features], y_train
)

# Evaluate on unseen test data
y_pred = final_model.predict(X_test[:, selected_features])

print("\nGENETIC ALGORITHM - FEATURE SELECTION")
print("------------------------------------")
print("Selected features:", len(selected_features))
print("Feature names:",
      data.feature_names[selected_features])

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

# Graph 1: Fitness convergence
plt.figure(figsize=(8, 5))
plt.plot(best_fitness_history)
plt.xlabel("Generation")
plt.ylabel("Best Fitness")
plt.title("GA Feature Selection - Fitness Convergence")
plt.grid()
plt.show()

# Graph 2: Number of selected features
plt.figure(figsize=(8, 5))
plt.plot(best_feature_history, marker="o")
plt.xlabel("Generation")
plt.ylabel("Number of Selected Features")
plt.title("GA - Feature Selection Progress")
plt.grid()
plt.show()
