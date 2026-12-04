
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Load dataset
data = load_breast_cancer()
X = data.data
y = data.target

# Split dataset into training, validation and testing
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25, random_state=42, stratify=y_train_val
)

# GWO parameters
WOLVES = 12
ITERATIONS = 20
DIMENSIONS = X.shape[1]

LOWER = -6
UPPER = 6

np.random.seed(42)

# Initialize wolves
wolves = np.random.uniform(
    -1, 1, (WOLVES, DIMENSIONS)
)

# Classifier
def create_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000)
    )

# Convert wolf position into selected features
def get_features(wolf):
    selected = wolf > 0

    # Ensure at least one feature is selected
    if not np.any(selected):
        selected[np.argmax(wolf)] = True

    return selected

# Fitness function
def fitness(wolf):
    selected = get_features(wolf)

    model = create_model()

    model.fit(X_train[:, selected], y_train)

    predictions = model.predict(X_val[:, selected])

    accuracy = accuracy_score(y_val, predictions)

    # Reward accuracy and fewer features
    penalty = 0.001 * np.sum(selected) / DIMENSIONS

    return 1 - accuracy + penalty

# Store convergence
convergence = []

# Grey Wolf Optimization
for iteration in range(ITERATIONS):

    scores = np.array([
        fitness(wolf) for wolf in wolves
    ])

    sorted_indices = np.argsort(scores)

    # Alpha, Beta and Delta
    alpha = wolves[sorted_indices[0]].copy()
    beta = wolves[sorted_indices[1]].copy()
    delta = wolves[sorted_indices[2]].copy()

    best_score = scores[sorted_indices[0]]

    convergence.append(best_score)

    # Decrease parameter
    a = 2 - iteration * (2 / ITERATIONS)

    # Update wolf positions
    for i in range(WOLVES):

        A1 = 2 * a * np.random.rand(DIMENSIONS) - a
        C1 = 2 * np.random.rand(DIMENSIONS)
        D1 = abs(C1 * alpha - wolves[i])
        X1 = alpha - A1 * D1

        A2 = 2 * a * np.random.rand(DIMENSIONS) - a
        C2 = 2 * np.random.rand(DIMENSIONS)
        D2 = abs(C2 * beta - wolves[i])
        X2 = beta - A2 * D2

        A3 = 2 * a * np.random.rand(DIMENSIONS) - a
        C3 = 2 * np.random.rand(DIMENSIONS)
        D3 = abs(C3 * delta - wolves[i])
        X3 = delta - A3 * D3

        wolves[i] = (X1 + X2 + X3) / 3

        wolves[i] = np.clip(
            wolves[i], LOWER, UPPER
        )

# Find final best wolf
final_scores = np.array([
    fitness(wolf) for wolf in wolves
])

best_index = np.argmin(final_scores)
best_wolf = wolves[best_index]

selected_features = get_features(best_wolf)

# Train final model using training + validation data
X_final = X_train_val[:, selected_features]

model = create_model()
model.fit(X_final, y_train_val)

# Test prediction
predictions = model.predict(
    X_test[:, selected_features]
)

# Calculate performance metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
recall = recall_score(y_test, predictions)
f1 = f1_score(y_test, predictions)

# Display results
print("\nGREY WOLF OPTIMIZATION")
print("----------------------")

print("Selected Features:", np.where(selected_features)[0])
print("Number of Features:", np.sum(selected_features))

print("\nCLASSIFICATION RESULTS")
print("----------------------")

print("Accuracy :", round(accuracy * 100, 2), "%")
print("Precision:", round(precision * 100, 2), "%")
print("Recall   :", round(recall * 100, 2), "%")
print("F1 Score :", round(f1 * 100, 2), "%")

# Graph 1: Convergence
plt.figure(figsize=(8, 5))
plt.plot(
    range(1, ITERATIONS + 1),
    convergence,
    marker='o',
    label='Best Fitness'
)
plt.xlabel("Iterations")
plt.ylabel("Fitness")
plt.title("GWO Convergence Graph")
plt.legend()
plt.grid()
plt.show()

# Graph 2: Performance metrics
metrics = [
    accuracy * 100,
    precision * 100,
    recall * 100,
    f1 * 100
]

labels = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

plt.figure(figsize=(8, 5))
bars = plt.bar(labels, metrics)

plt.ylim(0, 100)
plt.ylabel("Percentage (%)")
plt.title("GWO Classification Performance")

for bar, value in zip(bars, metrics):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 1,
        f"{value:.2f}%",
        ha='center'
    )

plt.grid(axis='y')
plt.show()
