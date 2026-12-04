
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models

# Load and prepare dataset
digits = load_digits()

X = digits.images / 16.0
y = digits.target

X = X.reshape(-1, 8, 8, 1)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Cuckoo Search parameters
N = 5
iterations = 5
pa = 0.25

# Hyperparameters:
# [filters, kernel size, dense units, learning rate]

lower = np.array([8, 3, 32, 0.0001])
upper = np.array([32, 5, 128, 0.01])

def decode(solution):
    filters = int(np.clip(round(solution[0] / 8) * 8, 8, 32))
    kernel = int(np.clip(round(solution[1]), 3, 5))
    dense = int(np.clip(round(solution[2] / 32) * 32, 32, 128))
    lr = float(np.clip(solution[3], 0.0001, 0.01))

    return filters, kernel, dense, lr


# Create CNN model
def create_cnn(solution):
    filters, kernel, dense, lr = decode(solution)

    model = models.Sequential([
        layers.Input(shape=(8, 8, 1)),
        layers.Conv2D(filters, (kernel, kernel), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(dense, activation='relu'),
        layers.Dense(10, activation='softmax')
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    return model


# Evaluate CNN fitness
def fitness(solution):
    tf.keras.backend.clear_session()

    model = create_cnn(solution)

    model.fit(
        X_train, y_train,
        epochs=2,
        batch_size=64,
        verbose=0
    )

    _, accuracy = model.evaluate(
        X_test, y_test, verbose=0
    )

    return accuracy


# Initialize nests randomly
nests = np.random.uniform(
    lower, upper, (N, 4)
)

best_fitness_history = []

fitness_values = np.array([
    fitness(nest) for nest in nests
])

best_index = np.argmax(fitness_values)
best_nest = nests[best_index].copy()
best_fitness = fitness_values[best_index]


# Cuckoo Search Algorithm
for t in range(iterations):

    for i in range(N):

        # Generate new solution using Levy-like random flight
        step = np.random.normal(0, 1, 4)

        new_nest = nests[i] + 0.1 * step * (
            nests[i] - best_nest
        )

        new_nest = np.clip(new_nest, lower, upper)

        new_fitness = fitness(new_nest)

        # Replace nest if new solution is better
        if new_fitness > fitness_values[i]:
            nests[i] = new_nest
            fitness_values[i] = new_fitness

    # Abandon some nests
    for i in range(N):
        if np.random.rand() < pa:
            nests[i] = np.random.uniform(lower, upper)
            fitness_values[i] = fitness(nests[i])

    # Update global best
    current_best = np.argmax(fitness_values)

    if fitness_values[current_best] > best_fitness:
        best_fitness = fitness_values[current_best]
        best_nest = nests[current_best].copy()

    best_fitness_history.append(best_fitness)

    print(
        f"Iteration {t+1}: "
        f"Best Accuracy = {best_fitness:.4f}"
    )


# Train final optimized CNN
tf.keras.backend.clear_session()

best_filters, best_kernel, best_dense, best_lr = decode(best_nest)

print("\nBest CNN Hyperparameters:")
print("Filters:", best_filters)
print("Kernel Size:", best_kernel)
print("Dense Units:", best_dense)
print("Learning Rate:", best_lr)

final_model = create_cnn(best_nest)

history = final_model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=10,
    batch_size=64,
    verbose=1
)

test_loss, test_accuracy = final_model.evaluate(
    X_test, y_test, verbose=0
)

print("\nFinal Test Accuracy:", round(test_accuracy * 100, 2), "%")


# GRAPH 1: Cuckoo Search convergence
plt.figure(figsize=(7, 5))
plt.plot(best_fitness_history, marker='o')
plt.title("Cuckoo Search Convergence")
plt.xlabel("Iteration")
plt.ylabel("Best CNN Accuracy")
plt.grid()
plt.show()


# GRAPH 2: CNN accuracy
plt.figure(figsize=(7, 5))
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title("CNN Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid()
plt.show()


# GRAPH 3: CNN loss
plt.figure(figsize=(7, 5))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title("CNN Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid()
plt.show()
