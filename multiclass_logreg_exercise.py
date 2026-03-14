
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

n_classes = 5
points_per_class = 120

centers = np.array([
    [-3.0, -2.0],
    [ 2.5, -2.5],
    [-2.5,  2.5],
    [ 2.5,  2.5],
    [ 0.0,  0.0],
])

X_list = []
y_list = []

for class_id, center in enumerate(centers):
    X_class = np.random.randn(points_per_class, 2) * 0.8 + center
    y_class = np.full(points_per_class, class_id)

    X_list.append(X_class)
    y_list.append(y_class)

X = np.vstack(X_list)
y = np.concatenate(y_list)

perm = np.random.permutation(len(X))
X = X[perm]
y = y[perm]

split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

mean = X_train.mean(axis=0)
std = X_train.std(axis=0)

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std


def one_hot(y, num_classes):
    out = np.zeros((len(y), num_classes))
    out[np.arange(len(y)), y] = 1
    return out


def softmax(logits):
    return np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)


def cross_entropy_loss(y_onehot, probs):
    eps = 1e-12
    probs = np.clip(probs, eps, 1.0)
    loss_single_example = np.sum(y_onehot * np.log(probs), axis=1)
    return -np.sum(loss_single_example) # defining the loss function as the sum of the loss over all examples (as done in class).

def accuracy(y_true, probs):
    preds = np.argmax(probs, axis=1)
    return np.mean(preds == y_true)


def gradient_step(X, y_onehot, probs, W, b, lr):
    dl_dt = probs - y_onehot                 # (n_examples, n_classes)
    dl_dtheta_i = X.T @ dl_dt                # (n_features, n_classes) = (n_features, n_examples) @ (n_examples, n_classes)
    dl_dtheta = np.sum(dl_dtheta_i, axis=0)  # (n_features, ) = (n_features, n_classes) @ (n_classes, )
    
    dW = dl_dtheta_i * lr
    db = np.sum(dl_dt, axis=0) * lr

    return dW, db

y_train_oh = one_hot(y_train, n_classes)
y_test_oh = one_hot(y_test, n_classes)

n_features = X_train.shape[1]

W = np.zeros((n_features, n_classes))
b = np.zeros(n_classes)

lr = 0.1
epochs = 300

loss_history = []

for epoch in range(epochs):

    logits = X_train @ W + b
    probs = softmax(logits)
    loss = cross_entropy_loss(y_train_oh, probs)
    loss_history.append(loss)

    # TODO: call gradient_step here
    dW, db = gradient_step(X_train, y_train_oh, probs, W, b, lr)
    W = W - dW
    b = b - db

plt.figure(figsize=(8, 4))
plt.plot(loss_history)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss")
plt.tight_layout()
plt.show()

# The following code is vibe-coding for illustrating the evaluation results of the model.
# We conclude that the model ends up performing 97.5% accurate on the test set.
# --- Model evaluation plots ---
logits_test = X_test @ W + b
probs_test = softmax(logits_test)
preds_test = np.argmax(probs_test, axis=1)
acc = accuracy(y_test, probs_test)
correct = preds_test == y_test

# Use consistent colors across plots (tab10 gives 10 distinct colors)
cmap = plt.cm.tab10
class_labels = [f"Class {i}" for i in range(n_classes)]

fig, axes = plt.subplots(1, 3, figsize=(14, 5))

# 1. Ground truth: test points colored by true class
ax = axes[0]
sc = ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap=cmap, s=25, alpha=0.8, edgecolors="none", vmin=0, vmax=n_classes - 1)
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.set_title("Ground Truth (True Labels)")
ax.set_xlim(X_test[:, 0].min() - 0.5, X_test[:, 0].max() + 0.5)
ax.set_ylim(X_test[:, 1].min() - 0.5, X_test[:, 1].max() + 0.5)
cbar = plt.colorbar(sc, ax=ax, ticks=range(n_classes), shrink=0.8)
cbar.ax.set_yticklabels(class_labels)

# 2. Model predictions: test points colored by predicted class
ax = axes[1]
sc = ax.scatter(X_test[:, 0], X_test[:, 1], c=preds_test, cmap=cmap, s=25, alpha=0.8, edgecolors="none", vmin=0, vmax=n_classes - 1)
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.set_title("Model Predictions")
ax.set_xlim(X_test[:, 0].min() - 0.5, X_test[:, 0].max() + 0.5)
ax.set_ylim(X_test[:, 1].min() - 0.5, X_test[:, 1].max() + 0.5)
cbar = plt.colorbar(sc, ax=ax, ticks=range(n_classes), shrink=0.8)
cbar.ax.set_yticklabels(class_labels)

# 3. Correctness: all points by true class, black X on misclassified
ax = axes[2]
ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap=cmap, s=25, alpha=0.8, edgecolors="none", vmin=0, vmax=n_classes - 1)
ax.scatter(
    X_test[~correct, 0], X_test[~correct, 1],
    c="none", s=100, edgecolors="black", linewidths=2, marker="X", label=f"Wrong ({np.sum(~correct)})"
)
ax.set_xlabel("Feature 1")
ax.set_ylabel("Feature 2")
ax.set_title(f"Correctness (Accuracy: {acc:.1%})")
ax.set_xlim(X_test[:, 0].min() - 0.5, X_test[:, 0].max() + 0.5)
ax.set_ylim(X_test[:, 1].min() - 0.5, X_test[:, 1].max() + 0.5)
ax.legend()
cbar = plt.colorbar(
    plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, n_classes - 1)),
    ax=ax, ticks=range(n_classes), shrink=0.8
)
cbar.ax.set_yticklabels(class_labels)

plt.tight_layout()
plt.show()
