"""
ANN Priority Module - MLP from scratch using numpy WITH Backpropagation training.
Architecture: 4 -> 8 -> 4 -> 1  (ReLU hidden layers, Sigmoid output)
Loss        : Binary Cross-Entropy
Optimizer   : Stochastic Gradient Descent
"""
import numpy as np
from backend.models.schemas import PriorityResult


class MLP:
    """
    Multi-Layer Perceptron with full backpropagation.
    Layers: input(4) -> hidden1(8) -> hidden2(4) -> output(1)
    """

    def __init__(self, lr: float = 0.05):
        np.random.seed(42)
        self.lr = lr

        # Weights (He initialisation for ReLU layers)
        self.W1 = np.random.randn(8, 4) * np.sqrt(2.0 / 4)   # (8,4)
        self.b1 = np.zeros(8)                                   # (8,)
        self.W2 = np.random.randn(4, 8) * np.sqrt(2.0 / 8)   # (4,8)
        self.b2 = np.zeros(4)                                   # (4,)
        self.W3 = np.random.randn(1, 4) * np.sqrt(2.0 / 4)   # (1,4)
        self.b3 = np.zeros(1)                                   # (1,)

        # Cache populated by forward(), consumed by backward()
        self._cache = {}

        # Pre-train on labelled examples
        self._pretrain()

    # Activations & their derivatives

    def _sigmoid(self, x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    def _relu(self, x):
        return np.maximum(0.0, x)

    def _relu_grad(self, x):
        """Gradient of ReLU w.r.t. pre-activation x."""
        return (x > 0).astype(float)

    # Forward pass

    def forward(self, X: np.ndarray):
        """
        Forward pass. X : shape (4,)
        Stores all intermediate values needed by backward().
        Returns (priority_score, confidence).
        """
        z1 = self.W1 @ X + self.b1          # (8,)
        a1 = self._relu(z1)                  # (8,)

        z2 = self.W2 @ a1 + self.b2         # (4,)
        a2 = self._relu(z2)                  # (4,)

        z3 = self.W3 @ a2 + self.b3         # (1,)
        a3 = self._sigmoid(z3)               # (1,)

        # Cache everything for backprop
        self._cache = {
            "X":  X,
            "z1": z1, "a1": a1,
            "z2": z2, "a2": a2,
            "z3": z3, "a3": a3,
        }

        score      = float(a3[0])
        confidence = float(min(1.0, np.mean(np.abs(a2)) + 0.5))
        return score, confidence

    # Backward pass (backpropagation)

    def backward(self, y_true: float):
        """
        Compute gradients via backpropagation and apply SGD weight update.

        Loss: Binary Cross-Entropy  L = -[y*log(a3) + (1-y)*log(1-a3)]

        The combined gradient of BCE + Sigmoid collapses to:
            dL/dz3 = a3 - y

        Gradients flow back layer by layer via the chain rule.
        """
        c = self._cache
        X,  z1, a1 = c["X"],  c["z1"], c["a1"]
        z2, a2      = c["z2"], c["a2"]
        a3          = c["a3"]

        # Layer 3 output (BCE + Sigmoid combined gradient)
        dL_dz3 = a3 - np.array([y_true])            # (1,)

        dL_dW3 = np.outer(dL_dz3, a2)               # (1,4)
        dL_db3 = dL_dz3.copy()                       # (1,)
        dL_da2 = self.W3.T @ dL_dz3                 # (4,)  backprop through W3

        # Layer 2 hidden ReLU
        dL_dz2 = dL_da2 * self._relu_grad(z2)       # (4,)  through ReLU gate

        dL_dW2 = np.outer(dL_dz2, a1)               # (4,8)
        dL_db2 = dL_dz2.copy()                       # (4,)
        dL_da1 = self.W2.T @ dL_dz2                 # (8,)  backprop through W2

        # Layer 1 hidden ReLU
        dL_dz1 = dL_da1 * self._relu_grad(z1)       # (8,)  through ReLU gate

        dL_dW1 = np.outer(dL_dz1, X)                # (8,4)
        dL_db1 = dL_dz1.copy()                       # (8,)

        # SGD weight update (gradient descent)
        self.W3 -= self.lr * dL_dW3
        self.b3 -= self.lr * dL_db3
        self.W2 -= self.lr * dL_dW2
        self.b2 -= self.lr * dL_db2
        self.W1 -= self.lr * dL_dW1
        self.b1 -= self.lr * dL_db1

    # Training helpers

    def train_step(self, X: np.ndarray, y: float):
        """Single forward + backward pass for one example."""
        self.forward(X)
        self.backward(y)

    def train(self, X_list, y_list, epochs: int = 200):
        """Full training loop over a dataset for the given number of epochs."""
        for _ in range(epochs):
            for X, y in zip(X_list, y_list):
                self.train_step(np.array(X, dtype=float), float(y))

    # Pre-training on synthetic labelled data

    def _pretrain(self):
        """
        Bootstrap the network with hand-crafted examples before any live
        traffic data arrives, so priority estimates are sensible from day one.

        Feature vector order (matches preprocessing.py):
            [vehicle_code, severity/10, time_sensitivity/10, traffic_density]

        Vehicle codes: Ambulance=1.0, Fire_Truck=0.9, Police_Car=0.8, Civilian=0.2

        Labels: 0.0=LOW  ~0.33=MED  ~0.67=HIGH  1.0=CRITICAL
        """
        examples = [
            # [vehicle,  sev,  ts,   td ]   label
            ([1.0, 1.0, 1.0, 0.9],          1.00),  # Ambulance, max urgency
            ([0.9, 0.9, 0.9, 0.8],          0.90),  # Fire truck, high urgency
            ([0.8, 0.8, 0.8, 0.7],          0.75),  # Police, high urgency
            ([1.0, 0.7, 0.7, 0.6],          0.80),  # Ambulance, moderate
            ([0.8, 0.5, 0.5, 0.5],          0.50),  # Police, medium
            ([0.2, 0.4, 0.5, 0.4],          0.35),  # Civilian, slightly urgent
            ([0.2, 0.3, 0.3, 0.3],          0.20),  # Civilian, low
            ([0.2, 0.1, 0.1, 0.1],          0.05),  # Civilian, minimal
            ([0.9, 0.6, 0.6, 0.5],          0.70),  # Fire truck, moderate
            ([1.0, 0.2, 0.2, 0.2],          0.40),  # Ambulance, low urgency
        ]
        X_list = [e[0] for e in examples]
        y_list = [e[1] for e in examples]
        self.train(X_list, y_list, epochs=300)


# Module-level singleton
_mlp = MLP()


def predict_priority(normalized_features) -> PriorityResult:
    X = np.array(normalized_features, dtype=float)
    score, confidence = _mlp.forward(X)

    if   score >= 0.8: level = "CRITICAL"
    elif score >= 0.6: level = "HIGH"
    elif score >= 0.4: level = "MEDIUM"
    else:              level = "LOW"

    return PriorityResult(
        priority_score=round(score, 4),
        priority_level=level,
        confidence=round(confidence, 4),
    )


def online_train(normalized_features, true_label: float):
    """
    Online learning: update the network with a new labelled example.
    Call after ground-truth becomes available (e.g. operator feedback).
    true_label must be in [0, 1]: 0.0=LOW ... 1.0=CRITICAL
    """
    X = np.array(normalized_features, dtype=float)
    _mlp.train_step(X, true_label)


def get_network_info():
    return {
        "architecture": "MLP with Backpropagation",
        "layers": [4, 8, 4, 1],
        "activations": ["ReLU", "ReLU", "Sigmoid"],
        "loss": "Binary Cross-Entropy",
        "optimizer": "SGD",
        "learning_rate": _mlp.lr,
        "pretrained_epochs": 300,
    }
