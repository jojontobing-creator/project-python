"""Training and validation accuracy curve data builder."""
from typing import Any, Dict, List


def build_accuracy_curve(train_acc: List[float], val_acc: List[float]) -> Dict[str, Any]:
    epochs = list(range(1, len(train_acc) + 1))
    return {
        "epochs": epochs,
        "train_acc": train_acc,
        "val_acc": val_acc if val_acc else train_acc,
    }
