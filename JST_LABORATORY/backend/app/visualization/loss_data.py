"""Training and validation loss curve data builder."""
from typing import Any, Dict, List


def build_loss_curve(train_loss: List[float], val_loss: List[float]) -> Dict[str, Any]:
    epochs = list(range(1, len(train_loss) + 1))
    return {
        "epochs": epochs,
        "train_loss": train_loss,
        "val_loss": val_loss if val_loss else train_loss,
    }
