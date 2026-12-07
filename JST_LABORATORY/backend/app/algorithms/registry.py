"""Catalog and factory for all 19 JST methods in JST Laboratory."""
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .base.algorithm_interface import BaseJSTAlgorithm
from .base.model_state import ModelState
from .base.result_schema import TrainingResult
from .conventional.adaline.model import AdalineAlgorithm
from .conventional.lvq.model import LVQAlgorithm
from .conventional.mlp.model import MLPAlgorithm
from .conventional.perceptron.model import PerceptronAlgorithm
from .conventional.rbfn.model import RBFNAlgorithm
from .deep_learning.autoencoder import AutoencoderAlgorithm
from .deep_learning.deep_mlp import DeepMLPAlgorithm
from .deep_learning.elm import ELMAlgorithm
from .hybrid.anfis_lite import ANFISLiteAlgorithm
from .hybrid.mlp_ga import MLPGAlgorithm
from .hybrid.rbf_kmeans import RBFKMeansHybridAlgorithm
from .unsupervised.hebb import HebbAlgorithm
from .unsupervised.hopfield import HopfieldAlgorithm
from .unsupervised.kohonen_som import KohonenSOMAlgorithm


class ConfiguredVariantAlgorithm(BaseJSTAlgorithm):
    """Wraps a base algorithm with preset configuration parameters for catalog variants."""

    def __init__(self, method_id: str, method_name: str, base_algo: BaseJSTAlgorithm, preset_params: Dict[str, Any]):
        self.method_id = method_id
        self.method_name = method_name
        self._base = base_algo
        self._preset = preset_params

    def fit(
        self,
        X_train: np.ndarray,
        y_train: Optional[np.ndarray],
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        **params: Any,
    ) -> TrainingResult:
        merged = {**self._preset, **params}
        res = self._base.fit(X_train, y_train, X_val, y_val, X_test, y_test, **merged)
        res.method_id = self.method_id
        res.method_name = self.method_name
        if res.model_state is not None:
            res.model_state.method_id = self.method_id
            res.model_state.metadata["base_method"] = self._base.method_id
        return res

    def predict(self, state: ModelState, X: np.ndarray) -> np.ndarray:
        return self._base.predict(state, X)


METHOD_CATALOG: List[Dict[str, Any]] = [
    # 5 Core Conventional Methods (Panduan_Lengkap_Perhitungan_Metode_JST.docx)
    {
        "id": "perceptron",
        "name": "Perceptron",
        "category": "Konvensional",
        "guide_core": True,
        "tasks": ["classification"],
        "short_desc": "Neuron tunggal dengan fungsi aktivasi step/threshold untuk klasifikasi linear separable.",
        "default_params": {"learning_rate": 0.1, "max_epochs": 100, "threshold": 0.0, "bipolar": False},
    },
    {
        "id": "adaline",
        "name": "Adaline",
        "category": "Konvensional",
        "guide_core": True,
        "tasks": ["classification", "regression"],
        "short_desc": "Adaptive Linear Neuron dengan aturan delta (Widrow-Hoff) meminimalkan error kuadrat E = ½(t - y)².",
        "default_params": {"learning_rate": 0.05, "max_epochs": 150, "target_error": 0.01, "batch_mode": False},
    },
    {
        "id": "mlp",
        "name": "MLP (Backpropagation)",
        "category": "Konvensional",
        "guide_core": True,
        "tasks": ["classification", "regression"],
        "short_desc": "Multilayer Perceptron dengan forward propagation, chain-rule backpropagation, dan pembaruan gradien.",
        "default_params": {"hidden_layers": [5], "hidden_activation": "sigmoid", "optimizer": "adam", "learning_rate": 0.1, "max_epochs": 200, "target_error": 0.005},
    },
    {
        "id": "rbfn",
        "name": "RBFN",
        "category": "Konvensional",
        "guide_core": True,
        "tasks": ["classification", "regression"],
        "short_desc": "Radial Basis Function Network dengan aktivasi Gaussian terhadap center dan estimasi bobot output least squares.",
        "default_params": {"num_centers": 8, "center_method": "kmeans", "ridge_lambda": 0.0001},
    },
    {
        "id": "lvq",
        "name": "LVQ",
        "category": "Konvensional",
        "guide_core": True,
        "tasks": ["classification"],
        "short_desc": "Learning Vector Quantization berbasis prototype dan jarak Euclidean (geser mendekati/menjauhi sampel).",
        "default_params": {"learning_rate": 0.1, "max_epochs": 100, "prototypes_per_class": 2, "lr_decay": True},
    },
    # Extended Conventional & Optimizer Variants
    {
        "id": "perceptron_bipolar",
        "name": "Perceptron Bipolar",
        "category": "Konvensional",
        "guide_core": False,
        "tasks": ["classification"],
        "short_desc": "Varian Perceptron dengan target dan aktivasi bipolar {-1, +1}.",
        "default_params": {"learning_rate": 0.1, "max_epochs": 100, "threshold": 0.0, "bipolar": True},
    },
    {
        "id": "adaline_batch",
        "name": "Adaline Batch (LMS)",
        "category": "Konvensional",
        "guide_core": False,
        "tasks": ["classification", "regression"],
        "short_desc": "Adaline dengan akumulasi gradien batch penuh setiap epoch untuk konvergensi lebih halus.",
        "default_params": {"learning_rate": 0.1, "max_epochs": 200, "target_error": 0.01, "batch_mode": True},
    },
    {
        "id": "backpropagation_sgd",
        "name": "Backpropagation (SGD)",
        "category": "Konvensional",
        "guide_core": False,
        "tasks": ["classification", "regression"],
        "short_desc": "MLP klasik dengan pembaruan Stochastic Gradient Descent standar θ_baru = θ_lama − η∇L.",
        "default_params": {"hidden_layers": [6], "hidden_activation": "sigmoid", "optimizer": "sgd", "learning_rate": 0.15, "max_epochs": 200},
    },
    {
        "id": "backpropagation_momentum",
        "name": "Backpropagation Momentum",
        "category": "Konvensional",
        "guide_core": False,
        "tasks": ["classification", "regression"],
        "short_desc": "MLP Backpropagation dengan akselerasi momentum untuk mempercepat konvergensi dan meredam osilasi.",
        "default_params": {"hidden_layers": [6], "hidden_activation": "sigmoid", "optimizer": "momentum", "learning_rate": 0.1, "max_epochs": 200},
    },
    {
        "id": "mlp_tanh",
        "name": "MLP (Tanh + Adam)",
        "category": "Konvensional",
        "guide_core": False,
        "tasks": ["classification", "regression"],
        "short_desc": "MLP dengan aktivasi simetris Tanh [-1, 1] dan optimizer adaptif Adam.",
        "default_params": {"hidden_layers": [6], "hidden_activation": "tanh", "optimizer": "adam", "learning_rate": 0.05, "max_epochs": 200},
    },
    {
        "id": "mlp_l2",
        "name": "MLP Regularisasi L2",
        "category": "Konvensional",
        "guide_core": False,
        "tasks": ["classification", "regression"],
        "short_desc": "MLP dengan penalti bobot L2 (weight decay) dan early stopping untuk mencegah overfitting.",
        "default_params": {"hidden_layers": [8], "hidden_activation": "sigmoid", "optimizer": "adam", "learning_rate": 0.05, "max_epochs": 200, "l2_lambda": 0.01, "early_stopping": True},
    },
    {
        "id": "rbfn_ridge",
        "name": "RBFN Ridge Regression",
        "category": "Konvensional",
        "guide_core": False,
        "tasks": ["classification", "regression"],
        "short_desc": "RBFN dengan regularisasi Ridge (ΦᵀΦ + λI)⁻¹Φᵀt untuk stabilitas numerik tinggi.",
        "default_params": {"num_centers": 10, "center_method": "kmeans", "ridge_lambda": 0.05},
    },
    {
        "id": "lvq_multi",
        "name": "LVQ Multi-Prototype",
        "category": "Konvensional",
        "guide_core": False,
        "tasks": ["classification"],
        "short_desc": "LVQ dengan banyak prototype per kelas untuk batas keputusan nonlinier yang lebih detail.",
        "default_params": {"learning_rate": 0.15, "max_epochs": 120, "prototypes_per_class": 4, "lr_decay": True},
    },
    # Unsupervised & Associative
    {
        "id": "hebb",
        "name": "Hebb Rule",
        "category": "Unsupervised / Asosiatif",
        "guide_core": False,
        "tasks": ["classification"],
        "short_desc": "Aturan pembelajaran Hebbian klasik Δw = x · t berbasis korelasi input dan target.",
        "default_params": {},
    },
    {
        "id": "kohonen_som",
        "name": "Kohonen SOM",
        "category": "Unsupervised / Asosiatif",
        "guide_core": False,
        "tasks": ["clustering"],
        "short_desc": "Self-Organizing Map (SOM) dengan pembelajaran kompetitif mencari Best Matching Unit (BMU).",
        "default_params": {"num_clusters": 3, "learning_rate": 0.3, "max_epochs": 80},
    },
    {
        "id": "hopfield",
        "name": "Hopfield Network",
        "category": "Unsupervised / Asosiatif",
        "guide_core": False,
        "tasks": ["clustering"],
        "short_desc": "Jaringan memori asosiatif rekuren simetris dengan fungsi energi Lyapunov.",
        "default_params": {"max_epochs": 20},
    },
    # Deep Learning & Analytical
    {
        "id": "deep_mlp",
        "name": "Deep MLP (ReLU + Adam)",
        "category": "Deep Learning",
        "guide_core": False,
        "tasks": ["classification", "regression"],
        "short_desc": "Jaringan multilapis dalam dengan aktivasi ReLU dan optimizer Adam untuk pola nonlinier kompleks.",
        "default_params": {"hidden_layers": [8, 6], "hidden_activation": "relu", "optimizer": "adam", "learning_rate": 0.02, "max_epochs": 200},
    },
    {
        "id": "autoencoder",
        "name": "Autoencoder",
        "category": "Deep Learning",
        "guide_core": False,
        "tasks": ["regression", "clustering"],
        "short_desc": "Jaringan encoder-decoder untuk ekstraksi representasi laten dan rekonstruksi fitur.",
        "default_params": {"latent_dim": 2, "learning_rate": 0.05, "max_epochs": 120},
    },
    # Hybrid & ELM
    {
        "id": "elm",
        "name": "Extreme Learning Machine (ELM)",
        "category": "Hybrid / Cepat",
        "guide_core": False,
        "tasks": ["classification", "regression"],
        "short_desc": "Single-hidden-layer feedforward network dengan bobot hidden acak dan solusi pseudoinverse analitik.",
        "default_params": {"hidden_neurons": 15, "ridge_lambda": 0.001},
    },
]

# Keep exact count = 19 methods matching Dashboard KPI ("19 Metode JST")!
# Also expose extra hybrid aliases so any alias like rbf_kmeans, mlp_ga, anfis still resolves cleanly.


def get_algorithm_instance(method_id: str) -> BaseJSTAlgorithm:
    m = method_id.lower().strip()
    direct_map: Dict[str, BaseJSTAlgorithm] = {
        "perceptron": PerceptronAlgorithm(),
        "adaline": AdalineAlgorithm(),
        "mlp": MLPAlgorithm(),
        "rbfn": RBFNAlgorithm(),
        "lvq": LVQAlgorithm(),
        "hebb": HebbAlgorithm(),
        "kohonen_som": KohonenSOMAlgorithm(),
        "kohonen": KohonenSOMAlgorithm(),
        "som": KohonenSOMAlgorithm(),
        "hopfield": HopfieldAlgorithm(),
        "deep_mlp": DeepMLPAlgorithm(),
        "autoencoder": AutoencoderAlgorithm(),
        "elm": ELMAlgorithm(),
        "rbf_kmeans": RBFKMeansHybridAlgorithm(),
        "mlp_ga": MLPGAlgorithm(),
        "anfis": ANFISLiteAlgorithm(),
    }
    if m in direct_map:
        return direct_map[m]

    variant_map: Dict[str, Tuple[str, BaseJSTAlgorithm, Dict[str, Any]]] = {
        "perceptron_bipolar": ("Perceptron Bipolar", PerceptronAlgorithm(), {"bipolar": True}),
        "adaline_batch": ("Adaline Batch (LMS)", AdalineAlgorithm(), {"batch_mode": True}),
        "backpropagation_sgd": ("Backpropagation (SGD)", MLPAlgorithm(), {"optimizer": "sgd", "hidden_layers": [6]}),
        "backpropagation_momentum": ("Backpropagation Momentum", MLPAlgorithm(), {"optimizer": "momentum", "hidden_layers": [6]}),
        "backpropagation": ("Backpropagation", MLPAlgorithm(), {"optimizer": "adam", "hidden_layers": [6]}),
        "mlp_tanh": ("MLP (Tanh + Adam)", MLPAlgorithm(), {"hidden_activation": "tanh", "optimizer": "adam", "hidden_layers": [6]}),
        "mlp_l2": ("MLP Regularisasi L2", MLPAlgorithm(), {"l2_lambda": 0.01, "early_stopping": True, "hidden_layers": [8]}),
        "rbfn_ridge": ("RBFN Ridge Regression", RBFNAlgorithm(), {"ridge_lambda": 0.05, "num_centers": 10}),
        "rbf": ("RBFN", RBFNAlgorithm(), {}),
        "lvq_multi": ("LVQ Multi-Prototype", LVQAlgorithm(), {"prototypes_per_class": 4}),
    }
    if m in variant_map:
        name, base, preset = variant_map[m]
        return ConfiguredVariantAlgorithm(m, name, base, preset)

    raise ValueError(f"Metode JST '{method_id}' tidak dikenali dalam katalog.")


def get_method_metadata(method_id: str) -> Dict[str, Any]:
    m = method_id.lower().strip()
    for item in METHOD_CATALOG:
        if item["id"] == m:
            return item
    return {"id": m, "name": m.upper(), "category": "Lainnya", "guide_core": False, "tasks": ["classification"], "short_desc": "", "default_params": {}}
