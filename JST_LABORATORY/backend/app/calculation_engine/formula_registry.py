"""Formula registry aligned with Panduan_Lengkap_Perhitungan_Metode_JST.docx."""
from typing import Any, Dict, List


FORMULAS: Dict[str, Dict[str, Any]] = {
    "perceptron": {
        "name": "Perceptron",
        "category": "Konvensional (Supervised)",
        "summary": "Model satu neuron dengan fungsi aktivasi step/threshold untuk klasifikasi linear separable.",
        "formulas": [
            {"label": "Masukan Bersih (Net Input)", "latex": r"net = \sum_{i=1}^{n} x_i w_i + b"},
            {"label": "Aktivasi Step", "latex": r"\hat{y} = \begin{cases} 1 & \text{jika } net \ge \theta \\ 0 & \text{jika } net < \theta \end{cases}"},
            {"label": "Error", "latex": r"e = t - \hat{y}"},
            {"label": "Update Bobot", "latex": r"w_i(\text{baru}) = w_i(\text{lama}) + \eta (t - \hat{y}) x_i"},
            {"label": "Update Bias", "latex": r"b(\text{baru}) = b(\text{lama}) + \eta (t - \hat{y})"},
        ],
        "steps": [
            "Inisialisasi bobot dan bias",
            "Hitung net = Σ(xᵢ × wᵢ) + b",
            "Tentukan prediksi kelas ŷ dengan fungsi step",
            "Hitung error e = t - ŷ",
            "Perbarui bobot & bias jika e ≠ 0",
        ],
    },
    "adaline": {
        "name": "Adaline (Adaptive Linear Neuron)",
        "category": "Konvensional (Supervised)",
        "summary": "Neuron linear yang memperbarui bobot berdasarkan penurunan gradien error kuadrat (Delta Rule / LMS).",
        "formulas": [
            {"label": "Keluaran Linear", "latex": r"y = \sum_{i=1}^{n} x_i w_i + b"},
            {"label": "Error & Loss Kuadrat", "latex": r"e = t - y, \quad E = \frac{1}{2}(t - y)^2"},
            {"label": "Update Bobot (Delta Rule)", "latex": r"w_i(\text{baru}) = w_i(\text{lama}) + \eta (t - y) x_i"},
            {"label": "Update Bias", "latex": r"b(\text{baru}) = b(\text{lama}) + \eta (t - y)"},
        ],
        "steps": [
            "Hitung keluaran linear y = Σ(xᵢ × wᵢ) + b",
            "Hitung error e = t - y",
            "Hitung loss kuadrat E = ½(t - y)²",
            "Perbarui bobot dan bias menggunakan aturan delta",
            "Pantau rata-rata MSE setiap akhir epoch",
        ],
    },
    "mlp": {
        "name": "MLP (Backpropagation)",
        "category": "Konvensional (Supervised)",
        "summary": "Jaringan saraf multilapis dengan aktivasi nonlinier, forward propagation, dan chain-rule backpropagation.",
        "formulas": [
            {"label": "Forward Hidden Layer", "latex": r"z_h = \sum_i x_i v_{ih} + b_h, \quad h = \sigma(z_h) = \frac{1}{1 + e^{-z_h}}"},
            {"label": "Forward Output Layer", "latex": r"z_o = \sum_h h_j w_{jo} + b_o, \quad \hat{y} = f(z_o)"},
            {"label": "Loss Kuadrat", "latex": r"L = \frac{1}{2}(t - \hat{y})^2"},
            {"label": "Delta Output", "latex": r"\delta_o = (\hat{y} - t) \cdot f'(z_o)"},
            {"label": "Delta Hidden", "latex": r"\delta_h = \left(\sum_o \delta_o w_{ho}\right) \cdot f'(z_h)"},
            {"label": "Pembaruan Parameter", "latex": r"\theta_{\text{baru}} = \theta_{\text{lama}} - \eta \frac{\partial L}{\partial \theta}"},
        ],
        "steps": [
            "Input Layer → Hidden Layer (net & aktivasi)",
            "Hidden Layer → Output Layer (prediksi ŷ & loss)",
            "Hitung delta output δₒ = (ŷ - t) · f'(zₒ)",
            "Backpropagate ke hidden δₕ = (Σ δₒw) · f'(zₕ)",
            "Update bobot dan bias dengan optimizer",
        ],
    },
    "rbfn": {
        "name": "RBFN (Radial Basis Function Network)",
        "category": "Konvensional (Hybrid Local/Linear)",
        "summary": "Jaringan tiga lapis dengan basis radial Gaussian terhadap pusat (center) dan bobot output least squares / ridge.",
        "formulas": [
            {"label": "Jarak Euclidean Kuadrat", "latex": r"d_j^2 = \|x - c_j\|^2 = \sum_i (x_i - c_{ji})^2"},
            {"label": "Aktivasi Radial Gaussian", "latex": r"\phi_j(x) = \exp\left(-\frac{\|x - c_j\|^2}{2\sigma_j^2}\right)"},
            {"label": "Keluaran Linear RBFN", "latex": r"\hat{y} = \sum_{j=1}^{K} \beta_j \phi_j(x) + b"},
            {"label": "Estimasi Least Squares / Ridge", "latex": r"\beta = (\Phi^T \Phi + \lambda I)^{-1} \Phi^T t"},
        ],
        "steps": [
            "Tentukan K center (K-Means / sampel) dan lebar σⱼ",
            "Hitung jarak kuadrat ||x - cⱼ||² ke setiap center",
            "Hitung aktivasi Gaussian φⱼ(x)",
            "Bangun matriks desain Φ dan estimasi bobot β",
            "Hitung keluaran ŷ = Σ βⱼφⱼ(x) + b",
        ],
    },
    "lvq": {
        "name": "LVQ (Learning Vector Quantization)",
        "category": "Konvensional (Prototype-Based)",
        "summary": "Klasifikasi berbasis vektor prototype yang digeser mendekati atau menjauhi sampel berdasarkan kecocokan kelas.",
        "formulas": [
            {"label": "Jarak Euclidean", "latex": r"d_j = \sqrt{\sum_{i=1}^{n} (x_i - w_{ji})^2}"},
            {"label": "Prototype Pemenang", "latex": r"w^* = \arg\min_j d_j"},
            {"label": "Update Jika Kelas Benar", "latex": r"w^*_{\text{baru}} = w^*_{\text{lama}} + \eta (x - w^*_{\text{lama}})"},
            {"label": "Update Jika Kelas Salah", "latex": r"w^*_{\text{baru}} = w^*_{\text{lama}} - \eta (x - w^*_{\text{lama}})"},
        ],
        "steps": [
            "Inisialisasi prototype wⱼ untuk setiap kelas",
            "Hitung jarak Euclidean input x ke seluruh prototype",
            "Pilih prototype pemenang w* (jarak minimum)",
            "Bandingkan kelas prototype w* dengan kelas target",
            "Geser w* mendekati (+) atau menjauhi (−) input x",
        ],
    },
}


def get_formula_spec(method_id: str) -> Dict[str, Any]:
    key = method_id.lower().strip()
    if key in FORMULAS:
        return FORMULAS[key]
    if "mlp" in key or "backprop" in key or "deep" in key or "autoencoder" in key:
        return FORMULAS["mlp"]
    if "rbf" in key or "elm" in key:
        return FORMULAS["rbfn"]
    if "lvq" in key or "kohonen" in key or "som" in key:
        return FORMULAS["lvq"]
    if "adaline" in key:
        return FORMULAS["adaline"]
    return FORMULAS["perceptron"]


def list_all_formulas() -> List[Dict[str, Any]]:
    return [{"method_id": k, **v} for k, v in FORMULAS.items()]
