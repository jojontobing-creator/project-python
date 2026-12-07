"""Exact numerical verification against Panduan_Lengkap_Perhitungan_Metode_JST.docx."""
import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.algorithms.conventional.adaline.gradient import adaline_forward_and_error
from backend.app.algorithms.conventional.adaline.update import adaline_update
from backend.app.algorithms.conventional.lvq.distance import compute_prototype_distances
from backend.app.algorithms.conventional.lvq.update import lvq_update
from backend.app.algorithms.conventional.lvq.winner import select_winner
from backend.app.algorithms.conventional.mlp.backward import mlp_backward
from backend.app.algorithms.conventional.mlp.forward import mlp_forward
from backend.app.algorithms.conventional.mlp.loss import compute_mlp_loss
from backend.app.algorithms.conventional.mlp.optimizer import MLPOptimizer
from backend.app.algorithms.conventional.perceptron.forward import perceptron_forward
from backend.app.algorithms.conventional.perceptron.update import perceptron_update
from backend.app.algorithms.conventional.rbfn.gaussian import rbf_activations


def test_perceptron_panduan_3_2():
    x = np.array([1.0, 1.0])
    w = np.array([0.2, -0.1])
    b = 0.0
    net, y_hat = perceptron_forward(x, w, b, threshold=0.0)
    assert net == pytest.approx(0.1, abs=1e-6)
    assert y_hat == 1.0

    # Case t = 1 (correct prediction -> no weight change)
    w1, b1, err1 = perceptron_update(x, w, b, target=1.0, y_hat=y_hat, learning_rate=0.1)
    assert err1 == 0.0
    assert np.allclose(w1, [0.2, -0.1])
    assert b1 == pytest.approx(0.0)

    # Case t = 0 (wrong prediction -> update)
    w2, b2, err2 = perceptron_update(x, w, b, target=0.0, y_hat=y_hat, learning_rate=0.1)
    assert err2 == -1.0
    assert np.allclose(w2, [0.1, -0.2], atol=1e-6)
    assert b2 == pytest.approx(-0.1, abs=1e-6)


def test_adaline_panduan_4_2():
    x = np.array([1.0, 1.0])
    w = np.array([0.2, -0.1])
    b = 0.0
    y, err, loss = adaline_forward_and_error(x, w, b, target=1.0)
    assert y == pytest.approx(0.1, abs=1e-6)
    assert err == pytest.approx(0.9, abs=1e-6)
    assert loss == pytest.approx(0.405, abs=1e-6)

    w_new, b_new = adaline_update(x, w, b, err, learning_rate=0.1)
    assert np.allclose(w_new, [0.29, -0.01], atol=1e-6)
    assert b_new == pytest.approx(0.09, abs=1e-6)

    y_recalc = float(np.dot(x, w_new) + b_new)
    assert y_recalc == pytest.approx(0.37, abs=1e-6)


def test_mlp_backprop_panduan_5_2_5_3():
    x = np.array([[1.0, 0.0]])
    t = np.array([[1.0]])
    V = np.array([[0.2], [-0.1]])
    bh = np.array([0.1])
    W = np.array([[0.3]])
    bo = np.array([-0.2])

    cache = mlp_forward(x, [V, W], [bh, bo], hidden_activation="sigmoid", output_activation="sigmoid")
    z_h = float(cache["nets"][0][0, 0])
    h = float(cache["activations"][1][0, 0])
    z_o = float(cache["nets"][1][0, 0])
    y_hat = float(cache["activations"][2][0, 0])
    loss = compute_mlp_loss(t, cache["activations"][-1], loss_type="mse")

    assert z_h == pytest.approx(0.3, abs=1e-4)
    assert h == pytest.approx(0.5744, abs=1e-3)
    assert z_o == pytest.approx(-0.0277, abs=1e-3)
    assert y_hat == pytest.approx(0.4931, abs=1e-3)
    assert loss == pytest.approx(0.1285, abs=1e-3)

    grads = mlp_backward(t, cache, [V, W], hidden_activation="sigmoid", output_activation="sigmoid", loss_type="mse")
    delta_o = float(grads["deltas"][1][0, 0])
    delta_h = float(grads["deltas"][0][0, 0])
    assert delta_o == pytest.approx(-0.1268, abs=1e-3)
    assert delta_h == pytest.approx(-0.0093, abs=1e-3)

    opt = MLPOptimizer("sgd", learning_rate=0.1)
    [V_new, W_new], [bh_new, bo_new] = opt.step([V, W], [bh, bo], grads["grad_w"], grads["grad_b"])
    assert float(W_new[0, 0]) == pytest.approx(0.3073, abs=1e-3)
    assert float(bo_new[0]) == pytest.approx(-0.1873, abs=1e-3)
    assert float(V_new[0, 0]) == pytest.approx(0.2009, abs=1e-3)
    assert float(V_new[1, 0]) == pytest.approx(-0.1000, abs=1e-4)
    assert float(bh_new[0]) == pytest.approx(0.1009, abs=1e-3)


def test_rbfn_panduan_6_2():
    x = np.array([[1.0, 1.0]])
    centers = np.array([[0.0, 0.0], [2.0, 2.0]])
    sigmas = np.array([1.0, 1.0])
    beta = np.array([[0.6], [0.4]])
    bias = np.array([0.1])

    phi, sq_dists = rbf_activations(x, centers, sigmas, add_bias=False)
    assert np.allclose(sq_dists[0], [2.0, 2.0])
    assert np.allclose(phi[0], [0.3679, 0.3679], atol=1e-3)

    y_hat = float((phi @ beta + bias)[0, 0])
    assert y_hat == pytest.approx(0.4679, abs=1e-3)


def test_lvq_panduan_7_2():
    x = np.array([1.0, 1.0])
    protos = np.array([[0.5, 0.5], [2.0, 2.0]])
    p_cls = np.array(["A", "B"])

    dists = compute_prototype_distances(x, protos)
    assert dists[0] == pytest.approx(0.7071, abs=1e-3)
    assert dists[1] == pytest.approx(1.4142, abs=1e-3)

    w_idx, _ = select_winner(dists)
    assert w_idx == 0

    protos_new, matched = lvq_update(x, protos, p_cls, w_idx, target_class="A", learning_rate=0.2)
    assert matched is True
    assert np.allclose(protos_new[0], [0.6, 0.6], atol=1e-6)
    assert np.allclose(protos_new[1], [2.0, 2.0], atol=1e-6)

    # Wrong winner case: wB=(0.8, 0.8) closer than wA=(0.5, 0.5)
    protos2 = np.array([[0.5, 0.5], [0.8, 0.8]])
    dists2 = compute_prototype_distances(x, protos2)
    w_idx2, _ = select_winner(dists2)
    assert w_idx2 == 1
    protos2_new, matched2 = lvq_update(x, protos2, p_cls, w_idx2, target_class="A", learning_rate=0.2)
    assert matched2 is False
    assert np.allclose(protos2_new[1], [0.76, 0.76], atol=1e-6)
