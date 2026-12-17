"""
Gradient tests: build the same expression in micrograd and in PyTorch,
run backward() in both, and check the values and gradients match.

Run with:  pytest -v
"""
import math
import random

import pytest
import torch

from micrograd.engine import Value
from micrograd.nn import MLP

TOL = 1e-6


def close(a, b, tol=TOL):
    return abs(a - b) < tol


# ---------------------------------------------------------------------------
# 1. Each operation on its own, checked against PyTorch
# ---------------------------------------------------------------------------

# (name, micrograd function, torch function, safe input range)
UNARY_OPS = [
    ("tanh",    lambda v: v.tanh(),    lambda t: t.tanh(),         (-3, 3)),
    ("exp",     lambda v: v.exp(),     lambda t: t.exp(),          (-3, 3)),
    ("log",     lambda v: v.log(),     lambda t: t.log(),          (0.1, 5)),
    ("sigmoid", lambda v: v.sigmoid(), lambda t: t.sigmoid(),      (-5, 5)),
    ("relu",    lambda v: v.relu(),    lambda t: t.relu(),         (-3, 3)),
    ("pow2",    lambda v: v ** 2,      lambda t: t ** 2,           (-3, 3)),
    ("pow3",    lambda v: v ** 3,      lambda t: t ** 3,           (-3, 3)),
    ("inv",     lambda v: v ** -1,     lambda t: t ** -1,          (0.5, 3)),
    ("neg",     lambda v: -v,          lambda t: -t,               (-3, 3)),
]


@pytest.mark.parametrize("name,mg_fn,pt_fn,rng", UNARY_OPS, ids=[o[0] for o in UNARY_OPS])
def test_unary_ops(name, mg_fn, pt_fn, rng):
    random.seed(0)
    for _ in range(20):
        x = random.uniform(*rng)
        if name == "relu" and abs(x) < 1e-3:
            continue   # relu's gradient is undefined at exactly 0

        xm = Value(x)
        ym = mg_fn(xm)
        ym.backward()

        xt = torch.tensor(x, dtype=torch.double, requires_grad=True)
        yt = pt_fn(xt)
        yt.backward()

        assert close(ym.data, yt.item()), f"{name} forward mismatch at x={x}"
        assert close(xm.grad, xt.grad.item()), f"{name} grad mismatch at x={x}"


BINARY_OPS = [
    ("add", lambda a, b: a + b),
    ("sub", lambda a, b: a - b),
    ("mul", lambda a, b: a * b),
    ("div", lambda a, b: a / b),
]


@pytest.mark.parametrize("name,fn", BINARY_OPS, ids=[o[0] for o in BINARY_OPS])
def test_binary_ops(name, fn):
    random.seed(1)
    for _ in range(20):
        a, b = random.uniform(-3, 3), random.uniform(0.5, 3)   # b > 0 so division is safe

        am, bm = Value(a), Value(b)
        ym = fn(am, bm)
        ym.backward()

        at = torch.tensor(a, dtype=torch.double, requires_grad=True)
        bt = torch.tensor(b, dtype=torch.double, requires_grad=True)
        yt = fn(at, bt)
        yt.backward()

        assert close(ym.data, yt.item())
        assert close(am.grad, at.grad.item())
        assert close(bm.grad, bt.grad.item())


def test_ops_with_plain_numbers():
    """Number on the left or right (__radd__, __rsub__, __rmul__, __rtruediv__)."""
    a = Value(2.0)
    y = 3 + a - 1 + 2 * a + a * 4 + 10 / a + a / 5 - (1 - a)
    y.backward()

    at = torch.tensor(2.0, dtype=torch.double, requires_grad=True)
    yt = 3 + at - 1 + 2 * at + at * 4 + 10 / at + at / 5 - (1 - at)
    yt.backward()

    assert close(y.data, yt.item())
    assert close(a.grad, at.grad.item())


# ---------------------------------------------------------------------------
# 2. The "reused node" bug: gradients must accumulate (+=), not overwrite (=)
# ---------------------------------------------------------------------------

def test_reused_node_accumulates():
    a = Value(3.0)
    b = a + a
    b.backward()
    assert a.grad == 2.0    # db/da = 2; would be 1.0 with `=` instead of `+=`


def test_karpathy_reuse_example():
    a, b = Value(-2.0), Value(3.0)
    d = a * b
    e = a + b
    f = d * e
    f.backward()

    at = torch.tensor(-2.0, dtype=torch.double, requires_grad=True)
    bt = torch.tensor(3.0, dtype=torch.double, requires_grad=True)
    ft = (at * bt) * (at + bt)
    ft.backward()

    assert close(a.grad, at.grad.item())
    assert close(b.grad, bt.grad.item())


# ---------------------------------------------------------------------------
# 3. The neuron from the lecture, and Karpathy's sanity checks
# ---------------------------------------------------------------------------

def test_lecture_neuron():
    x1, x2 = Value(2.0), Value(0.0)
    w1, w2 = Value(-3.0), Value(1.0)
    b = Value(6.8813735870195432)
    o = (x1 * w1 + x2 * w2 + b).tanh()
    o.backward()

    assert close(o.data, 0.7071067811865476, 1e-4)
    assert close(x1.grad, -1.5, 1e-4)
    assert close(w1.grad, 1.0, 1e-4)
    assert close(x2.grad, 0.5, 1e-4)
    assert close(w2.grad, 0.0, 1e-4)


def test_tanh_decomposed_matches_tanh():
    """tanh written out with exp and division gives the same result as .tanh()."""
    n1, n2 = Value(0.8814), Value(0.8814)
    o1 = n1.tanh()
    e = (2 * n2).exp()
    o2 = (e - 1) / (e + 1)
    o1.backward()
    o2.backward()
    assert close(o1.data, o2.data)
    assert close(n1.grad, n2.grad)


def test_sanity_check():
    x = Value(-4.0)
    z = 2 * x + 2 + x
    q = z.relu() + z * x
    h = (z * z).relu()
    y = h + q + q * x
    y.backward()

    xt = torch.tensor([-4.0], dtype=torch.double, requires_grad=True)
    zt = 2 * xt + 2 + xt
    qt = zt.relu() + zt * xt
    ht = (zt * zt).relu()
    yt = ht + qt + qt * xt
    yt.backward()

    assert close(y.data, yt.item())
    assert close(x.grad, xt.grad.item())


def test_more_ops():
    a, b = Value(-4.0), Value(2.0)
    c = a + b
    d = a * b + b ** 3
    c += c + 1
    c += 1 + c + (-a)
    d += d * 2 + (b + a).relu()
    d += 3 * d + (b - a).relu()
    e = c - d
    f = e ** 2
    g = f / 2.0
    g += 10.0 / f
    g.backward()

    at = torch.tensor([-4.0], dtype=torch.double, requires_grad=True)
    bt = torch.tensor([2.0], dtype=torch.double, requires_grad=True)
    ct = at + bt
    dt = at * bt + bt ** 3
    ct = ct + ct + 1
    ct = ct + 1 + ct + (-at)
    dt = dt + dt * 2 + (bt + at).relu()
    dt = dt + 3 * dt + (bt - at).relu()
    et = ct - dt
    ft = et ** 2
    gt = ft / 2.0
    gt = gt + 10.0 / ft
    gt.backward()

    assert close(g.data, gt.item())
    assert close(a.grad, at.grad.item())
    assert close(b.grad, bt.grad.item())


# ---------------------------------------------------------------------------
# 4. A whole MLP: copy its weights into PyTorch and compare every gradient
# ---------------------------------------------------------------------------

def test_mlp_matches_torch():
    random.seed(42)
    model = MLP(3, [4, 4, 1])
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]

    # micrograd forward + backward
    ypred = [model(x) for x in xs]
    loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))
    model.zero_grad()
    loss.backward()

    # same network in PyTorch, using the same weights
    X = torch.tensor(xs, dtype=torch.double)
    Y = torch.tensor(ys, dtype=torch.double)
    torch_params = []
    h = X
    for layer in model.layers:
        W = torch.tensor([[w.data for w in n.w] for n in layer.neurons],
                         dtype=torch.double, requires_grad=True)
        B = torch.tensor([n.b.data for n in layer.neurons],
                         dtype=torch.double, requires_grad=True)
        torch_params.append((layer, W, B))
        h = torch.tanh(h @ W.T + B)
    loss_t = ((h.squeeze(-1) - Y) ** 2).sum()
    loss_t.backward()

    assert close(loss.data, loss_t.item())
    for layer, W, B in torch_params:
        for i, neuron in enumerate(layer.neurons):
            for j, w in enumerate(neuron.w):
                assert close(w.grad, W.grad[i, j].item())
            assert close(neuron.b.grad, B.grad[i].item())


def test_parameter_count():
    model = MLP(3, [4, 4, 1])
    assert len(model.parameters()) == (3 * 4 + 4) + (4 * 4 + 4) + (4 * 1 + 1)   # 41


def test_training_reduces_loss():
    random.seed(0)
    model = MLP(3, [4, 4, 1])
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]

    def compute_loss():
        return sum((model(x) - y) ** 2 for x, y in zip(xs, ys))

    start = compute_loss().data
    for _ in range(50):
        loss = compute_loss()
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= 0.05 * p.grad
    assert compute_loss().data < start * 0.1
