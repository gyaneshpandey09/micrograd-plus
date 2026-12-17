# micrograd-plus

A tiny scalar autograd engine and neural-network library, built while working through
Andrej Karpathy's [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) lecture
*"The spelled-out intro to neural networks and backpropagation: building micrograd"*,
then extended and tested against PyTorch.

> **Credit:** The core design comes from Karpathy's
> [micrograd](https://github.com/karpathy/micrograd) (MIT License). This repo is my own
> implementation from the lecture, plus the additions listed below.

## What's in here

```
micrograd/
  engine.py      # Value: a scalar that records how it was made and backprops through the graph
  nn.py          # Neuron, Layer, MLP
tests/
  test_engine.py # every op and a full MLP checked against PyTorch gradients
notebooks/       # lecture notebook and experiments
```

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -v
```

```python
from micrograd import Value, MLP

a, b = Value(-2.0), Value(3.0)
f = (a * b) * (a + b)
f.backward()
print(a.grad, b.grad)   # same answers as PyTorch

model = MLP(3, [4, 4, 1])
print(len(model.parameters()))   # 41
```

## What I added beyond the lecture

- [x] Extra operations: `log`, `sigmoid`, `relu`, `__rtruediv__` (number / Value)
- [x] Test suite comparing every operation, and a full MLP, against PyTorch's gradients
- [x] A regression test for the reused-node bug (`=` vs `+=` in `_backward`)
- [ ] Optimizers: SGD with momentum, Adam
- [ ] Training on the two-moons dataset, with a decision-boundary animation
- [ ] The same neuron in micrograd, PyTorch and JAX, side by side
      (connects to my [jax-llm-from-scratch](https://github.com/gyaneshpandey09/jax-llm-from-scratch) project)

## What I learned

<!-- Write this section yourself. A few prompts from bugs I actually hit: -->
- **Storing a function vs calling it:** `out._backward = _backward()` runs the function immediately
  and stores `None`; `out._backward = _backward` stores it to run during backprop.
- **Gradients must accumulate:** in `b = a + a`, `a` contributes twice, so `_backward` uses `+=`.
- **Why `__pow__` uses `self.data`:** writing `self ** other` inside `__pow__` calls itself forever.
- **Topological sort:** a node's `_backward` can only run once its output's gradient is complete.

## License

MIT. See [LICENSE](LICENSE). Includes code derived from Andrej Karpathy's micrograd.
