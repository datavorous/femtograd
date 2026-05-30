# femtograd

<img src="media/xor_graph.png">

karpathy's micrograd but had to give it a different name + added visualisations

scalar-valued autograd engine + a tiny neural net library on top. builds a dynamic computation graph, runs backprop via reverse-mode autodiff.

[NOTES](NOTES.md) for understanding autodiff and backprop (thanks opus 4.8)

## example

```python
from femtograd import engine, nn

xs = [[0,0], [0,1], [1,0], [1,1]]
ys = [0.0, 1.0, 1.0, 0.0]

model = nn.MLP(2, [4, 4, 1])

for k in range(500):
    loss = sum(((model(x) - y) ** 2 for x, y in zip(xs, ys)), engine.Value(0))
    for p in model.parameters():
        p.grad = 0
    loss.backward()
    for p in model.parameters():
        p.data -= 0.05 * p.grad
```