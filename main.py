from femtograd import engine, nn

xs = [[0, 0], [0, 1], [1, 0], [1, 1]]
ys = [0.0, 1.0, 1.0, 0.0]

model = nn.MLP(2, [2, 1])

for k in range(500):
    loss = sum(((model(x) - y) ** 2 for x, y in zip(xs, ys)), engine.Value(0))
    for p in model.parameters():
        p.grad = 0
    loss.backward()
    for p in model.parameters():
        p.data -= 0.05 * p.grad
    if k % 50 == 0:
        print(f"step {k}: loss = {loss.data:.4f}")

for x, y in zip(xs, ys):
    print(f"{x} -> {model(x).data:.4f}  (expected {y})")
