from femtograd import engine, nn, util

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

x = [engine.Value(0, label="x0"), engine.Value(1, label="x1")]
pred = model(x)
pred.label = "out"
pred.backward()

util.draw_dot(pred).render("xor_graph", directory=".", format="png", quiet=True)
print("saved xor_graph.png")
