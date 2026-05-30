# Backpropagation, from scratch: lecture notes on femtograd

> A snippet-by-snippet walkthrough of a scalar-valued automatic differentiation
> engine and a tiny neural network library built on top of it. The goal is not
> to use backprop, but to understand it so completely that you could rewrite the
> whole engine from memory.

These notes follow the spirit of Andrej Karpathy's *micrograd* lecture. We build
up the machinery one tiny piece at a time, and every line of code is justified by
the calculus underneath it. By the end you will understand exactly what happens
when you type `loss.backward()`.

## Table of contents

1. [What problem are we even solving?](#1-what-problem-are-we-even-solving)
2. [The chain rule, the only idea you need](#2-the-chain-rule-the-only-idea-you-need)
3. [The `Value` object: a node in a computation graph](#3-the-value-object-a-node-in-a-computation-graph)
4. [Building the graph: operator overloading](#4-building-the-graph-operator-overloading)
5. [Local gradients: the heart of each operation](#5-local-gradients-the-heart-of-each-operation)
6. [The `+=` accumulation rule (multivariate chain rule)](#6-the--accumulation-rule-multivariate-chain-rule)
7. [Topological sort: doing things in the right order](#7-topological-sort-doing-things-in-the-right-order)
8. [`backward()`: the whole algorithm in nine lines](#8-backward-the-whole-algorithm-in-nine-lines)
9. [A fully worked numerical example](#9-a-fully-worked-numerical-example)
10. [From scalars to neurons: the `nn` module](#10-from-scalars-to-neurons-the-nn-module)
11. [The training loop and gradient descent](#11-the-training-loop-and-gradient-descent)
12. [Visualizing the graph](#12-visualizing-the-graph)
13. [Common pitfalls and subtleties](#13-common-pitfalls-and-subtleties)
14. [Exercises](#14-exercises)


## 1. What problem are we even solving?

A neural network is, mathematically, just a big function. It takes some inputs
and some parameters (weights and biases) and produces an output. We compare that
output to a desired target and compute a single number called the **loss** that
measures how wrong we are. Training means: nudge the parameters so the loss goes
down.

To nudge a parameter intelligently, we need to know which direction to push it.
That direction is the **derivative of the loss with respect to that parameter**.
If the derivative is positive, increasing the parameter increases the loss, so we
should decrease it. If negative, the opposite. This is gradient descent.

So the central computational problem is:

> Given a scalar output `L` produced by a long chain of arithmetic on thousands
> of parameters, compute `dL/dp` for *every* parameter `p`, efficiently.

A modern network has millions of parameters. Computing each derivative
separately by hand, or by perturbing each parameter and re-running the whole
network (numerical differentiation), would be hopelessly slow. **Backpropagation**
computes *all* of these derivatives in a single backward pass over the
computation graph, at roughly the same cost as one forward pass. That efficiency
is the entire reason deep learning is practical.

femtograd implements backprop for scalars. Real frameworks do the same thing for
tensors, but the ideas are identical, and scalars make every step visible.


## 2. The chain rule, the only idea you need

Everything in this engine reduces to one rule from calculus. If `y` depends on
`u`, and `u` depends on `x`, then

$$\frac{dy}{dx} = \frac{dy}{du} \cdot \frac{du}{dx}$$

Derivatives multiply along a chain of dependencies. That is it. That is the whole
secret.

The interpretation we will use constantly: the derivative `dy/dx` answers the
question *"if I wiggle `x` by a tiny amount, how much does `y` wiggle, and in
what proportion?"* The chain rule says that to find the influence of `x` on a
distant `y`, you multiply the influences link by link along the path.

There is one extra wrinkle. If a variable influences the output through **several**
paths, the total derivative is the **sum** of the contributions from each path.
This is the multivariate chain rule:

$$\frac{dL}{dx} = \sum_{\text{paths } x \to L} \prod_{\text{edges on path}} (\text{local derivative})$$

Hold onto these two facts. *Multiply along a path, add across paths.* The rest of
these notes is just bookkeeping to apply them automatically.


## 3. The `Value` object: a node in a computation graph

Open [femtograd/engine.py](femtograd/engine.py). The entire autograd engine is a
single class. Here is the constructor.

```python
import math


class Value:
    def __init__(self, data, _children=(), _op="", label=""):
        self.data = data
        self.grad = 0
        self.label = label
        self._op = _op
        self._prev = _children
        self._backward = lambda: None
```

A `Value` wraps a single floating-point number, but it is much more than a number.
It is a **node in a computation graph**. Let us look at each field, because every
one earns its place.

- **`self.data`**: the actual number this node holds, e.g. `3.0`. During the
  forward pass we fill these in.
- **`self.grad`**: the derivative of the final output (the loss) with respect to
  this node, `dL/dself`. It starts at `0`, meaning "as far as we know so far, this
  node has no influence on the output." The backward pass fills these in. **The
  whole point of the engine is to compute these `grad` values.**
- **`self.label`**: a human-readable name like `"x1"` or `"L0N0w2"`. Pure
  bookkeeping for the diagrams; it has no effect on the math.
- **`self._op`**: a string recording *which operation produced this node*, e.g.
  `"+"`, `"*"`, `"tanh"`. Empty string for leaf nodes (inputs and parameters).
  Used only for visualization.
- **`self._prev`**: a tuple of the `Value` objects that were the **inputs** to
  the operation that created this node. These are the node's *children* in the
  graph, the edges pointing backward toward what it was built from. This is how
  the graph is wired together.
- **`self._backward`**: a function. **This is the most important field.** It
  encodes how to push gradient from this node back to its children, i.e. the local
  chain-rule step for the operation that created this node. By default it does
  nothing (`lambda: None`), which is correct for leaf nodes that have no children.
  Each operation will *overwrite* this with the appropriate closure.

A quick mental model: `data` flows **forward** (inputs to output), `grad` flows
**backward** (output to inputs), `_prev` records the wiring, and `_backward` is
the little valve at each node that lets gradient flow through it correctly.

The `__repr__` is just for friendly printing:

```python
    def __repr__(self):
        return f"Value(data={self.data})"
```

And a small helper that lets us mix raw Python numbers with `Value` objects. If
`other` is already a `Value`, use it; otherwise wrap it in a fresh `Value`. This
is what lets us write `x + 1` instead of `x + Value(1)`.

```python
    def _wrap(self, other):
        return other if isinstance(other, Value) else Value(other)
```


## 4. Building the graph: operator overloading

We never build the computation graph explicitly. Instead, **we build it as a side
effect of doing ordinary arithmetic**, by overloading Python's arithmetic
operators. When you write `c = a + b`, Python calls `a.__add__(b)`, and our
override creates a new node `c`, records that its children are `a` and `b`, and
remembers the operation was `"+"`.

This is the trick that makes the engine feel magical: you write normal-looking
math, and a graph quietly assembles itself behind your code.

Consider a tiny expression:

```python
a = Value(2.0, label="a")
b = Value(-3.0, label="b")
c = Value(10.0, label="c")
e = a * b      # e = -6
d = e + c      # d = 4
f = Value(-2.0, label="f")
L = d * f      # L = -8
```

Each operation produces a new node and links it to its inputs. The resulting
graph, with data flowing left to right toward the output `L`:

```mermaid
graph LR
    a["a = 2.0"] --> mul1(("*"))
    b["b = -3.0"] --> mul1
    mul1 --> e["e = -6.0"]
    e --> add1(("+"))
    c["c = 10.0"] --> add1
    add1 --> d["d = 4.0"]
    d --> mul2(("*"))
    f["f = -2.0"] --> mul2
    mul2 --> L["L = -8.0"]
```

The leaves on the left (`a`, `b`, `c`, `f`) are the inputs. The arrows are the
`_prev` edges (drawn here pointing forward, the direction data flows). The
circles are operations. The forward pass is just evaluating left to right.
Backprop will run right to left.


## 5. Local gradients: the heart of each operation

For each operation we must answer one question: *given the gradient of the loss
with respect to my output, what is the gradient with respect to each of my
inputs?* This is the **local derivative** of the operation, multiplied by the
incoming gradient (the chain rule). Let us derive each one.

### Addition

```python
    def __add__(self, other):
        other = self._wrap(other)
        out = Value(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += out.grad
            other.grad += out.grad

        out._backward = _backward
        return out
```

The forward pass: `out.data = self.data + other.data`. The new node `out` records
its children `(self, other)` and its op `"+"`.

Now the math. Let `out = a + b`. The local derivatives are

$$\frac{\partial\, out}{\partial a} = 1, \qquad \frac{\partial\, out}{\partial b} = 1.$$

Addition simply passes gradient through, unchanged, to both inputs. By the chain
rule, the gradient flowing into `a` is

$$\frac{\partial L}{\partial a} = \frac{\partial L}{\partial out} \cdot \frac{\partial\, out}{\partial a} = out.grad \cdot 1 = out.grad.$$

That is exactly what the code does: `self.grad += out.grad` and
`other.grad += out.grad`. **A `+` node is a gradient router: it copies its output
gradient to each input.** (We will explain the `+=` rather than `=` in
[section 6](#6-the--accumulation-rule-multivariate-chain-rule).)

Notice the closure. `_backward` is defined *inside* `__add__`, so it captures
`self`, `other`, and `out` by reference. When we later call `out._backward()`,
those exact node objects are still in scope. Each node carries its own customized
backward step. This is the elegant core of the design.

### Multiplication

```python
    def __mul__(self, other):
        other = self._wrap(other)
        out = Value(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad

        out._backward = _backward
        return out
```

Let `out = a \cdot b`. The local derivatives are

$$\frac{\partial\, out}{\partial a} = b, \qquad \frac{\partial\, out}{\partial b} = a.$$

So the gradient into `a` is `b.data * out.grad`, and into `b` is
`a.data * out.grad`. **A `*` node swaps the data values and scales the incoming
gradient by them.** This matches the code line for line. Intuition: if you double
one factor, the product changes in proportion to the *other* factor, so the other
factor's value is precisely the sensitivity.

### Power (raising to a constant)

```python
    def __pow__(self, other):
        out = Value(self.data**other, (self,), f"**{other}")

        def _backward():
            self.grad += other * (self.data ** (other - 1)) * out.grad

        out._backward = _backward
        return out
```

Here `other` is an ordinary number (an exponent like `2` or `-1`), not a `Value`,
so this node has a single child. Let `out = a^n`. The power rule gives

$$\frac{d\, out}{d a} = n \cdot a^{\,n-1}.$$

Hence `self.grad += other * self.data**(other-1) * out.grad`. This single
operation is surprisingly powerful: combined with multiplication it gives us
division (`a / b = a * b**-1`) and it gives us squaring for the loss (`x**2`),
which is why the constructor and this method are all we need for a
mean-squared-error objective.

### Hyperbolic tangent (the activation function)

```python
    def tanh(self):
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward():
            self.grad += (1 - t**2) * out.grad

        out._backward = _backward
        return out
```

`tanh` is the nonlinearity that makes the network more than a linear function. It
squashes any real number into the range `(-1, 1)`. Its derivative has a famously
clean form:

$$\frac{d}{dx}\tanh(x) = 1 - \tanh^2(x).$$

Since we already computed `t = tanh(self.data)` during the forward pass, the local
derivative is just `1 - t**2`, and we scale the incoming `out.grad` by it. Note
how the forward computation (`t`) is *reused* in the backward pass; this caching
of intermediate values is typical of efficient autodiff and is why we store `t` in
the closure.

### The composite operators (built from the primitives)

The remaining operators are not new math; they are conveniences expressed in terms
of the four primitives above, so they inherit correct gradients automatically.

```python
    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    def __sub__(self, other):
        return self + (-self._wrap(other))

    def __truediv__(self, other):
        return self * self._wrap(other) ** -1
```

- `__neg__` (`-x`) is multiplication by `-1`.
- `__radd__` and `__rmul__` are the *reflected* operators. Python calls them when
  the `Value` is on the **right** of the operator and the left operand does not
  know how to handle it, e.g. `1 + x` or `2 * x`. Without `__radd__`, the
  expression `sum(...)` would fail, because `sum` starts by adding `0 + first_value`.
  This is exactly why `__radd__` matters in practice.
- `__sub__` (`a - b`) is `a + (-b)`. It reuses addition and negation, so its
  gradient is automatically correct: gradient flows `+1` to `a` and `-1` to `b`.
- `__truediv__` (`a / b`) is `a * b**(-1)`. It reuses multiplication and power.

The lesson: **define a small set of primitives with correct local gradients, and
everything composed from them differentiates itself.** This is the compositional
beauty of reverse-mode autodiff.


## 6. The `+=` accumulation rule (multivariate chain rule)

Why `self.grad += ...` everywhere instead of `self.grad = ...`? This is the single
most important subtlety in the engine, and getting it wrong is the classic
backprop bug.

Recall the multivariate chain rule: if a node feeds into the output through more
than one path, its total gradient is the **sum** over all paths. In a computation
graph, a node is used in multiple paths exactly when it is **fed into more than
one downstream operation**, i.e. it is reused.

Consider `b = a + a`. Mathematically `b = 2a`, so `db/da = 2`. Trace the engine.
The node `a` is the child of the `+` node *twice*. The `+` node's `_backward` runs:

```python
self.grad  += out.grad     # self is a, adds out.grad
other.grad += out.grad     # other is also a, adds out.grad again
```

Because both `self` and `other` are the *same object* `a`, we accumulate
`out.grad` into `a.grad` twice, giving `2 * out.grad`. Correct! If we had written
`=` instead of `+=`, the second assignment would *overwrite* the first, and we
would compute `db/da = 1`. Wrong.

```mermaid
graph LR
    a["a"] -->|"+1"| plus(("+"))
    a -->|"+1"| plus
    plus --> b["b = a + a"]
```

The same situation arises constantly in real networks: a single weight or
activation fans out to many downstream computations. The `+=` is how the engine
correctly sums all those contributions.

**Consequence for users:** because gradients *accumulate*, you must **reset them to
zero before each backward pass**, or the gradients from previous iterations would
pile up. We will see exactly this in the training loop with `p.grad = 0`.


## 7. Topological sort: doing things in the right order

We now have, attached to every node, a local `_backward` function that pushes
gradient one step toward its children. To compute all gradients we just need to
call every node's `_backward` exactly once. But **order matters enormously**.

Before we can run a node's `_backward`, that node's own `grad` must already be
fully computed, because `_backward` reads `out.grad` and distributes it. And a
node's `grad` is fully computed only after *every* node that consumes it has run
its `_backward` and contributed its share (remember the `+=` accumulation). So we
must process nodes strictly from the output backward toward the inputs, and never
visit a node until everything downstream of it is done.

The correct ordering is a **topological sort** of the graph: a linear ordering in
which every node appears *after* all of its children (inputs). We then walk it in
**reverse** so that every node is processed after all its parents (consumers).

```python
    def backward(self):
        topo, visited = [], set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for c in v._prev:
                    build(c)
                topo.append(v)

        build(self)
```

This is a standard depth-first post-order traversal. Read it carefully:

1. Mark `v` as visited so we never process it twice (the graph is a DAG and nodes
   can be shared).
2. Recurse into all children `c` in `v._prev` **first**.
3. Only *after* all children have been fully appended do we append `v` itself.

Because a node is appended only after all of its children, `topo` ends up ordered
inputs-first, output-last. Here is the post-order build for our earlier example.
The numbers show the order in which nodes are appended to `topo`:

```mermaid
graph LR
    a["a (1)"] --> mul1(("*"))
    b["b (2)"] --> mul1
    mul1 --> e["e (3)"]
    e --> add1(("+"))
    c["c (4)"] --> add1
    add1 --> d["d (5)"]
    d --> mul2(("*"))
    f["f (6)"] --> mul2
    mul2 --> L["L (7)"]
```

`topo = [a, b, e, c, d, f, L]`. Every node sits after its inputs. Reversing it
gives `[L, f, d, c, e, b, a]`: the output first, leaves last. That is precisely
the order in which we want to run `_backward`.


## 8. `backward()`: the whole algorithm in nine lines

Here is the tail of `backward()`, which actually runs the backward pass:

```python
        build(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
```

Two lines of real logic. Let us savor them.

**`self.grad = 1.0`**: seed the gradient at the output. We are computing the
derivative of the output with respect to everything, and the derivative of the
output with respect to *itself* is trivially `1` (`dL/dL = 1`). This is the spark
that ignites the whole backward flow. Without it, every gradient would be zero
(everything starts at `0`), and `0` times anything stays `0`.

**`for node in reversed(topo): node._backward()`**: walk the graph from output to
inputs and let each node push its gradient to its children. Because of the
topological order, by the time we call `node._backward()`, `node.grad` already
holds the *complete* `dL/dnode`, so it distributes the correct amount onward. By
the time the loop finishes, every node, all the way down to the leaf parameters,
has its correct `dL/dnode` sitting in `.grad`.

Here is the full backward flow on the running example. Each arrow is labeled with
the local derivative being applied:

```mermaid
graph RL
    L["L.grad = 1"] -->|"* d/dL=f=-2"| f_edge["d.grad = -2"]
    L -->|"* d/dL=d=4"| f["f.grad = 4"]
    f_edge --> d_split["d node"]
    d_split -->|"+ passes through"| e["e.grad = -2"]
    d_split -->|"+ passes through"| c["c.grad = -2"]
    e -->|"* by b=-3"| a["a.grad = 6"]
    e -->|"* by a=2"| b["b.grad = -4"]
```

That is the entire backpropagation algorithm. Everything else in the file is
plumbing to make these nine lines apply to arbitrary expressions.

A high-level summary of the two passes:

```mermaid
graph TD
    subgraph Forward["Forward pass (data flows toward output)"]
        F1["evaluate each op, fill in .data"] --> F2["record _prev wiring + set _backward closures"]
    end
    subgraph Backward["Backward pass (grad flows toward inputs)"]
        B1["topological sort the graph"] --> B2["seed output.grad = 1.0"]
        B2 --> B3["call each node._backward() in reverse order"]
        B3 --> B4["every leaf now holds dL/dleaf"]
    end
    Forward --> Backward
```


## 9. A fully worked numerical example

Let us do the running example by hand and confirm the engine agrees. Recall:

```
a = 2,  b = -3,  c = 10,  f = -2
e = a * b = -6
d = e + c =  4
L = d * f = -8
```

We want every `dL/d?`. Work backward, multiplying local derivatives.

**Output.** `dL/dL = 1` (the seed).

**The last multiply, `L = d * f`.** Local derivatives `dL/dd = f = -2` and
`dL/df = d = 4`. Times the incoming `1`:

$$\frac{dL}{dd} = -2, \qquad \frac{dL}{df} = 4.$$

**The add, `d = e + c`.** Addition routes gradient through unchanged, so both
children inherit `dd`'s gradient:

$$\frac{dL}{de} = \frac{dL}{dd}\cdot 1 = -2, \qquad \frac{dL}{dc} = -2.$$

**The first multiply, `e = a * b`.** Local derivatives `de/da = b = -3` and
`de/db = a = 2`. Multiply by the incoming `dL/de = -2`:

$$\frac{dL}{da} = (-3)(-2) = 6, \qquad \frac{dL}{db} = (2)(-2) = -4.$$

So the leaf gradients are `a: 6, b: -4, c: -2, f: 4`. Let us verify with the
engine:

```python
from femtograd.engine import Value

a = Value(2.0); b = Value(-3.0); c = Value(10.0); f = Value(-2.0)
e = a * b
d = e + c
L = d * f
L.backward()

print(a.grad, b.grad, c.grad, f.grad)   # 6.0 -4.0 -2.0 4.0
```

It matches. As a sanity check on the *meaning* of these gradients: `da/dL = 6`
predicts that increasing `a` by a tiny `h` increases `L` by about `6h`. Indeed,
with `a = 2 + 0.001`, we get `e = -6.003`, `d = 3.997`, `L = -7.994`, an increase
of `0.006 = 6 * 0.001`. The gradient is a faithful local linear prediction. This
is the numerical-gradient check, and it is the best way to debug an autograd
engine.


## 10. From scalars to neurons: the `nn` module

With a working autograd engine, a neural network is almost trivial to express. The
network is just a big arithmetic expression; the engine differentiates it for free.
Open [femtograd/nn.py](femtograd/nn.py).

### A single neuron

```python
import random
from femtograd.engine import Value


class Neuron:
    def __init__(self, nin, layer_idx, neuron_idx):
        self.w = [
            Value(random.uniform(-1, 1), label=f"L{layer_idx}N{neuron_idx}w{i}")
            for i in range(nin)
        ]
        self.b = Value(0, label=f"L{layer_idx}N{neuron_idx}b")

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        act.label = self.b.label.replace("b", "act")
        out = act.tanh()
        out.label = self.b.label.replace("b", "out")
        return out

    def parameters(self):
        return self.w + [self.b]
```

A neuron computes the classic formula

$$\text{out} = \tanh\!\left(\sum_{i} w_i x_i + b\right).$$

Walking the code:

- **`self.w`** is a list of `nin` weight `Value`s, each initialized to a small
  random number in `(-1, 1)`. Random initialization breaks symmetry; if all
  weights started equal, every neuron in a layer would compute the same thing and
  receive the same gradient forever.
- **`self.b`** is the bias, one `Value` initialized to `0`. The `label` arguments
  (`L0N0w2`, etc.) are only for the diagrams.
- **`__call__`** does the forward pass. `sum((wi * xi ...), self.b)` computes the
  weighted sum starting from the bias as the initial accumulator. (This is exactly
  why `__radd__`/`__rmul__` and a working `sum` matter.) Crucially, **every one of
  these operations builds graph nodes**, so the neuron's output is a `Value`
  connected all the way back to its weights and inputs. Then `.tanh()` applies the
  nonlinearity.
- **`parameters()`** returns the trainable `Value`s of this neuron: its weights
  plus its bias. These are the things gradient descent will adjust.

The relabeling lines (`act.label = ...`, `out.label = ...`) just rename the
intermediate nodes so the rendered graph is readable. They have zero effect on the
computation.

### A layer

```python
class Layer:
    def __init__(self, nin, nout, layer_idx):
        self.neurons = [Neuron(nin, layer_idx, i) for i in range(nout)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]
```

A layer is simply `nout` independent neurons, each receiving the same input vector
`x` of width `nin`. Calling the layer returns a list with one output per neuron.
`parameters()` flattens the parameter lists of all its neurons into one list.

### A multi-layer perceptron

```python
class MLP:
    def __init__(self, nin, nouts):
        sizes = [nin] + nouts
        self.layers = [Layer(sizes[i], sizes[i + 1], i) for i in range(len(sizes) - 1)]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
```

`MLP(2, [2, 1])` means: 2 inputs, then a hidden layer of 2 neurons, then an output
layer of 1 neuron. The `sizes` list becomes `[2, 2, 1]`, and we build a `Layer` for
each consecutive pair: `Layer(2, 2)` and `Layer(2, 1)`.

The forward pass `__call__` feeds the input through each layer in turn, the output
of one becoming the input to the next. The final `x[0] if len(x) == 1 else x`
unwraps a single-element list so a one-output network returns a bare `Value`
instead of a list of length one, which is convenient for the loss computation.

Here is the structure of `MLP(2, [2, 1])`:

```mermaid
graph LR
    x0["x0"] --> h0["hidden N0<br/>tanh"]
    x0 --> h1["hidden N1<br/>tanh"]
    x1["x1"] --> h0
    x1 --> h1
    h0 --> o0["output N0<br/>tanh"]
    h1 --> o0
    o0 --> out["prediction"]
```

When you call `model(x)`, the engine silently builds the entire computation graph
behind this picture, all the way down to the individual weight multiplications.
Every weight and bias is a leaf `Value`; the prediction is the root. One call to
`.backward()` on the loss computes `dL/dw` for *every* weight in the network.


## 11. The training loop and gradient descent

Now we put it together. Here is [main.py](main.py), which trains the network to
compute XOR.

```python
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
```

XOR is the canonical example of a problem a *linear* model cannot solve, which is
why we need the hidden layer and its `tanh` nonlinearity. The four input pairs and
their desired outputs are the truth table of exclusive-or.

Each iteration of the loop is one step of gradient descent. There are four moves,
and the order is critical.

**1. Forward pass and loss.**

```python
loss = sum(((model(x) - y) ** 2 for x, y in zip(xs, ys)), engine.Value(0))
```

For each training example we run the model, subtract the target, and square the
error. Summing over all four examples gives the **mean squared error** loss (well,
the *sum* of squared errors; the constant factor does not matter for optimization).
This single `loss` is one `Value` at the root of a huge graph that contains every
parameter, used four times over (once per example). The `engine.Value(0)` is the
starting accumulator for `sum`, again relying on `__radd__`.

The loss is small when predictions are close to targets, large when they are far.
Squaring makes the error always positive and penalizes large mistakes more.

**2. Zero the gradients.**

```python
for p in model.parameters():
    p.grad = 0
```

This is the step everyone forgets. Because the engine *accumulates* gradients with
`+=` (see [section 6](#6-the--accumulation-rule-multivariate-chain-rule)), we must
clear last iteration's gradients first. Otherwise they would add up across
iterations and the update would be garbage. **Forgetting this line is the single
most common bug in hand-written training loops.**

**3. Backward pass.**

```python
loss.backward()
```

One call. The engine topologically sorts the entire graph, seeds `loss.grad = 1.0`,
and propagates gradients backward until every parameter's `.grad` holds `dloss/dp`.
This is everything we built in sections 3 through 8, paying off in a single line.

**4. The update (gradient descent).**

```python
for p in model.parameters():
    p.data -= 0.05 * p.grad
```

We nudge each parameter a small step in the direction that *decreases* the loss,
which is the *negative* gradient direction. The `0.05` is the **learning rate**,
the step size. The reasoning:

$$p \leftarrow p - \eta \,\frac{\partial L}{\partial p}$$

If `dL/dp > 0`, increasing `p` would increase the loss, so we decrease `p`. If
`dL/dp < 0`, we increase `p`. Either way the loss goes down a little. Repeat 500
times and the network learns XOR.

The learning rate is a balancing act: too large and the updates overshoot and the
loss diverges; too small and training crawls. `0.05` is a reasonable middle value
for this tiny problem.

The training loop as a cycle:

```mermaid
graph TD
    A["forward: compute loss"] --> B["zero all p.grad"]
    B --> C["loss.backward(): fill p.grad"]
    C --> D["update: p.data -= lr * p.grad"]
    D --> A
```

Run it and you will see the loss fall from around `1` toward near `0`, and the
final predictions snap close to the XOR truth table `0, 1, 1, 0`.


## 12. Visualizing the graph

[femtograd/util.py](femtograd/util.py) renders the computation graph with
Graphviz, and [graph.py](graph.py) drives it. This is the picture in the README,
and it is the best way to build intuition. Each box shows a node's label, its
`data`, and its `grad`; the small circles are operations.

```python
from graphviz import Digraph


def draw_dot(root):
    dot = Digraph(format="svg", graph_attr={"rankdir": "LR"})
    nodes, edges = set(), set()

    def trace(v):
        if v not in nodes:
            nodes.add(v)
            for child in v._prev:
                edges.add((child, v))
                trace(child)

    trace(root)

    for n in nodes:
        uid = str(id(n))
        dot.node(
            name=uid,
            label="{ %s | data %.4f | grad %.4f}" % (n.label, n.data, n.grad),
            shape="record",
        )
        if n._op:
            dot.node(name=uid + n._op, label=n._op)
            dot.edge(uid + n._op, uid)

    for n1, n2 in edges:
        dot.edge(str(id(n1)), str(id(n2)) + n2._op)

    return dot
```

The `trace` function is the same recursive graph walk we saw in `backward()`,
collecting every reachable node and the edges between them. Then for each node it
draws a record-shaped box; if the node was produced by an operation (`n._op` is
non-empty) it also draws a little op-node and wires it in, so the picture clearly
separates "values" from "operations." `id(n)` gives each node a unique name for
Graphviz.

The driver in [graph.py](graph.py) trains the model, then runs a forward and
backward pass on a single labeled input and renders the result:

```python
x = [engine.Value(0, label="x0"), engine.Value(1, label="x1")]
pred = model(x)
pred.label = "out"
pred.backward()

util.draw_dot(pred).render("xor_graph", directory=".", format="png", quiet=True)
```

Open the resulting `xor_graph.png` and you can literally read the gradients off
every edge. Seeing the numbers flow backward through the picture is the moment
backprop stops being abstract.


## 13. Common pitfalls and subtleties

A collection of the things that bite people, several of which the engine's design
quietly handles for you.

- **Forgetting to zero gradients.** Covered above. Because of `+=` accumulation,
  you must reset `p.grad = 0` before each `backward()`, or gradients from previous
  steps contaminate the current update.

- **`=` instead of `+=` in `_backward`.** If you write `self.grad = out.grad`, any
  node reused on multiple paths gets only its *last* contribution, silently
  producing wrong gradients. Always accumulate.

- **Reusing a node.** The `+=` rule and the `visited` set in the topological sort
  together make node reuse correct and efficient: a shared node is computed once
  and its gradient contributions are summed. This is the multivariate chain rule in
  action.

- **`**` with a `Value` exponent.** `__pow__` assumes the exponent is a plain
  number, because it uses the power rule `n*x^(n-1)`. Differentiating `x^y` with
  respect to `y` needs logarithms and is not implemented. `x ** 2` is fine;
  `x ** y` where `y` is a `Value` is not supported.

- **In-place data updates do not rebuild the graph.** In the training loop,
  `p.data -= 0.05 * p.grad` changes the *number* inside a leaf, but the graph from
  the previous forward pass is now stale. That is fine here because we rebuild the
  whole graph from scratch each iteration when we recompute `loss`. The graph is
  *dynamic*: it is created anew on every forward pass. This is the same
  "define-by-run" model PyTorch uses.

- **Why scalars?** Real engines operate on tensors so that one node represents a
  whole array and the backward step is a matrix operation. The mathematics is
  identical; tensors are just a performance optimization. femtograd uses scalars so
  that every single multiply and add is visible as its own node.

- **Numerical gradient checking.** To debug any autodiff code, compare its analytic
  gradient against the finite-difference estimate
  `(f(x+h) - f(x-h)) / (2h)` for small `h`. If they disagree, a local derivative is
  wrong. This is how you would verify the `tanh` or `pow` backward functions.


## 14. Exercises

To check that you truly understand the engine, try these. Each is a small,
self-contained extension that exercises a part of the design.

1. **Add `exp`.** Implement `def exp(self)` with the forward value `e^x` and the
   correct `_backward`. Recall that `d/dx e^x = e^x`, so the local derivative is
   `out.data` itself. Verify with a numerical gradient check.

2. **Add `relu`.** Implement the ReLU activation `max(0, x)`. Its derivative is
   `1` where `x > 0` and `0` elsewhere. What should the gradient be exactly at
   `x = 0`? (Any convention works; explain your choice.)

3. **Derive and implement a real `tanh` from `exp`.** Build `tanh` out of `exp`,
   addition, and division rather than `math.tanh`, and confirm the engine still
   produces the same gradient. This proves the compositional point of section 5.

4. **Trace a fan-out by hand.** Take `x = Value(3.0)`, compute `y = x * x + x`, run
   `y.backward()`, and predict `x.grad` analytically (`dy/dx = 2x + 1 = 7`) before
   checking. Explain, in terms of the `+=` rule, why the engine arrives at `7` and
   not some smaller number.

5. **Build the topological order on paper** for `MLP(2, [2, 1])` evaluated on one
   input, and convince yourself that reversing it always processes a node only
   after every node that consumes it.

6. **Implement gradient clipping** in the training loop (cap each `p.grad` to a max
   absolute value) and observe its effect on training stability with a larger
   learning rate.


### Where to go next

You now understand reverse-mode automatic differentiation completely. The exact
same algorithm, scaled up to tensors and accelerated on GPUs, powers PyTorch,
JAX, and TensorFlow. When you write `loss.backward()` in PyTorch, it does precisely
what femtograd's `backward()` does: topologically sort a dynamically built graph,
seed the output gradient at `1`, and apply each operation's local backward rule in
reverse order. The only differences are scale and speed. The idea is the same nine
lines you have just read.
