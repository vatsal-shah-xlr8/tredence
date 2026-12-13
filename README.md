# tredence

Reverse Auto diff self pruning neural network

## NumPy autodiff with parameter masking

This project implements Part 1 using NumPy and the Python standard library. Scikit-learn may be used only to load a standard dataset. It is not used here. The tests use small arrays to isolate derivative and optimizer behavior.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Autodiff

`Tensor` stores a read-only value, parent tensors, and a function that propagates an incoming gradient to its parents. `backward()` traverses the graph in reverse topological order and adds every gradient contribution to shared parents. It sums across axes that NumPy broadcast during the forward pass. Each call computes fresh contributions and accumulates them in `.grad`. A non-scalar output takes an explicit seed of the same shape. ReLU uses a derivative of zero at the origin.

`softmax_cross_entropy` takes a batch of logits and integer class IDs. It subtracts the maximum logit from each row before exponentiating and computes the loss in log space.

## Masking and momentum

A parameter's trainable leaf is used through `parameter.tensor()`. A false mask entry gives an effective value of zero and a zero derivative with respect to the underlying weight. `prune_to_sparsity` applies global magnitude pruning across the parameters passed to it.

Change masks between training steps. Each mask change or optimizer update creates a fresh leaf. Existing graphs keep their forward values and can backpropagate into their own leaves. Revival starts the weight at zero and clears its momentum before the next update. Momentum SGD tracks per-coordinate mask changes, including prune-and-revive cycles that happen between optimizer steps.
