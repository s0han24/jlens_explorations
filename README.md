# Understanding Mech Interp Through J-Lens

This repository contains my explorations of the various tools used for Mech Interp with the short term goal of Replicating the J-Lens on smaller models from scratch. I have the compute to comfortably run forward and backward passes on models with upto 8 billion parameters which is much smaller than the models that have been shown to replicate the J-Space (At least as far as I know, it has been replicated for Qwen3 27B as part of a well known public review of Anthropic's paper). I would expect much noisier results with clean replication only on a select few cases given that the models are simply less capable. You wouldn't expect the global workspace of an orange cat to make as much sense as that of a human, right?

## Setup
Dependencies are managed with [uv](https://docs.astral.sh/uv/) (Python 3.11, Apple Silicon for mlx/MPS):

```bash
uv sync                                     # create .venv from uv.lock
uv run python backward_capacity_bench.py    # run a script
```

For the notebooks, select the `.venv` kernel in VS Code/Jupyter.

## Understanding TransformerLens
`hooked_transformer_tutorial.ipynb` is a notebook I generated to give me some of the most relevant features of TransformerLens that I can play around with.

Notably, I didn't see a way to leverage the library to help with calculating Jacobians i.e. $\frac{\partial h_j}{\partial h_i}$ where $h_i$ and $h_j$ are $d_\text{model}$ sized vectors, either the residual stream at different points or some MLP outputs, etc(for J-Lens we just need to have this for the residual stream). Obviously, using Autograd to get the gradients(without running backward because that will just give me the gradient of loss w.r.t. a parameter which is not what I want) and doing the matrix multiplications myself is an option but for prototyping I would rather not.

Since I'm on a mac(M2 16GB RAM) using mlx and mlx_lm instead of torch lets me work with bigger models(shared memory etc etc).

After some introspection, I understand that you can find the vector jacobian product(vjp) for arbitrary functions as long as inputs and outputs are parameters that haven't been detached from the computation graph(`loss.backward()` should be using something of this form, I don't know why didn't catch that before). So while this doesn't give jacobians(which makes sense because the memory usage would then be quadratic instead of the linear usage to store a vjp instead of the completely unnecessary bulky jacobian), it gives me a way to evaluate arbitrary products of vector with jacobian so just using the standard basis should give me the full jacobian. mlx has this too which is what I worked out in the latter part of `mlx_tutorial.ipynb`. While there are a crazy number of repeated operations involved, the code is easier to understand(and debug) so it works for a prototype.




