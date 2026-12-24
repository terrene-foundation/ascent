# ASCENT07 — Deep Learning

_Deep learning moves feature engineering inside the model. From single neurons to CNNs._

| Attribute     | Value                                                          |
| ------------- | -------------------------------------------------------------- |
| Certificate   | Advanced (first module)                                        |
| Position      | 7 / 10                                                         |
| Scaffolding   | ~30% (structure + imports given, most implementation stripped) |
| Prerequisites | Foundation Certificate (M1-M6)                                 |
| Time          | ~32 contact hours (8 exercises × 4h)                           |
| Quiz          | `modules/assessment/quizzes/quiz_ascent07.py`                  |

## Learning Outcomes

On completing M7 a student can:

1. Implement linear regression as a single-neuron network, explain forward pass, MSE loss, and gradient descent
2. Build a multi-layer perceptron that solves XOR and visualise its decision boundary
3. Compare activation functions (Sigmoid, ReLU, GELU), explain gradient flow and dead-neuron failure modes
4. Apply loss functions (CrossEntropy) with Xavier vs He initialisation, diagnose vanishing gradients
5. Implement backpropagation from scratch with gradient checking
6. Compare optimisers (SGD, momentum, Adam) with learning rate scheduling (cosine annealing, warm restarts)
7. Compute convolution and pooling by hand, explain dropout, train an MLP image classifier, and export it to ONNX via `OnnxBridge`
8. Ship an end-to-end DL pipeline: data → train → register → export → serve

## Lesson Inventory

| #   | Lesson                     | Theory                                                           | Kailash SDK                                                          | Exercise                                         |
| --- | -------------------------- | ---------------------------------------------------------------- | -------------------------------------------------------------------- | ------------------------------------------------ |
| 7.1 | Neural Network Foundations | Linear regression as neuron, forward pass, MSE, gradient descent | Manual implementation, `ModelVisualizer`                             | Linear regression as single-neuron network       |
| 7.2 | Hidden Layers & XOR        | Multi-layer perceptron, decision boundaries, depth vs width      | `ModelVisualizer` for decision boundaries                            | Hidden layers solving XOR                        |
| 7.3 | Activation Functions       | Sigmoid vs ReLU vs GELU, gradient flow, dead neurons             | `ModelVisualizer.training_history()`                                 | Activation function comparison                   |
| 7.4 | Loss & Initialisation      | CrossEntropy, Xavier vs He init, vanishing gradients             | Manual implementation, `ModelVisualizer`                             | Loss functions with weight initialisation        |
| 7.5 | Backpropagation            | Chain rule, computational graph, gradient checking               | Manual implementation                                                | Backprop from scratch with gradient checking     |
| 7.6 | Optimisers & Scheduling    | SGD, momentum, Adam, cosine annealing, warm restarts             | Manual implementation, `ModelVisualizer`                             | Optimiser comparison with LR scheduling          |
| 7.7 | CNNs                       | Convolution, pooling, dropout, architectures, ONNX export        | `OnnxBridge` (`export`, `validate`)                                  | Convolution by hand, MLP classifier, ONNX export |
| 7.8 | DL Pipeline Capstone       | End-to-end: data → train → register → export → serve             | `TrainingPipeline`, `ModelRegistry`, `OnnxBridge`, `InferenceServer` | Full DL pipeline with production serving         |

## Datasets

All data is synthetic unless noted (see `datasets.md`, "What is committed today"):

- `ascent07/hdb_resale_sample` (2,000 flat sales, 7.1)
- `ascent07/synthetic_spirals` (500 points, 7.2)
- `ascent07/mnist_sample` (3,000 images, 7.3-7.6)
- `ascent07/fashion_mnist_sample` (3,000 images, 7.7 and 7.8)

## Kailash Surface Area

| Package      | Floor     | Used for                                                                                |
| ------------ | --------- | --------------------------------------------------------------------------------------- |
| `kailash`    | `>=2.8.5` | `ConnectionManager` for stored models                                                   |
| `kailash-ml` | `>=0.9.0` | `TrainingPipeline`, `ModelRegistry`, `OnnxBridge`, `InferenceServer`, `ModelVisualizer` |

M7 is deliberately framework-light until 7.7-7.8. The teaching strategy is **manual implementation → framework wrapper**: students build backprop from scratch in 7.5, then hand the whole thing to `TrainingPipeline` in 7.8 and see how the framework packages what they just built.

## Pedagogy Notes

- **Feature Engineering Spectrum: Architecture-Driven stage.** M7 is the module where students learn that neural networks move feature engineering _inside the model_. The convolution filter IS the feature engineer. Make this explicit in 7.7's framing.
- **Manual first, framework second**: 7.1-7.6 require hand-rolled implementations so students understand what `TrainingPipeline` is doing for them in 7.8. This is a deliberate inversion of the engine-first principle — it holds ONLY for DL teaching, where from-scratch intuition is load-bearing.
- **OnnxBridge contract**: `export(output_path=Path(...))` requires `pathlib.Path`, not `str`. This is explicit in the exercise, and in `frameworks.md` § OnnxBridge.

## Active Deferrals

See `deferrals.md` § D1 for M7's raw `torch` imports. Manual backprop teaching requires touching tensors directly; framework-first does not mean framework-only when the pedagogical goal is "understand what's under the hood."

Scope guard: Torch-via-scratch exercises are the ONLY remaining torch usage in the curriculum. New DL exercises MUST use `TrainingPipeline` + `OnnxBridge`.

## Prerequisites for downstream modules

- M8 depends on 7.7's convolution intuition for attention visualisation
- M10 depends on 7.8's training pipeline patterns for alignment training

## Source of Truth

See `workspaces/curriculum/briefs/expanded-curriculum-v5.md` § Module 7.
