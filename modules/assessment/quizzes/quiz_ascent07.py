# Copyright 2026 Terrene Foundation
# SPDX-License-Identifier: Apache-2.0
"""ASCENT Module 7 — AI-Resilient Assessment Questions

Deep Learning
Covers: Linear regression as a neuron, hidden layers, activation functions,
        loss and initialisation, backpropagation, optimisers, CNNs, deep
        learning pipeline capstone
"""

QUIZ = {
    "module": "ASCENT07",
    "title": "Deep Learning",
    "questions": [
        # ── Lesson 1: Neural network foundations ─────────────────────────────
        {
            "id": "7.1.1",
            "lesson": "7.1",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "A student trains one neuron on flat prices with gradient descent. The loss "
                "rises from the first epoch, and after a few epochs it is infinite. The "
                "learning rate is 0.01 and the input is standardised. What is wrong?"
            ),
            "code": (
                "y_pred = w * x + b\n"
                "dw = sum(2 * (y_pred - y) * x) / n\n"
                "db = sum(2 * (y_pred - y)) / n\n"
                "\n"
                "w = w + lr * dw\n"
                "b = b + lr * db"
            ),
            "options": [
                (
                    "A) The loss must be divided by 2n instead of n. Without this, the gradient "
                    "has the wrong sign."
                ),
                (
                    "B) The learning rate is too high. With 0.000001 the same code would reach "
                    "the minimum."
                ),
                "C) The bias must not be updated, because it changes the target prices.",
                "D) The update adds the gradient. It must subtract: w = w - lr * dw.",
            ],
            "answer": "D",
            "explanation": (
                "The gradient points in the direction in which the loss grows. Gradient "
                "descent therefore steps the other way. With a plus sign the loss grows "
                "from the first step, and a smaller learning rate only makes it grow more "
                "slowly. Dividing by 2n changes the size of the gradient, not its sign."
            ),
            "learning_outcome": "Find a sign error in a gradient descent update",
        },
        {
            "id": "7.1.2",
            "lesson": "7.1",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You standardise the floor area and the price, and train one neuron with "
                "learning rate 0.1. After 10 epochs the weight is 0.536. The exact solution "
                "from least squares is 0.600. Each epoch removes 20% of the distance that "
                "is left. What is the best reading?"
            ),
            "options": [
                "A) The neuron has found a second minimum at 0.536 and cannot leave it.",
                "B) Training has not finished: about 11% of the distance is left.",
                "C) Least squares is wrong here, because it does not use a learning rate.",
                (
                    "D) The learning rate is too high, so the weight jumped over 0.600 and came "
                    "back."
                ),
            ],
            "answer": "B",
            "explanation": (
                "0.8 to the power of 10 is about 0.107, and 0.600 x (1 - 0.107) = 0.536. "
                "After 50 epochs almost nothing is left. The mean squared error of a linear "
                "model has only one minimum, so gradient descent and least squares agree if "
                "you train for long enough."
            ),
            "learning_outcome": (
                "Judge whether gradient descent has converged by comparing it with least "
                "squares"
            ),
        },
        {
            "id": "7.1.3",
            "lesson": "7.1",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "The same neuron is trained on the raw floor area, with values around 95 "
                "square metres. The learning rate is still 0.1. The loss is infinite after "
                "a few epochs. Why did standardising the input help?"
            ),
            "options": [
                (
                    "A) The gradient of w is multiplied by x. With x near 95, each step is far "
                    "too large."
                ),
                "B) A neuron can only take inputs between 0 and 1.",
                (
                    "C) Standardising removes the flats with unusual sizes, which caused the "
                    "problem."
                ),
                (
                    "D) Raw values make the loss negative, and gradient descent needs a "
                    "positive loss."
                ),
            ],
            "answer": "A",
            "explanation": (
                "The gradient of w is the mean of 2 x error x input. With standardised "
                "inputs the size of x is about 1. With raw inputs it is about 95, and the "
                "error in the prediction also grows with x, so the step can be thousands of "
                "times larger. Standardising changes the scale and removes no rows."
            ),
            "learning_outcome": "Explain why inputs are standardised before gradient descent",
        },
        # ── Lesson 2: Hidden layers and XOR ──────────────────────────────────
        {
            "id": "7.2.1",
            "lesson": "7.2",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "You train a single sigmoid neuron on the four XOR points. After 5,000 "
                "epochs it predicts about 0.5 for every point. What should you change?"
            ),
            "options": [
                (
                    "A) Train for 50,000 epochs, because XOR needs more time than other "
                    "problems."
                ),
                "B) Raise the learning rate, because the gradient is too small to see.",
                (
                    "C) Add a hidden layer, because no single straight line separates the two "
                    "classes."
                ),
                "D) Add more copies of the four points, because four rows are too few.",
            ],
            "answer": "C",
            "explanation": (
                "One neuron draws one straight line through the input square. In XOR, the "
                "points of each class lie on opposite corners, so every line puts at least "
                "one point on the wrong side. The safest answer for one neuron is then 0.5 "
                "everywhere. A hidden layer moves the points to new positions, and there "
                "one line is enough."
            ),
            "learning_outcome": "Recognise a problem that needs a hidden layer",
        },
        {
            "id": "7.2.2",
            "lesson": "7.2",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "In Exercise 2 you train the network with two hidden neurons twice, with "
                "different starting weights:\n"
                "\n"
                "  seed 1: loss 0.0006, outputs 0.00, 1.00, 1.00, 0.00\n"
                "  seed 0: loss 0.4234, outputs 0.00, 0.43, 1.00, 0.43\n"
                "\n"
                "With seed 0 the loss has hardly moved since epoch 1,000. What do you do?"
            ),
            "options": [
                (
                    "A) Keep training with seed 0, because the loss will reach 0.0006 in the "
                    "end."
                ),
                "B) Start again with other weights, because this start is stuck.",
                "C) Remove the hidden layer, because it does not work for XOR.",
                "D) Average the outputs of both runs, because the truth lies in the middle.",
            ],
            "answer": "B",
            "explanation": (
                "The targets are 0, 1, 1, 0. With seed 0 the network gets two of the four "
                "points nearly right and has no small step that improves the others. For "
                "this tiny network, about half of the seeds end like this. New starting "
                "weights solve it, and so does a wider hidden layer in many cases. That is "
                "why we fix a seed and say so."
            ),
            "learning_outcome": "Tell a stuck training run from an unfinished one",
        },
        {
            "id": "7.2.3",
            "lesson": "7.2",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "The XOR network has 2 inputs, 2 hidden neurons and 1 output: 9 trained "
                "values in total. You use 4 hidden neurons instead. How many values does "
                "the network train now?"
            ),
            "options": [
                "A) 13",
                "B) 18",
                "C) 17",
                "D) 12",
            ],
            "answer": "C",
            "explanation": (
                "The hidden layer has 2 x 4 = 8 weights and 4 biases. The output layer has "
                "4 weights and 1 bias. Together: 8 + 4 + 4 + 1 = 17. With 2 hidden neurons "
                "it is 4 + 2 + 2 + 1 = 9."
            ),
            "learning_outcome": "Count the weights and biases of a small network",
        },
        # ── Lesson 3: Activation functions ───────────────────────────────────
        {
            "id": "7.3.1",
            "lesson": "7.3",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "A ReLU neuron has z below zero for every row of the training data. Its "
                "output is always 0 and its weights no longer change. Which change gives "
                "this neuron a chance to learn again?"
            ),
            "options": [
                "A) Train for more epochs, because ReLU neurons learn slowly at first.",
                "B) Use a larger batch, so that the gradients of more rows are added up.",
                "C) Double all its weights and its bias, so that z becomes larger.",
                "D) Use GELU instead, because its gradient there is not zero.",
            ],
            "answer": "D",
            "explanation": (
                "For z below zero, the gradient of ReLU is exactly 0. Zero times anything "
                "is zero, so more epochs or more rows change nothing. This is called a dead "
                "neuron. Doubling the weights and the bias doubles z, which stays negative. "
                "GELU has a small gradient there, for example about -0.08 at z = -1, so the "
                "weights can move."
            ),
            "learning_outcome": "Explain the dead neuron problem and a way out",
        },
        {
            "id": "7.3.2",
            "lesson": "7.3",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "The gradient of the sigmoid function is at most 0.25. In a network with 10 "
                "sigmoid layers, the error signal is multiplied by such a gradient in every "
                "layer on its way back. What is the largest value that this product can "
                "have?"
            ),
            "options": [
                "A) About 0.000001, so the first layers hardly learn",
                "B) About 2.5, so the first layers learn fastest",
                "C) 0.025, so the first layers learn a little more slowly",
                "D) 0.25, because only the last layer counts",
            ],
            "answer": "A",
            "explanation": (
                "0.25 to the power of 10 is about 0.00000095. The weights also take part in "
                "the product, but this factor alone makes the signal tiny. This is the "
                "vanishing gradient problem. For z above zero, ReLU has a gradient of 1, so "
                "its factor does not shrink the signal."
            ),
            "learning_outcome": "Estimate how fast a gradient vanishes in a deep sigmoid network",
        },
        {
            "id": "7.3.3",
            "lesson": "7.3",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "A student writes the usual approximation of GELU. For z = 0 and z = 2 the "
                "results look plausible, but for z = -3 the function returns -0.0468 "
                "instead of -0.0036. Where is the mistake?"
            ),
            "code": (
                "def gelu(z):\n"
                "    inner = math.sqrt(2 / math.pi) * (z + 0.044715 * z**2)\n"
                "    return 0.5 * z * (1 + math.tanh(inner))"
            ),
            "options": [
                "A) The factor 0.5 must be 0.25 for negative numbers.",
                "B) The formula needs z ** 3 inside tanh, not z ** 2.",
                "C) tanh must be replaced by the sigmoid function.",
                "D) GELU must return exactly 0 for every negative number.",
            ],
            "answer": "B",
            "explanation": (
                "The approximation is 0.5 * z * (1 + tanh(sqrt(2 / pi) * (z + 0.044715 * z "
                "** 3))). A square is always positive, so for negative z it pushes in the "
                "wrong direction. For z = 2 the error is small (1.940 instead of 1.955) and "
                "easy to miss. Test an activation function with negative values too. A "
                "function that returns exactly 0 for negative numbers is ReLU, not GELU."
            ),
            "learning_outcome": "Test an activation function on negative inputs",
        },
        # ── Lesson 4: Loss and initialisation ────────────────────────────────
        {
            "id": "7.4.1",
            "lesson": "7.4",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "You train the same digit classifier twice. With mean squared error (MSE) "
                "the loss goes from 0.10 to 0.04. With cross-entropy it goes from 2.40 to "
                "0.45. A teammate says that MSE is better, because 0.04 is below 0.45. What "
                "do you answer?"
            ),
            "options": [
                "A) The losses have different scales. Compare the test accuracy.",
                (
                    "B) The teammate is right: the loss closer to zero belongs to the better "
                    "model."
                ),
                "C) Cross-entropy is better, because it fell by a larger number.",
                (
                    "D) Neither number is useful, because a loss can only be read before "
                    "training."
                ),
            ],
            "answer": "A",
            "explanation": (
                "MSE averages squared differences between numbers from 0 to 1, so it is "
                "small from the start. Cross-entropy uses the logarithm of the probability "
                "of the right class, and a random guess among 10 classes costs about 2.3. "
                "You cannot compare the two numbers, nor the size of the two falls. Use one "
                "measure for both models, such as test accuracy."
            ),
            "learning_outcome": "Compare models that were trained with different loss functions",
        },
        {
            "id": "7.4.2",
            "lesson": "7.4",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "A layer has 512 inputs and 256 outputs and is followed by ReLU. Which "
                "starting weights fit it best?"
            ),
            "options": [
                "A) He initialisation, with a standard deviation of 0.0884",
                "B) Xavier initialisation, with a standard deviation of 0.0510",
                "C) All weights 0, so that no neuron has an advantage",
                "D) He initialisation, with a standard deviation of 0.0625",
            ],
            "answer": "D",
            "explanation": (
                "He initialisation uses sqrt(2 / inputs) = sqrt(2 / 512) = 0.0625. It "
                "allows for the fact that ReLU sets about half of the values to zero. The "
                "value 0.0884 comes from using the 256 outputs by mistake. Xavier uses "
                "sqrt(2 / (inputs + outputs)) = 0.0510, and fits sigmoid or tanh. If all "
                "weights are 0, all neurons of a layer stay the same."
            ),
            "learning_outcome": "Choose and compute an initialisation for a ReLU layer",
        },
        {
            "id": "7.4.3",
            "lesson": "7.4",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "Between epoch 8 and epoch 12, the accuracy on the validation images stays "
                "at 92%, but the cross-entropy loss on the same images rises from 0.25 to "
                "0.60. What is the most likely reason?"
            ),
            "options": [
                (
                    "A) The accuracy is calculated wrongly, because it must fall when the loss "
                    "rises."
                ),
                "B) The learning rate is too small, so the weights no longer change.",
                "C) The model is more and more sure of its answers, also of the wrong ones.",
                "D) Cross-entropy always rises in later epochs, even if nothing is wrong.",
            ],
            "answer": "C",
            "explanation": (
                "Accuracy only asks whether the largest probability belongs to the right "
                "class. Cross-entropy also asks how large that probability is. If the model "
                "gives the right class 0.10, the loss for this image is 2.3; at 0.01 it is "
                "4.6. The accuracy is the same in both cases. A rising validation loss is "
                "an early sign of overfitting."
            ),
            "learning_outcome": "Explain how loss can rise while accuracy stays the same",
        },
        # ── Lesson 5: Backpropagation ────────────────────────────────────────
        {
            "id": "7.5.1",
            "lesson": "7.5",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "A tiny network computes h = relu(w1 * x) and y_hat = w2 * h. The loss is "
                "(y_hat - y) ** 2. With x = 2, w1 = 3, w2 = 0.5 and y = 1, what is the "
                "gradient of the loss with respect to w1?"
            ),
            "options": [
                "A) 24",
                "B) 2",
                "C) 12",
                "D) 4",
            ],
            "answer": "D",
            "explanation": (
                "Forward: h = 6 and y_hat = 3. Backward: the gradient of the loss with "
                "respect to y_hat is 2 x (3 - 1) = 4. Then the chain rule multiplies by w2 "
                "(0.5), by the gradient of ReLU (1, because w1 * x is above 0) and by x "
                "(2): 4 x 0.5 x 1 x 2 = 4. The value 24 is the gradient of w2: 4 x h."
            ),
            "learning_outcome": "Apply the chain rule through two layers",
        },
        {
            "id": "7.5.2",
            "lesson": "7.5",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You check your backpropagation against numerical gradients. The relative "
                "difference is 0.00000001 for the output layer W2, but 0.33 for the hidden "
                "layer W1. Where do you look for the mistake?"
            ),
            "options": [
                "A) In the forward pass, because every gradient depends on it",
                "B) In the loss function, because its gradient comes first",
                "C) In the step that carries the error back to the hidden layer",
                "D) In the numerical gradient, because it is only an approximation",
            ],
            "answer": "C",
            "explanation": (
                "The gradient of W2 is right. It uses the forward pass and the gradient of "
                "the loss, so both are right too. What is left is the part that only W1 "
                "uses: the multiplication by W2, the gradient of the activation function, "
                "and the inputs. A numerical gradient is not exact, but its error is far "
                "smaller than 0.33."
            ),
            "learning_outcome": "Use gradient checking to locate a mistake in backpropagation",
        },
        {
            "id": "7.5.3",
            "lesson": "7.5",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "The code below runs, and the loss even falls a little. Gradient checking "
                "shows that the hidden layer is wrong. What must change?"
            ),
            "code": (
                "d_out = y_hat - y\n"
                "W2 -= lr * h.T @ d_out\n"
                "d_hidden = (d_out @ W2.T) * h * (1 - h)\n"
                "W1 -= lr * x.T @ d_hidden"
            ),
            "options": [
                (
                    "A) Compute d_hidden before W2 is updated, because it needs the old "
                    "weights."
                ),
                "B) Multiply d_hidden by the learning rate before it is used.",
                "C) Use W2 without the transpose, because the error flows forward.",
                (
                    "D) Update W1 first, because the hidden layer comes first in the forward "
                    "pass."
                ),
            ],
            "answer": "A",
            "explanation": (
                "All gradients of one step belong to the same weights: those of the forward "
                "pass. Here W2 has already changed when d_hidden is computed. So compute "
                "all gradients first, and update all weights afterwards. Updating W1 before "
                "d_hidden exists is not possible."
            ),
            "learning_outcome": "Order the steps of backpropagation correctly",
        },
        # ── Lesson 6: Optimisers and scheduling ──────────────────────────────
        {
            "id": "7.6.1",
            "lesson": "7.6",
            "type": "context_apply",
            "difficulty": "advanced",
            "question": (
                "Two weights are trained with Adam and a learning rate of 0.001. In the "
                "very first step, the gradient of weight A is 5.0 and the gradient of "
                "weight B is 0.05. How far do the two weights move in this step?"
            ),
            "options": [
                "A) A moves by 0.005 and B by 0.00005.",
                "B) Both move by about 0.001.",
                "C) A moves by about 0.001 and B by about 0.00001.",
                "D) Neither moves, because Adam starts with averages of zero.",
            ],
            "answer": "B",
            "explanation": (
                "After the correction for the zero start, the first average of the "
                "gradients is the gradient itself, and the root of the average square is "
                "its size. Adam divides one by the other, which gives 1 for both weights. "
                "So both move by the learning rate. Plain gradient descent would give 0.005 "
                "and 0.00005. This is why Adam works well when gradients have very "
                "different sizes."
            ),
            "learning_outcome": "Compute the first step of Adam",
        },
        {
            "id": "7.6.2",
            "lesson": "7.6",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "A learning rate schedule has a warm-up of 100 steps, a maximum of 0.001 "
                "and 1,000 steps in total. After the warm-up it follows a cosine curve down "
                "to almost zero. What is the learning rate at step 50 and at the last step?"
            ),
            "options": [
                "A) 0.001, and then almost 0",
                "B) 0.0005, and then 0.001",
                "C) 0.0005, and then almost 0",
                "D) Almost 0, and then 0.0005",
            ],
            "answer": "C",
            "explanation": (
                "During the warm-up the rate rises in a straight line, so at half of the "
                "warm-up it is half of the maximum. At step 100 it reaches 0.001. Then the "
                "cosine curve takes it down: 0.000587 at step 500 and almost 0 at the end. "
                "Small steps at the start protect the untrained network, and small steps at "
                "the end help it to settle."
            ),
            "learning_outcome": "Read a learning rate schedule with warm-up and cosine decay",
        },
        {
            "id": "7.6.3",
            "lesson": "7.6",
            "type": "architecture_decision",
            "difficulty": "advanced",
            "question": (
                "In Exercise 6, SGD runs with a learning rate of 0.01 and Adam with 0.001. "
                'After five epochs the loss of Adam is lower. A student writes: "Adam is '
                'the better optimiser." How would you test this claim fairly?'
            ),
            "options": [
                "A) Tune the learning rate of each on validation data, then compare.",
                (
                    "B) Give both the same learning rate of 0.001, because then only the "
                    "optimiser differs."
                ),
                "C) Stop SGD after one epoch, because it needs fewer steps than Adam.",
                (
                    "D) Compare the training loss after the first batch, before the weights "
                    "differ."
                ),
            ],
            "answer": "A",
            "explanation": (
                "The result depends on the learning rate, and each optimiser has its own "
                "best value. The same number does not mean the same step size: Adam "
                "rescales every step, SGD does not. A fair test gives each one a fair "
                "chance to find its settings, repeats the runs with several seeds, and "
                "compares results on data that was not used for training."
            ),
            "learning_outcome": "Design a fair comparison of two optimisers",
        },
        # ── Lesson 7: CNNs ───────────────────────────────────────────────────
        {
            "id": "7.7.1",
            "lesson": "7.7",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "A grey image of 28 x 28 pixels goes through a convolution with a 3 x 3 "
                "kernel, no padding and a stride of 1. After that comes max pooling with a "
                "2 x 2 window and a stride of 2. How large is the result?"
            ),
            "options": [
                "A) 14 x 14",
                "B) 13 x 13",
                "C) 26 x 26",
                "D) 12 x 12",
            ],
            "answer": "B",
            "explanation": (
                "Without padding, the kernel fits into 28 - 3 + 1 = 26 positions in each "
                "direction. Pooling then keeps one value for every 2 x 2 window: 26 / 2 = "
                "13. With a padding of 1, the convolution keeps the 28 x 28 size, and "
                "pooling gives 14 x 14."
            ),
            "learning_outcome": "Compute the output size of convolution and pooling",
        },
        {
            "id": "7.7.2",
            "lesson": "7.7",
            "type": "context_apply",
            "difficulty": "intermediate",
            "question": (
                "A convolution layer has 32 filters of 3 x 3 on a grey image with one "
                "channel, and each filter has a bias. How many values does it train? "
                "Compare it with a dense layer from 784 pixels to 32 neurons."
            ),
            "options": [
                "A) 288, against 784 in the dense layer",
                "B) 25,088, about the same as in the dense layer",
                "C) 9,248, against 25,120 in the dense layer",
                "D) 320, against 25,120 in the dense layer",
            ],
            "answer": "D",
            "explanation": (
                "Each filter has 3 x 3 x 1 = 9 weights and one bias, so 32 x 10 = 320. The "
                "dense layer has 784 x 32 weights and 32 biases, which is 25,120. The "
                "convolution uses the same small filter at every place in the image. That "
                "saves weights, and a filter that finds an edge finds it anywhere."
            ),
            "learning_outcome": "Count the trained values of a convolution layer",
        },
        {
            "id": "7.7.3",
            "lesson": "7.7",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You train a CNN in PyTorch and try to export it with OnnxBridge:\n"
                "\n"
                "  success: False\n"
                "  onnx_status: skipped\n"
                "  error_message: Export not implemented for framework: pytorch\n"
                "\n"
                "What is the right next step?"
            ),
            "options": [
                'A) Pass framework="sklearn", so that the bridge accepts the model.',
                "B) Train the CNN for longer, because the bridge skips weak models.",
                "C) Export the model with the ONNX tools of PyTorch.",
                "D) Use the file that the bridge wrote and ignore the message.",
            ],
            "answer": "C",
            "explanation": (
                "OnnxBridge exports scikit-learn and LightGBM models, not PyTorch models. "
                'For PyTorch it reports "skipped" and writes no file. Always look at '
                "success before you use the result. Naming another framework does not "
                "change what the model is. In Exercise 7 the classifier is a scikit-learn "
                "network, and that is why its export works."
            ),
            "learning_outcome": "Read an export result and choose a suitable tool",
        },
        {
            "id": "7.7.4",
            "lesson": "7.7",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "This export stops with the error \"AttributeError: 'str' object has no "
                "attribute 'parent'\". What must change?"
            ),
            "code": (
                "bridge = OnnxBridge()\n"
                "result = bridge.export(\n"
                "    model=model,\n"
                '    framework="sklearn",\n'
                "    n_features=784,\n"
                '    output_path="fashion.onnx",\n'
                ")"
            ),
            "options": [
                "A) Add an await: await bridge.export(...)",
                'B) Rename the argument: path="fashion.onnx"',
                'C) Create the file first: open("fashion.onnx", "w")',
                'D) Pass a Path: output_path=Path("fashion.onnx")',
            ],
            "answer": "D",
            "explanation": (
                "OnnxBridge.export needs a pathlib.Path, because it creates the folder of "
                "the file with output_path.parent. A plain string has no such attribute. "
                "The function is not async, so an await would only add a second error. The "
                "other arguments are right: a scikit-learn model needs n_features."
            ),
            "learning_outcome": "Call OnnxBridge.export with the right argument types",
        },
        {
            "id": "7.7.5",
            "lesson": "7.7",
            "type": "output_interpret",
            "difficulty": "intermediate",
            "question": (
                "Your CNN uses dropout. At prediction time, the same image gets a slightly "
                "different answer in every call. What did you forget?"
            ),
            "options": [
                "A) To switch dropout off, in PyTorch with model.eval()",
                "B) To use the same random seed for every image",
                "C) To raise the dropout rate, so that fewer neurons take part",
                "D) To train until the answers no longer change",
            ],
            "answer": "A",
            "explanation": (
                "Dropout switches off random neurons during training, so that the network "
                "does not depend on single neurons. For prediction, all neurons must take "
                "part. A fixed seed would hide the problem: the answer would still come "
                "from a network with missing neurons."
            ),
            "learning_outcome": "Use dropout correctly in training and in prediction",
        },
        # ── Lesson 8: Capstone ───────────────────────────────────────────────
        {
            "id": "7.8.1",
            "lesson": "7.8",
            "type": "code_debug",
            "difficulty": "intermediate",
            "question": (
                "After training, a student promotes the new model version and gets "
                '"ValueError: Invalid stage: prod". What is the right call?'
            ),
            "code": (
                "await registry.promote_model(\n"
                '    name="fashion_mlp", version=1, target_stage="prod"\n'
                ")"
            ),
            "options": [
                'A) promote_model(name="fashion_mlp", version=1, target_stage="live")',
                'B) promote_model(name="fashion_mlp", version=1, target_stage="production")',
                'C) register_model(name="fashion_mlp", stage="production")',
                'D) promote_model(name="fashion_mlp", stage="prod", force=True)',
            ],
            "answer": "B",
            "explanation": (
                "ModelRegistry knows four stages: staging, shadow, production and archived. "
                "register_model has no stage argument: every new version starts in staging. "
                "If version 2 goes to production later, the registry moves version 1 to "
                "archived."
            ),
            "learning_outcome": "Promote a model version with a valid stage",
        },
        {
            "id": "7.8.2",
            "lesson": "7.8",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                'You train with EvalSpec(metrics=["accuracy"], min_threshold={"accuracy": '
                "0.85}). The result shows an accuracy of 0.81. What do you find in the "
                "registry?"
            ),
            "options": [
                "A) A new version in staging, marked with a warning",
                "B) No new version, because the model missed the threshold",
                "C) A new version in production, because training finished",
                "D) The previous version, retrained on the new data",
            ],
            "answer": "B",
            "explanation": (
                "TrainingPipeline registers a model only if it meets min_threshold. Here "
                "result.threshold_met and result.registered are both False. This is a "
                "simple quality gate. Do not lower the threshold just to get a version: "
                "first find out why the model is weaker than you expected."
            ),
            "learning_outcome": "Use min_threshold as a quality gate",
        },
        {
            "id": "7.8.3",
            "lesson": "7.8",
            "type": "code_debug",
            "difficulty": "advanced",
            "question": (
                "The capstone serves its model with InferenceServer. A student writes the "
                "code below and gets a TypeError. How does InferenceServer find the model?"
            ),
            "code": (
                'server = InferenceServer(model_path="fashion.pkl", port=8000)\n'
                "server.start()"
            ),
            "options": [
                'A) It gets the ONNX file: InferenceServer(onnx_path="fashion.onnx")',
                "B) It gets the trained object: InferenceServer(model=model)",
                "C) It finds the newest .pkl file in the folder where it is started.",
                "D) It gets the registry: InferenceServer(registry, cache_size=4)",
            ],
            "answer": "D",
            "explanation": (
                'InferenceServer works on top of ModelRegistry. warm_cache(["fashion_mlp"]) '
                "loads the model before the first request, and predict(model_name=..., "
                "features={...}) returns the prediction and the time it took. There is no "
                "model_path, port or start(). To offer the function over the network, "
                "register a handler with Nexus."
            ),
            "learning_outcome": "Connect InferenceServer to ModelRegistry",
        },
        {
            "id": "7.8.4",
            "lesson": "7.8",
            "type": "output_interpret",
            "difficulty": "advanced",
            "question": (
                "You compare the ONNX file of a scikit-learn classifier with the original "
                "model:\n"
                "\n"
                "  result = bridge.validate(model, onnx_path, sample_input)\n"
                "  valid: False, max_diff: 1.0\n"
                "\n"
                "What does a max_diff of 1.0 mean here?"
            ),
            "options": [
                "A) All rows match, because 1.0 means 100%.",
                "B) The probabilities differ by 1%, which is normal after an export.",
                "C) At least one row got another class, so do not use the file yet.",
                "D) The ONNX file is one version older than the model.",
            ],
            "answer": "C",
            "explanation": (
                "For a classifier, validate compares the predicted class numbers. A "
                "difference of 1.0 means that the two models chose neighbouring class "
                "numbers for at least one row. Small rounding differences can cause this "
                "when two classes are almost equally likely. Look at the rows that differ "
                "before you decide."
            ),
            "learning_outcome": "Interpret the validation of an exported model",
        },
    ],
}

if __name__ == "__main__":
    for q in QUIZ["questions"]:
        print(f"\n{'=' * 60}")
        print(f"[{q['id']}] ({q['type']}) — Lesson {q['lesson']}  [{q['difficulty']}]")
        print(f"{'=' * 60}")
        print(q["question"])
        if q.get("code"):
            print(f"\n```python\n{q['code']}\n```")
        for opt in q["options"]:
            print(f"  {opt}")
        print(f"\nAnswer: {q['answer']}")
