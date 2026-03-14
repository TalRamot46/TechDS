# Part B – Multiclass Logistic Regression

In this part of the assignment, you will implement **Multiclass Logistic Regression** from scratch.

You are given ** additional file** for this exercise:

- `**multiclass_logreg_exercise.py`** – a Python script containing the code skeleton for the exercise.

Your goal is to complete the missing parts of the implementation and train a classifier that predicts one of **five classes**.

## Task Description

The provided code generates a synthetic dataset consisting of **five classes** in a two-dimensional feature space.

Your task is to complete the implementation of a **multiclass logistic regression model** using NumPy.

Specifically, you are required to:

1. Implement the **softmax** function, which converts the model scores into class probabilities.
2. Implement the **gradient descent update step** for the model parameters.
3. Complete the **training loop** so that each iteration performs:
  - computation of the logits,
  - computation of the probabilities using softmax,
  - computation of the loss,
  - parameter update using gradient descent.
4. Train the model for several epochs and track the loss throughout training.
5. Plot the **loss curve** and verify that it decreases over time, as expected from a successful learning process.

## Learning Objective

The purpose of this part is to develop a deeper understanding of how **multiclass logistic regression** works, both mathematically and computationally.

In particular, this exercise is intended to help you understand:

- how raw model scores are transformed into probabilities,
- how cross-entropy loss is used for multiclass classification,
- how gradient descent updates the model parameters,
- and how to evaluate the learning process using the loss curve.

