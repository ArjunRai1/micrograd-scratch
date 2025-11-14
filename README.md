# Micrograd — Minimal Autograd Engine (Recreated)

This repo is a from-scratch implementation of **Andrej Karpathy’s Micrograd**, built to solidify the internal mechanics of autodiff(automatic differentiation). It provides a fully transparent scalar-based autograd engine where every operation, gradient flow and dependency is explicit. The goal isn't performance or scale, but clarity—understanding exactly how reverse-mode autodiff works at the lowest level.

## 🧩 What This Project Covers
- A custom `Value` class that builds a dynamic computational graph as operations occur  
- Manual implementation of reverse-mode backpropagation using topological graph traversal  
- Support for fundamental operations (add, multiply, power, tanh, etc.) with gradient propagation  
- A tiny neural network module (Neuron, Layer, MLP) built directly on top of the autograd core  

## 🎯 Why This Implementation Matters
Even with a strong understanding of neural networks, recreating autograd from scratch reveals how frameworks abstract graph construction, gradient accumulation and parameter updates. Micrograd offers a compact mental model of how PyTorch-style engines work internally — no boilerplate, no black boxes, and no hidden magic.

## 📖 Reference
Inspired by Andrej Karpathy’s original Micrograd tutorial.
