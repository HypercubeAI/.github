# HypercubeAI

### Exploring the Boolean Hypercube as a Neural Computational Substrate

**HypercubeAI** is an experimental artificial intelligence ecosystem built around a fundamental architectural question:

> **Can a neural network maintain sparse, mathematically predictable connectivity while enabling information to traverse large networks through remarkably short paths?**

The Boolean hypercube offers an intriguing foundation for exploring this question.

Rather than designing connectivity separately for each neural architecture, HypercubeAI investigates whether a common mathematical topology can support multiple forms of neural computation, including convolutional networks, reservoir computing, associative memory, and predictive modeling.

The central hypothesis is that **network topology itself can contribute to computational efficiency, information propagation, and learning behavior**, potentially enabling neural architectures that balance sparse local computation with efficient global communication.

HypercubeAI is an ongoing research and engineering effort. Its purpose is not to claim superiority over conventional neural architectures, but to investigate where the distinctive properties of Boolean hypercube geometry offer measurable advantages.

---

## Why the Boolean Hypercube?

The Boolean hypercube combines two properties that make it particularly interesting for neural computation: **sparse connectivity and short communication paths**.

In an `n`-dimensional hypercube, `N = 2^n` vertices form a regular network in which each vertex has exactly `n` neighbors.

More importantly, the maximum shortest-path distance between any two vertices is also `n = log₂(N)`.

This creates a compelling combination of structural properties:

- **Sparse connectivity:** Each vertex connects to only `log₂(N)` neighbors.
- **Short communication paths:** Any two vertices are separated by at most `log₂(N)` edges.
- **Implicit topology:** Connections are calculated using bitwise XOR operations rather than stored adjacency structures.
- **Uniform geometry:** Every vertex has identical connectivity and equivalent structural properties.
- **Scalable organization:** Network size grows exponentially with dimension, while vertex degree and graph diameter grow logarithmically.

For perspective, a hypercube containing **1,048,576 vertices requires only 20 neighbors per vertex, yet no two vertices are more than 20 edges apart.**

### How Connectivity Works

Each vertex is identified by a binary address. Two vertices are immediate neighbors when their addresses differ by exactly one bit.

For example, in a four-dimensional hypercube:

```text
Vertex: 0000

Neighbors:
    0001
    0010
    0100
    1000
```

Every neighbor can be calculated by flipping a single bit:

```cpp
neighbor = vertex ^ (1 << dimension);
```

The shortest distance between any two vertices is simply the number of differing bits in their addresses, known as their **Hamming distance**.

These properties are mathematically guaranteed. Whether they translate into better learning, greater efficiency, or improved robustness is the question HypercubeAI seeks to investigate.

---

## One Geometry, Multiple Neural Architectures

HypercubeAI is not a single neural network.

It is a collection of experimental architectures exploring different ways to perform neural computation on the Boolean hypercube.

Some models learn their connections and transformations through backpropagation. Others use fixed recurrent networks to transform information before a smaller learned component interprets the result.

Still others investigate associative memory, geometric transformations, or predictive models.

Despite their differences, these projects share a common idea:

**The hypercube is not merely a container for data. Its topology is an integral part of the computation.**

The ecosystem currently explores five major areas:

- **Learned neural networks:** Trainable convolutional and locally connected architectures.
- **Reservoir computing:** Recurrent systems that transform and retain information over time.
- **Static-field processing:** Geometric and dynamical transformations of data without a natural time dimension.
- **Associative memory:** Networks that store, retrieve, or reshape patterns.
- **World modeling:** Learning how internal representations change in response to actions.

Each project approaches the same underlying geometry from a different computational perspective.

---

## Learned Neural Networks

### [HypercubeCNN](https://github.com/dliptak001/HypercubeCNN)

**Convolutional learning on the Boolean hypercube.**

Conventional convolutional neural networks operate on spatial grids, such as the rows and columns of an image.

HypercubeCNN replaces that grid with the vertices and edges of a Boolean hypercube.

Each convolutional layer applies shared, trainable weights to a vertex and its immediate neighbors. Because the neighborhood structure is identical throughout the hypercube, the same convolution operation can be applied at every vertex.

The network supports end-to-end training through backpropagation.

HypercubeCNN also serves as the learned readout for several other projects in the ecosystem.

This allows reservoir and preprocessing architectures to preserve hypercube geometry throughout their processing pipelines.

**Python package:** `hypercube-cnn`

### [HypercubeLCN](https://github.com/dliptak001/HypercubeLCN)

**A fully trainable, locally connected neural network.**

HypercubeLCN explores what happens when the hypercube itself becomes the trainable network.

Unlike architectures that use fixed reservoir weights, HypercubeLCN trains its connections directly.

Information moves through successive layers of vertex states, with learned transformations operating along the hypercube's edges.

The objective is to investigate whether structured, sparse connectivity can support effective deep learning without requiring dense connections between neurons.

**Python package:** `hypercube-lcn`

---

## Reservoir Computing

Reservoir computing separates neural computation into two stages:

1. A recurrent network transforms incoming information through its internal dynamics.
2. A trained readout interprets the resulting state.

The recurrent network, called the **reservoir**, typically uses weights that are initialized once and then held fixed.

This allows the reservoir to generate complex representations without requiring backpropagation through its recurrent connections.

HypercubeAI investigates how Boolean hypercube geometry can support this approach.

### [HypercubeESN](https://github.com/dliptak001/HypercubeESN)

**Echo-state reservoir computing with structured connectivity and explicit temporal memory.**

HypercubeESN places reservoir neurons on the vertices of a Boolean hypercube.

Each neuron communicates with its XOR-addressed neighbors and maintains a short history of its own previous states.

These per-neuron delay lines provide explicit access to past information, allowing the system to represent temporal relationships at different delays.

The reservoir weights remain fixed while a HypercubeCNN readout learns to interpret the resulting state.

Because both components operate on the same hypercube, the reservoir's output does not need to be remapped onto an unrelated geometry.

HypercubeESN explores the combination of:

- Sparse, deterministic recurrent connectivity.
- Nonlinear reservoir dynamics.
- Explicit temporal memory.
- Topology-preserving convolutional readout.

**Python package:** `hypercube-esn`

### Earlier Reservoir Experiments

Two earlier projects document the development of this research direction.

#### [HypercubeRC](https://github.com/dliptak001/HypercubeRC)

The original hypercube reservoir computing implementation.

This project has been renamed to HypercubeESN and is no longer maintained.

The final published version is `hypercube-rc 0.2.5`.

New development should use HypercubeESN.

#### [FractalHypercubeRC](https://github.com/dliptak001/FractalHypercubeRC)

An experiment in hierarchical reservoir computing.

This architecture placed smaller hypercube reservoirs inside the vertices of a larger hypercube, creating nested recurrent structures.

The hypothesis was that additional internal state would extend the reservoir's effective memory.

Experiments showed that the increased complexity did not provide enough improvement in memory retention to justify its computational cost.

The project was discontinued on May 14, 2026, but remains available as a documented negative result.

Negative results are an important part of the HypercubeAI research process: not every mathematically interesting architecture produces a practical advantage.

---

## Processing Static Data

Not all information arrives as a sequence.

Spectra, images, sensor measurements, and other high-dimensional observations often represent a complete field captured at a single moment.

Traditional reservoir computing is naturally suited to temporal data, where successive inputs drive the network through time.

HypercubeAI explores whether reservoir dynamics and geometric transformations can also produce useful representations of static data.

Three projects investigate complementary approaches.

Each places a fixed transformation stage before a small HypercubeCNN readout.

The shared design objective is to investigate whether the preprocessing stage can extract useful structure while keeping the learned readout simple.

### [HypercubeEtalon](https://github.com/dliptak001/HypercubeEtalon)

**Static-field transformation through antipodal geometry.**

Every vertex in a Boolean hypercube has a unique opposite vertex called its **antipode**.

The antipode is found by flipping every bit of the vertex's address.

HypercubeEtalon uses this relationship to transform a field through a reflection-like mixing operation between opposite vertices.

The transformed field is then passed to a small HypercubeCNN readout.

This project investigates whether the hypercube's global geometric symmetry can produce useful representations without requiring recurrent dynamics.

**Python package:** `hypercube-etalon`

### [HypercubeWTF](https://github.com/dliptak001/HypercubeWTF)

**Transforming static data through synthetic reservoir dynamics.**

HypercubeWTF approaches static data from a different perspective.

Instead of processing the input directly, it places the field onto a frozen hypercube reservoir and allows the reservoir to evolve through a short sequence of internal updates.

This creates a form of **synthetic time**.

The input itself does not change, but the reservoir's internal state evolves as information propagates through the hypercube.

After this evolution, a HypercubeCNN readout learns from the resulting state.

The central research question is whether nonlinear reservoir dynamics can reveal useful features in static data that are not readily available through direct feedforward processing.

**Python package:** `hypercube-wtf`

### [HypercubeCascade](https://github.com/dliptak001/HypercubeCascade)

**Combining geometric transformation with reservoir dynamics.**

HypercubeCascade brings the previous two approaches together.

Processing occurs in three stages:

1. HypercubeEtalon transforms the input through antipodal mixing.
2. A frozen hypercube reservoir evolves the transformed field through synthetic time.
3. A HypercubeCNN readout interprets the final state.

The objective is to investigate whether geometric preprocessing and nonlinear dynamics provide complementary benefits.

**Python package:** `hypercube-cascade`

---

## Associative Memory

Associative memory systems attempt to recover or transform information using previously stored patterns.

Unlike conventional classifiers, these systems are concerned with relationships between an input and a collection of learned or stored experiences.

HypercubeAI explores two different approaches to associative memory.

### [HypercubeHopfield](https://github.com/dliptak001/HypercubeHopfield)

**Pattern retrieval using modern Hopfield-style attention.**

HypercubeHopfield stores patterns and retrieves them using attention over neighborhoods defined by Hamming distance.

These neighborhoods, called **Hamming balls**, contain vertices within a specified number of bit changes from a central vertex.

The architecture investigates how associative retrieval can operate within the regular geometry of the Boolean hypercube.

**Python package:** `hypercube-hopfield`

### [HypercubeHopfield1984](https://github.com/dliptak001/HypercubeHopfield1984)

**Classical Hopfield dynamics for pattern shaping and reconstruction.**

This project revisits the graded-response Hopfield network introduced in 1984, adapting its dynamics to hypercube connectivity.

Each vertex maintains a continuous state, and weighted connections influence how the network evolves toward a stable configuration.

An input pattern is applied as a persistent external influence while the network settles.

The resulting state reflects a balance between the supplied input and previously stored patterns.

This produces behavior that differs from direct pattern retrieval:

- Familiar patterns tend to remain close to their original form.
- Damaged patterns can move toward previously stored representations.
- Unfamiliar patterns may be partially reshaped toward known patterns.

The distinction is intentional.

**HypercubeHopfield retrieves stored patterns. HypercubeHopfield1984 investigates how stored experience can reshape an incoming pattern.**

**Python package:** `hypercube-hopfield1984`

---

## Predictive World Modeling

### [HypercubeWorldModel](https://github.com/dliptak001/HypercubeWorldModel)

**Learning how internal representations change in response to actions.**

A world model attempts to predict how a system will evolve.

Rather than predicting directly from raw observations, HypercubeWorldModel works with compact internal representations called **latent codes**.

The architecture uses frozen hypercube reservoir encoders to transform observations into structured representations.

A portion of the resulting hypercube state is retained as the latent code.

A locally connected predictor then learns how that code changes when an action is applied.

The basic objective is:

**Given the current internal representation and an action, predict the next internal representation.**

This project explores whether hypercube-based representations can provide a useful foundation for learning system dynamics.

The core implementation has no third-party dependencies.

**Python package:** `hypercube-worldmodel`

---

## Research Data

### [HypercubeAIData](https://github.com/dliptak001/HypercubeAIData)

HypercubeAIData provides datasets used in experiments across the ecosystem.

Datasets are distributed as downloadable release assets rather than stored directly in the source repository.

The published `RamanSpectraLCOHard` dataset contains synthetic Raman spectroscopy data with known baseline and peak components.

It includes:

- **10,000 training spectra**
- **2,000 validation spectra**
- **2,048 data points per spectrum**
- Ground-truth baseline and peak information

These datasets support reproducible experiments involving spectral processing and neural architectures.

---

## Project Catalog

The following table provides a quick reference to the ecosystem.

| Project | Primary Purpose | Python Package |
|---|---|---|
| [HypercubeCNN](https://github.com/dliptak001/HypercubeCNN) | Hypercube convolutional neural network | `hypercube-cnn` |
| [HypercubeLCN](https://github.com/dliptak001/HypercubeLCN) | Fully trainable locally connected network | `hypercube-lcn` |
| [HypercubeESN](https://github.com/dliptak001/HypercubeESN) | Reservoir computing with temporal memory | `hypercube-esn` |
| [HypercubeRC](https://github.com/dliptak001/HypercubeRC) | Original reservoir implementation; superseded | `hypercube-rc` |
| [FractalHypercubeRC](https://github.com/dliptak001/FractalHypercubeRC) | Experimental hierarchical reservoirs; discontinued | — |
| [HypercubeEtalon](https://github.com/dliptak001/HypercubeEtalon) | Antipodal geometric transformation | `hypercube-etalon` |
| [HypercubeWTF](https://github.com/dliptak001/HypercubeWTF) | Synthetic-time reservoir processing | `hypercube-wtf` |
| [HypercubeCascade](https://github.com/dliptak001/HypercubeCascade) | Combined geometric and dynamical preprocessing | `hypercube-cascade` |
| [HypercubeHopfield](https://github.com/dliptak001/HypercubeHopfield) | Associative pattern retrieval | `hypercube-hopfield` |
| [HypercubeHopfield1984](https://github.com/dliptak001/HypercubeHopfield1984) | Associative pattern shaping | `hypercube-hopfield1984` |
| [HypercubeWorldModel](https://github.com/dliptak001/HypercubeWorldModel) | Predictive latent-state modeling | `hypercube-worldmodel` |
| [HypercubeAIData](https://github.com/dliptak001/HypercubeAIData) | Experimental datasets | — |

Each repository contains its own documentation, implementation details, and examples.

---

## Research Philosophy

HypercubeAI is guided by a simple principle:

**Explore what becomes possible when neural computation is built around a mathematically structured topology.**

The Boolean hypercube provides several attractive structural properties, but those properties alone do not guarantee better neural networks.

The research therefore focuses on understanding:

- How information propagates through sparse hypercube connectivity.
- How hypercube geometry influences learning and representation.
- Whether fixed reservoir dynamics can reduce training complexity.
- How different neural architectures can share a common computational geometry.
- Where hypercube-based approaches offer measurable advantages over conventional methods.

The ecosystem includes successful implementations, ongoing experiments, and documented negative results.

The goal is not to replace established neural architectures by assumption, but to discover where the Boolean hypercube offers a meaningful computational advantage.

---

## Getting Started

Each HypercubeAI project is maintained as an independent repository.

The primary implementations are written in C++, with Python packages available for many components.

For example:

```bash
pip install hypercube-cnn
pip install hypercube-esn
pip install hypercube-wtf
```

For installation instructions, API documentation, and working examples, visit the corresponding project repository.

### Suggested Starting Points

**Interested in neural network architectures?**

Start with [HypercubeCNN](https://github.com/dliptak001/HypercubeCNN).

**Interested in time-series processing or reservoir computing?**

Explore [HypercubeESN](https://github.com/dliptak001/HypercubeESN).

**Interested in unconventional approaches to static data?**

Investigate https://github.com/dliptak001/HypercubeWTF.

**Interested in associative memory?**

Begin with [HypercubeHopfield](https://github.com/dliptak001/HypercubeHopfield).

---

## Terminology

A few concepts appear throughout the ecosystem.

| Term | Meaning |
|---|---|
| **DIM** | Number of dimensions in the Boolean hypercube |
| **N** | Number of vertices, calculated as `2^DIM` |
| **Vertex** | A computational location identified by a binary address |
| **XOR** | Bitwise operation used to calculate neighboring vertices |
| **Hamming distance** | Number of differing bits between two vertex addresses |
| **Hamming ball** | Set of vertices within a specified Hamming distance |
| **Antipode** | The opposite vertex, obtained by flipping every address bit |
| **Etalon** | A transformation mixing values between antipodal vertices |
| **Reservoir** | A recurrent network with fixed internal weights |
| **Delay line** | Stored history of a vertex's previous states |
| **Readout** | A trained component that interprets network states |
| **Latent code** | A compact representation of input information |
| **Face** | A lower-dimensional subcube of a hypercube |
| **Shaper** | An associative system that moves an input toward stored patterns |

---

## Organization and Development

HypercubeAI is the umbrella name for this family of experimental neural computing projects.

The individual repositories are currently hosted under the [dliptak001 GitHub account](https://github.com/dliptak001).

This preserves existing repository URLs, build workflows, and package distribution metadata.

Each repository maintains its own issues, documentation, and development history.

The code repositories are released under the **Apache License 2.0**.

**Maintainer:** [David Liptak](https://github.com/dliptak001)

---

## Closing Perspective

The Boolean hypercube offers an unusual combination of properties:

**Sparse connections. Predictable geometry. Short paths across large networks.**

HypercubeAI explores what happens when these properties become the foundation of neural computation rather than incidental implementation details.

The work remains experimental, and many questions are still open.

But the underlying motivation is straightforward:

> **Can the geometry of a neural network become an advantage in how it learns, remembers, and processes information?**

That is the question driving HypercubeAI.
