# HypercubeAI

### Exploring the Boolean Hypercube as a Neural Computational Substrate

**HypercubeAI** is an experimental artificial intelligence ecosystem built around a fundamental architectural question:

> **Can a neural network maintain sparse, mathematically predictable connectivity while enabling information to traverse large networks through remarkably short paths?**

The Boolean hypercube offers an elegant mathematical foundation for exploring this question.

In an `n`-dimensional hypercube, `N = 2^n` vertices are connected through a regular topology in which each vertex has exactly `n` neighbors. Connections are determined directly from binary vertex addresses using bitwise XOR operations, eliminating the need to explicitly store the graph's connectivity.

Most importantly, the maximum shortest-path distance between any two vertices is only `n = log₂(N)`.

This creates a compelling combination of structural properties:

- **Sparse connectivity:** Each vertex connects to only `log₂(N)` neighbors.
- **Short communication paths:** Any two vertices are separated by at most `log₂(N)` edges.
- **Implicit topology:** Neighbor relationships are calculated using inexpensive bitwise operations rather than stored adjacency structures.
- **Uniform geometry:** Every vertex has identical connectivity and equivalent structural properties.
- **Scalable organization:** Network size grows exponentially with dimension, while vertex degree and graph diameter grow logarithmically.

For perspective, a hypercube containing **1,048,576 vertices requires only 20 neighbors per vertex, yet no two vertices are more than 20 edges apart.**

HypercubeAI investigates whether these mathematical properties can provide a useful foundation for neural computation.

Rather than treating the hypercube as a specialized component of one neural network, the ecosystem explores it as a **shared computational substrate** supporting multiple learning paradigms, including convolutional neural networks, reservoir computing, recurrent dynamics, associative memory, and predictive modeling.

The central hypothesis is that **network topology itself can contribute to computational efficiency, information propagation, and learning behavior**, potentially enabling neural architectures that balance sparse local computation with efficient global communication.

HypercubeAI is an ongoing research and engineering effort. Its purpose is not to claim superiority over conventional neural architectures, but to investigate where the distinctive properties of Boolean hypercube geometry offer measurable advantages.

## Learned networks

[HypercubeCNN](https://github.com/dliptak001/HypercubeCNN) is a convolutional network on the cube. Each channel is a field of N values. At every vertex a layer applies one shared set of taps, the vertex itself and its DIM neighbors, and the stack trains by backpropagation. The reservoirs and the static-field libraries use this network as their readout, so the learned part of those models speaks the same geometry as the stage in front of it. The Python package is [`hypercube-cnn`](https://pypi.org/project/hypercube-cnn/).

[HypercubeLCN](https://github.com/dliptak001/HypercubeLCN) runs a deep network along the same edges and trains every weight. A field goes in, a stack of fields is written on the same vertices, and a field comes out. The cube is the whole model. The frozen-front-end libraries hold a random hypercube fixed and train a thin head. This one trains the cube. The Python package is [`hypercube-lcn`](https://pypi.org/project/hypercube-lcn/).

## Reservoirs for signals in time

[HypercubeESN](https://github.com/dliptak001/HypercubeESN) is an echo-state network on the cube. Each vertex carries a short delay line of its own past, and each update gathers from the single-bit-flip neighbors. A lag the model has to remember is one slice of that line. The reservoir weights are drawn once and held fixed. HypercubeCNN reads the resulting field on the same vertices. The Python package is [`hypercube-esn`](https://pypi.org/project/hypercube-esn/).

[HypercubeRC](https://github.com/dliptak001/HypercubeRC) is the reservoir computer this line started from. It has been renamed to HypercubeESN. The last published package is `hypercube-rc` 0.2.5, and the repository is no longer maintained. New work starts at HypercubeESN.

[FractalHypercubeRC](https://github.com/dliptak001/FractalHypercubeRC) replaced each vertex of a 3-dimensional cube with another cube of the same shape, nested to a depth from 1 to 5, with coupling in both directions between parent and child. The hypothesis was that the extra state inside each neuron would lengthen memory. Stacking sub-reservoirs deepened that state and did not lengthen the effective memory horizon enough to justify the cost. The repository was sunset on 14 May 2026 and is kept as a buildable record of that result.

## Static fields

Spectra, sensor frames, and images arrive as one field, with no time axis of their own. Three libraries put a frozen hypercube stage in front of a small HypercubeCNN. Each one is aiming at a front end strong enough that the readout can stay a single convolutional layer, one channel, with no pooling.

[HypercubeEtalon](https://github.com/dliptak001/HypercubeEtalon) mixes the field by one reflection between each vertex and its antipode, the vertex at the opposite corner of the cube, and passes that field to the readout. The Python package is [`hypercube-etalon`](https://pypi.org/project/hypercube-etalon/).

[HypercubeWTF](https://github.com/dliptak001/HypercubeWTF) drives a short synthetic orbit on a frozen reservoir and passes only the end state to the readout. The Python package is [`hypercube-wtf`](https://pypi.org/project/hypercube-wtf/).

[HypercubeCascade](https://github.com/dliptak001/HypercubeCascade) runs the two stages in order. The etalon mixes the field, the reservoir drives a short synthetic orbit on that mix, and the same thin readout maps the end state. The Python package is [`hypercube-cascade`](https://pypi.org/project/hypercube-cascade/).

## Associative memory

[HypercubeHopfield](https://github.com/dliptak001/HypercubeHopfield) stores patterns explicitly and retrieves them with softmax attention inside a Hamming ball on the cube. The ball is a set of XOR masks around the vertex. The Python package is [`hypercube-hopfield`](https://pypi.org/project/hypercube-hopfield/).

[HypercubeHopfield1984](https://github.com/dliptak001/HypercubeHopfield1984) is Hopfield's 1984 graded network on the same graph. Each vertex holds a floating-point state, each edge a weight held between −1 and 1, and a settled state lies strictly between those bounds, the range of tanh. The caller shows the network a pattern. The pattern is the state the settle starts from, and it stays applied as a current for the whole settle. The weights pull toward stored experience. The current pulls toward the pattern. The state that comes back is the balance of those two pulls. A pattern the memory knows returns nearly as it arrived. A damaged one returns repaired toward its stored form. An unfamiliar one moves toward the nearest stored pattern by an amount that measures how familiar it is. The project names the job directly: a shaper, not a recall. Clean retrieval from a fragment belongs to HypercubeHopfield. The Python package is [`hypercube-hopfield1984`](https://pypi.org/project/hypercube-hopfield1984/).

## A world model

[HypercubeWorldModel](https://github.com/dliptak001/HypercubeWorldModel) learns how a latent code moves when an action is applied. Two frozen reservoir encoders sit on cubes of different sizes. The view encoder reads a field on the larger cube and keeps one face of it, the first 2ᵏ vertices for a k smaller than DIM, as the code of that field. A locally connected predictor learns the step from the code, under an action, to the next code. The core has no third-party dependencies. The Python package is [`hypercube-worldmodel`](https://pypi.org/project/hypercube-worldmodel/).

## Data

[HypercubeAIData](https://github.com/dliptak001/HypercubeAIData) holds no source. The datasets ship as zip files on the repository's releases. The published set, RamanSpectraLCOHard, is Raman spectra with a ground-truth baseline and a separated peak component: 10,000 training spectra and 2,000 validation spectra, each 2,048 points long. The spectroscopy work in the family reads an unpacked copy of that release.

## Catalog

| Library | What it is | Python package |
|---------|------------|----------------|
| [HypercubeCNN](https://github.com/dliptak001/HypercubeCNN) | Shared-weight convolution on the cube | [`hypercube-cnn`](https://pypi.org/project/hypercube-cnn/) |
| [HypercubeLCN](https://github.com/dliptak001/HypercubeLCN) | The same edges, with every weight trained | [`hypercube-lcn`](https://pypi.org/project/hypercube-lcn/) |
| [HypercubeESN](https://github.com/dliptak001/HypercubeESN) | Echo-state reservoir with a per-vertex delay line | [`hypercube-esn`](https://pypi.org/project/hypercube-esn/) |
| [HypercubeRC](https://github.com/dliptak001/HypercubeRC) | The earlier reservoir, renamed to HypercubeESN; final package 0.2.5 | [`hypercube-rc`](https://pypi.org/project/hypercube-rc/) |
| [FractalHypercubeRC](https://github.com/dliptak001/FractalHypercubeRC) | Nested reservoirs; a published negative result, sunset 14 May 2026 | — |
| [HypercubeEtalon](https://github.com/dliptak001/HypercubeEtalon) | One antipodal reflection, then a thin CNN readout | [`hypercube-etalon`](https://pypi.org/project/hypercube-etalon/) |
| [HypercubeWTF](https://github.com/dliptak001/HypercubeWTF) | A short synthetic orbit, then a thin CNN readout | [`hypercube-wtf`](https://pypi.org/project/hypercube-wtf/) |
| [HypercubeCascade](https://github.com/dliptak001/HypercubeCascade) | Etalon, then synthetic orbit, then a thin CNN readout | [`hypercube-cascade`](https://pypi.org/project/hypercube-cascade/) |
| [HypercubeHopfield](https://github.com/dliptak001/HypercubeHopfield) | Modern Hopfield retrieval on a Hamming ball | [`hypercube-hopfield`](https://pypi.org/project/hypercube-hopfield/) |
| [HypercubeHopfield1984](https://github.com/dliptak001/HypercubeHopfield1984) | The 1984 graded Hopfield network, used as a shaper | [`hypercube-hopfield1984`](https://pypi.org/project/hypercube-hopfield1984/) |
| [HypercubeWorldModel](https://github.com/dliptak001/HypercubeWorldModel) | Frozen encoders and a predictor of the code under an action | [`hypercube-worldmodel`](https://pypi.org/project/hypercube-worldmodel/) |
| [HypercubeAIData](https://github.com/dliptak001/HypercubeAIData) | Datasets for the family, served as release assets | — |

## The organization

HypercubeAI is the name on this page and the name the repositories already use for the family. The product repositories are published under [dliptak001](https://github.com/dliptak001), so clone URLs, workflows, and package metadata stay on the account where they were released. Issues and discussions live on each repository. The code repositories are released under the Apache License 2.0.

Maintainer: [David Liptak](https://github.com/dliptak001).

## Definitions

| Symbol / term | Meaning |
|---------------|---------|
| DIM | Dimension of the Boolean hypercube. A vertex address is DIM bits long. |
| N | Number of vertices. N = 2ᵈⁱᵐ. |
| vertex | One site on the cube, named by a DIM-bit address. |
| XOR | Bitwise exclusive or. Flipping one bit of an address steps to a neighbor. |
| Hamming distance | The number of bits in which two addresses differ. |
| Hamming ball | The vertices within a chosen Hamming distance of a center. |
| antipode | The opposite corner of the cube. Every bit of the address is flipped. |
| etalon | A mix that reflects a field between each vertex and its antipode. |
| reservoir | A recurrent network whose weights are drawn once and then held fixed. |
| delay line | One vertex's own recent past, kept so a chosen lag can be read directly. |
| readout | The trained map from a field on the cube to the target. |
| k | Dimension of the face kept as a latent code. Smaller than DIM. |
| 2ᵏ | Length of that code. |
| face | A subcube. The latent code is one face of the view cube. |
| shaper | The settle returns the input pulled part of the way toward what has been stored. |
