# HypercubeAI

Machine learning on the Boolean hypercube. The libraries here share one graph: a cube whose edges are computed by XOR, with floating-point values living on the vertices. Each repository is a C++ core. Where a wheel is published, there is a Python SDK beside it. The code is in the public repositories of [David Liptak](https://github.com/dliptak001). This page is the map of that work.

## The cube

A Boolean hypercube of dimension DIM has N = 2ᵈⁱᵐ vertices. A vertex is a DIM-bit address. The neighbor along one axis is the address that differs in that single bit, which is the address XOR a one-bit mask. Every vertex has DIM neighbors. The longest shortest path on the graph, its diameter, is DIM, so a local wiring still reaches any vertex in a handful of hops. The edge list is never stored. The same DIM builds the same graph in C++ and in Python.

That neighborhood is the wiring for the whole family. A convolution taps it with one shared set of weights. A locally connected network trains a separate weight on every edge. A reservoir gathers over it. A Hopfield network attends inside the Hamming ball grown from it.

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
| N | Number of vertices on the cube. N = 2ᵈⁱᵐ. |
| 2ᵈⁱᵐ | Two raised to DIM. The vertex count. |
| vertex | One site on the cube, named by a DIM-bit address. |
| XOR | Bitwise exclusive or. The neighbor along one axis is the vertex address XOR a mask with one bit set. |
| diameter | The longest shortest path between two vertices. On this cube it equals DIM. |
| Hamming distance | The number of bits in which two addresses differ. |
| Hamming ball | The set of vertices within a chosen Hamming distance of a center. HypercubeHopfield attends inside this set. |
| antipode | The vertex whose address is the bitwise complement of a given vertex: the opposite corner of the cube. |
| etalon | The mixing stage in HypercubeEtalon and HypercubeCascade. It reflects a field between each vertex and its antipode. |
| reservoir | A recurrent network whose weights are drawn once and then held fixed. |
| delay line | In HypercubeESN, the short record of one vertex's own past states. A lag is one entry in that record. |
| readout | The trained map from a field on the cube to the target. In this family it is usually a small HypercubeCNN. |
| softmax attention | Retrieval by a normalized exponential over stored patterns. HypercubeHopfield computes it inside a Hamming ball. |
| k | In HypercubeWorldModel, the dimension of the face kept as the latent code. k is smaller than DIM. |
| 2ᵏ | Length of that code: the first 2ᵏ vertices of the view cube. |
| face | A subcube. The k-face used as the code is the set of vertices whose addresses fit in k bits. |
| shaper | The job of HypercubeHopfield1984. The settle returns the input pulled part of the way toward stored experience. |
| HypercubeCNN | Shared-weight convolutional network on the cube, and the usual trained readout in the family. |
| HypercubeLCN | Locally connected network on the cube. Every edge weight trains. |
| HypercubeESN | Echo-state reservoir on the cube, with a delay line at each vertex and a HypercubeCNN readout. |
| HypercubeRC | The predecessor of HypercubeESN. Renamed, and no longer maintained. |
| FractalHypercubeRC | Nested echo-state reservoirs on a 3-dimensional cube. Published as a negative result. |
| HypercubeEtalon | Static-field model whose frozen stage is one antipodal reflection. |
| HypercubeWTF | Static-field model whose frozen stage is a short synthetic reservoir orbit. |
| HypercubeCascade | Static-field model that runs the etalon and then the synthetic orbit. |
| HypercubeHopfield | Modern Hopfield network with attention restricted to a Hamming ball. |
| HypercubeHopfield1984 | Hopfield's 1984 graded network on the cube, used as a shaper. |
| HypercubeWorldModel | World model: frozen reservoir encoders and a locally connected predictor of the latent code under an action. |
| HypercubeAIData | Dataset releases for the family. The published set is RamanSpectraLCOHard. |
| RamanSpectraLCOHard | 10,000 training and 2,000 validation Raman spectra, 2,048 points each, with baseline and peak files. |
| dliptak001 | The GitHub account that holds the public repositories. |
| Apache License 2.0 | The license of the code repositories. |
