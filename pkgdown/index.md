# faissR

Find the nearest neighbours of each observation, predict a response from
nearby observations or cluster a matrix with k-means. The same R interface
supports exact search and approximate indexes for larger collections.

## Find the nearest observations

Each row of `iris` describes one flower. Standardise the four measurements
so that a variable with a larger spread does not dominate the distances.
The result contains the row numbers of the neighbours and their distances.

```r
library(faissR)

x <- scale(as.matrix(iris[, 1:4]))
neighbours <- nn(x, k = 5, method = "exact", backend = "cpu", exclude_self = TRUE)
neighbours$indices[1:3, ]
```

The [introductory article](articles/faissR.html) compares exact and HNSW
searches. For prediction, start with [knn()](reference/knn.html).
For clustering, see [fast_kmeans()](reference/fast_kmeans.html).

## Choose a search method

Use [nn()](reference/nn.html) with exact search as a reference. When
evaluating an approximate index, hold out queries and compare the neighbours
it returns with an exact search of the same reference set. A recall target
guides parameter selection. Achieved recall depends on the data.

## Install and check the backend

The CPU build can use an installed FAISS library or build the bundled source.
GPU support depends on the method, the hardware and the libraries available
at installation. Follow the [installation guide](articles/installation.html),
then check [backend_info()](reference/backend_info.html) and
[nn_capabilities()](reference/nn_capabilities.html) on the target machine.

## Reuse neighbours for embedding

[fastEmbedR](https://tkcaccia.github.io/fastEmbedR/) provides t-SNE, UMAP
and graph clustering. The [benchmark guide](https://github.com/tkcaccia/fastEmbed-extra/tree/main/benchmarks)
describes which analyses reuse a saved neighbour graph and which include
search time.
