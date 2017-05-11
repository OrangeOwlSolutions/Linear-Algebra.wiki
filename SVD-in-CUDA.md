The calculation of the [Singular Value Decomposition](https://en.wikipedia.org/wiki/Singular_value_decomposition) (SVD) of a matrix is at the basis of many computations and approaches in applied science. One example is the [regularized solution of linear systems of equations](http://web.eecs.umich.edu/~aey/recent/regular.pdf). Another is [Principal Component Analysis](https://en.wikipedia.org/wiki/Principal_component_analysis). 

Many times, the applications requiring the SVD calculation deal with large matrices and/or request the SVD computation in an iterative process. Fortunately, the SVD can be quickly computed in CUDA using the routines provided in the ```cuSOLVER``` library. Below, we provide few representative examples relevant in common situations.

Before proceeding further, two points to remember:

* ```gesvd``` routines assume ```Nrows >= Ncols```. Of course, the case ```Nrows < Ncols``` can be dealt with by matrix transposition, for example by ```cublas<t>geam()```;
* column major ordering is assumed.

1. [SVD of a real matrix](https://github.com/OrangeOwlSolutions/Linear-Algebra/wiki/SVD-of-a-real-matrix).
2. [Singular values computation only of a real matrix](https://github.com/OrangeOwlSolutions/Linear-Algebra/wiki/Singular-values-computation-only-of-a-real-matrix).
3. [Singular values computation only of a complex matrix](https://github.com/OrangeOwlSolutions/Linear-Algebra/wiki/Singular-values-computation-only-of-a-complex-matrix).