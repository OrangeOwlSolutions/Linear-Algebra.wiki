The calculation of the [Singular Value Decomposition](https://en.wikipedia.org/wiki/Singular_value_decomposition) (SVD) of a matrix is at the basis of many computations and approaches in applied science. One example is the [regularized solution of linear systems of equations](http://web.eecs.umich.edu/~aey/recent/regular.pdf). Another is [Principal Component Analysis](https://en.wikipedia.org/wiki/Principal_component_analysis). 

Many times, the applications requiring the SVD calculation deal with large matrices and/or request the SVD computation in an iterative process. Fortunately, the SVD can be quickly computed in CUDA using the routines provided in the ```cuSOLVER``` library. Below, we provide few representative examples relevant in common situations.

Before proceeding further, two points to remember:

* ```gesvd``` routines assume ```Nrows >= Ncols```. Of course, the case ```Nrows < Ncols``` can be dealt with by matrix transposition, for example by ```cublas<t>geam()```;
* column major ordering is assumed.

# 1. SVD of a real matrix
The full example is contained in the [SVD.cu](https://github.com/OrangeOwlSolutions/Linear-Algebra/blob/master/SVD/SVD.cu) file. 

The first step towards SVD calculation in CUDA is to initialize the ```cuSOLVER```, as is required for any other routine of the ```cuSOLVER``` library:

	cusolverDnHandle_t solver_handle;
	cusolverDnCreate(&solver_handle);

The second step is to allocate the buffer space required by the SVD calculation routine:

	cusolveSafeCall(cusolverDnDgesvd_bufferSize(solver_handle, Nrows, Ncols, &work_size));
	double *work;	gpuErrchk(cudaMalloc(&work, work_size * sizeof(double)));

The buffer space dimension is calculated by ```cusolverDnDgesvd_bufferSize```.

The third step is the final SVD calculation:

	cusolveSafeCall(cusolverDnDgesvd(solver_handle, 'A', 'A', Nrows, Ncols, d_A, Nrows, d_S, d_U, Nrows, d_V, Ncols, work, work_size, NULL, devInfo));
	int devInfo_h = 0;	gpuErrchk(cudaMemcpy(&devInfo_h, devInfo, sizeof(int), cudaMemcpyDeviceToHost));
	if (devInfo_h != 0) std::cout << "Unsuccessful SVD execution\n\n";
