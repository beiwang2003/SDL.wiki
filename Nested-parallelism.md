In segment linking algorithm, hits in the lower module of a layer are compared with hits in its upper module of the same layer to create mini doublets. The number of layers are roughly 13,296. Some module has up 100 hits to compare with. In reality, the innermost layers (layer 1/2) will contain 30-40 hits. As we go further and further outside (layer 5/6), the number drops to 3-4. Then the mini-doublets in a layer are compared with the mini-doublets in its adjacent layers (up to 40) to create segments. The number of mini-doublets varies from layer to layer. We can have up to 100 mini-doublets in some layers. However, most layers contain much smaller number of mini-doubles. See here for [occupancy summary](http://uaf-10.t2.ucsd.edu/~bsathian/SDL/SDL_Occupancies_20200407/summaries/).

In the original design, we create 3D grid for both mini-doublet and segments creation kernels. In mini-doublet creation kernel, we assigns x dimension to cover all layers; y and z dimensions to cover all hits in the lower module and the upper module of each layer, respectively. In segment creation kernel, we flat all layers and the adjacent layers of each layer in one dimension to be covered by x dimension. We then assign y and z dimensions to cover the mini-doublets in two consecutive layers, respectively. For example:
***
dim3 nThreads(1,16,16);<br/>
dim3 nBlocks(((nLowerModules * MAX_CONNECTED_MODULES)  % nThreads.x == 0 ? (nLowerModules * MAX_CONNECTED_MODULES)/nThreads.x : (nLowerModules * MAX_CONNECTED_MODULES)/nThreads.x + 1),(N_MAX_MD_PER_MODULES % nThreads.y == 0 ? N_MAX_MD_PER_MODULES/nThreads.y : N_MAX_MD_PER_MODULES/nThreads.y + 1), (N_MAX_MD_PER_MODULES % nThreads.z == 0 ? N_MAX_MD_PER_MODULES/nThreads.z : N_MAX_MD_PER_MODULES/nThreads.z + 1));

The implementation details can be seen at version 7a69c in opt branch committed on Oct 8, 2020 (See [https://github.com/beiwang2003/SDL/commit/7a69c97a1ad6080231b4216f14f4004374e33f8e](here))
***

The problem in the original design is the number of threads in y and z dimensions will be as large as N_MAX_HITS_PER_MODULE or N_MAX_MD_PER_MODULE (e.g., 100). However, most of the threads will remain idle after being created since the actual hits and mini-doublets number in the modules are much smaller than the maximal limits.

CUDA 5.0 introduced dynamic/nested parallelism, where threads running on the device can launch kernels. This avoids unwanted threads being created, thus reduces associated overhead. In the segments linking GPU implementations, both mini-doublets creation and segments creation kernels could potentially benefit from dynamic/nested parallelism. We have thus introduce it to the code. In the outer level, we create a 1D block of single thread within a grid of the layer size. In the inner level, we create a 3D grid where x is equal to 1 (mini-doublets creation) or 40 (segments creation) and y and z are equal to the actual number of hits and mini-doublets. We see significant speed up in using dynamic parallelism for segments creation kernel while mini-doublets creation kernel does not benefit from it. See (see [performance comparison](https://docs.google.com/document/d/1-lCM8PMZZi_uOkCVv5xX4ctkp6domjlj_CXMMLGHOvQ/edit))

***
Outer level 1D grid for segments creation kernel:<br/>
int nThreads = 1;<br/>
int nBlocks = nLowerModules % nThreads == 0 ? nLowerModules/nThreads : nLowerModules/nThreads + 1;<br/>
Inner level 3D grid for segments creation kernel:<br/>
dim3 nThreads(1,16,16);<br/> 
dim3 nBlocks((nConnectedModules % nThreads.x == 0 ? nConnectedModules/nThreads.x : nConnectedModules/nThreads.x + 1), (nInnerMDs % nThreads.y == 0 ? nInnerMDs/nThreads.y : nInnerMDs/nThreads.y + 1), (N_MAX_MD_PER_MODULES % nThreads.z == 0 ? N_MAX_MD_PER_MODULES/nThreads.z : N_MAX_MD_PER_MODULES/nThreads.z + 1));<br/>
***


Notes:
1. nvprof does NOT support nested parallelism for GPU and CPU sampling and tracing, although it supports nested parallelism in GPU kernel profiling (e.g., nvprof --analysis-metrics). 
2. Nested parallelism in GPU kernel profiling only supported in CUDA 11.0 (See [here](https://docs.nvidia.com/cuda/profiler-users-guide/index.html#profiler-known-issues))
2. GPU kernel profiling does NOT consider the overhead of GPU page fault and memory transfer when using managed memory since the kernel has been replayed many times in kernel profiling.

In using nested parallelism and managed memory for mini-doublets creation kernel, we observe large performance variation (see [performance comparison](https://docs.google.com/document/d/1-lCM8PMZZi_uOkCVv5xX4ctkp6domjlj_CXMMLGHOvQ/edit)). It is not clear what caused the large performance variation. 

1. https://developer.nvidia.com/blog/a-cuda-dynamic-parallelism-case-study-panda/
2. https://developer.nvidia.com/blog/cuda-dynamic-parallelism-api-principles/