In segment linking algorithm, hits in each lower module are compared with hits in its upper module to create mini doublets. The number of lower modules are roughly 13,296. Some module has up 100 hits to compare with. In reality, the innermost layers (layer 1/2) will contain 30-40 hits. As we go further and further outside (layer 5/6), the number drops to 3-4. Then mini-doublets in each module are compared with all mini-doublets in its connected module (up to 40) to create segments. Similarly, the number of mini-doublets varies from module to module, depending on their layer positions. We can have up to 100 mini-doublets in some modules. However, most modules contain much smaller number of mini-doubles. See here for [occupancy summary](http://uaf-10.t2.ucsd.edu/~bsathian/SDL/SDL_Occupancies_20200407/summaries/).

In the original design, we create 3D grid for both mini-doublet and segments. In mini-doublet creation, We assigns x dimension to cover the lower modules; y and z dimensions to cover the hits in each lower module and its associated upper module, respectively. In segment creation, we flat the lower module and its connected module in one dimension and assign to x. We then assign y and z dimensions to cover the mini-doublets in the inner lower module and outer lower module, respectively. For example:
***

``
dim3 nThreads(1,16,16);<br/>
dim3 nBlocks(((nLowerModules * MAX_CONNECTED_MODULES)  % nThreads.x == 0 ? (nLowerModules * MAX_CONNECTED_MODULES)/nThreads.x : (nLowerModules * MAX_CONNECTED_MODULES)/\
nThreads.x + 1),(N_MAX_MD_PER_MODULES % nThreads.y == 0 ? N_MAX_MD_PER_MODULES/nThreads.y : N_MAX_MD_PER_MODULES/nThreads.y + 1), (N_MAX_MD_PER_MODULES % nThreads.z == 0 ? \
N_MAX_MD_PER_MODULES/nThreads.z : N_MAX_MD_PER_MODULES/nThreads.z + 1));``

***

The problem in the original design is the number of threads in y and z dimensions will be as large as N_MAX_HITS_PER_MODULE/N_MAX_MD_PER_MODULE. However, most of them will remain idle after being created since the actual hits and mini-doublets number in the modules are much smaller than the maximal limits.

CUDA 5.0 introduced dynamic parallelism, where threads running on the device can launch kernels. This avoids unwanted threads being created, thus reduces associated overhead. In the segments linking GPU implementations, both mini-doublet creation and segment creation kernels could potentially benefit from dynamic parallelism. We have thus introduce it to the code. In the outer level, we create a 1D block of single thread within a grid of lower module size. In the inner level, we then retrieve the actual hits and mini-doublets numbers and create corresponding number of threads in the y and z dimensions.   