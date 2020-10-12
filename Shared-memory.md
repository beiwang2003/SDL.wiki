We use atomicAdd function to prevent race condition in finding the correct memory location to write mini-doublets, segments and triplets information. Since atomicAdd in global memory could be expensive, we explore its usage in shared memory. 

In mini-doublets creation kernel, we request a dynamic shared memory of size `blocksize*(3*sizeof(unsigned int)+sizeof(short)+9*sizeof(float))` in bytes. We then assign them to the variables for mini-doublets within the kernel:

`extern __shared__ int shared_buffer[];`<br/>
`unsigned int *hitInd_s = (unsigned int*)shared_buffer;`<br/>
`unsigned int *lowerModuleInd_s = (unsigned int*)&hitInd_s[2*blocksize]; //note: (unsigned int*)shared_buffer[2*blocksize] leads memory corruption`<br/>
`float *dz_s = (float *)&hitInd_s[3*blocksize];`<br/>
`float *dphi_s = (float *)&dz_s[blocksize];`<br/>
`float *dphichange_s = (float *)&dz_s[2*blocksize];`<br/>
`float *shiftedX_s = (float *)&dz_s[3*blocksize];`<br/>
`float *shiftedY_s = (float *)&dz_s[4*blocksize];`<br/>
`float *shiftedZ_s = (float *)&dz_s[5*blocksize];`<br/>
`float *noShiftedDz_s = (float *)&dz_s[6*blocksize];`<br/>
`float *noShiftedDphi_s = (float *)&dz_s[7*blocksize];`<br/>
`float *noShiftedDphiChange_s = (float *)&dz_s[8*blocksize];`<br/>
`short *pixelModuleFlag_s = (short *)&noShiftedDphiChange_s[blocksize];`<br/>

Within the kernel, we create two int variables in shared memory, e.g.,  `__shared__ int mMDcount_s; __shared__ int mdIndex_s;`. `mMDcount_s` is for counting the number mini-doublets in a block while `mdIndex_s` is the index for storing in a block. The mini-doublets in a block are first stored in the shared memory. All mini-doublets in a block then are stored in global memory. This approach can help to 1) reduce the number of atomicAdd function calls to global memory 2) ensure coalesced access to the global memory when writing the mini-doublets information. 

The shared memory implementation can be found in [here](https://github.com/beiwang2003/SDL/commit/a0e2a49add5eefecdbf7c997f1ba134fdff986a5)
Note, the shared memory approach does not lead to performance improvement for mini-doublets creation kernel since the number of mini-doublets created is very small compared with the total number of threads. It could be useful for segments and triplets creation kernels. 