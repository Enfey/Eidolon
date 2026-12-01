//===----------------------------------------------------------------------===//
///
/// \file
/// Hardware validation for the test
/// tests/Lowering/GPUToNVVM/Shuffle/shuffle_up_operands.mlir and its lowering.
///
//===----------------------------------------------------------------------===//

#include <cstdint>
#include <cstdio>

constexpr uint32_t WIDTH  = 23;
constexpr uint32_t OFFSET = 4;

/// Executes `shfl.sync.up` (PTX) on the first `Width` lanes of one warp, with each lane 
/// sending 100 plus its lane number, and stores what each lane received and its 
/// along with the valid flag, directly representing the lowerered gpu.shuffle.
__global__ void shuffleUp(uint32_t maskAndClamp, uint32_t *received,
                          uint32_t *valid) {
  uint32_t lane = threadIdx.x;
  if (lane >= WIDTH)
    return;
  uint32_t memberMask = (1u << WIDTH) - 1; // lanes 0-22 (0x7FFFFF)
  uint32_t value = 100 + lane;             // To distinguish reads
  uint32_t result, isValid;
  asm volatile("{ .reg .pred q;\n\t"
               "shfl.sync.up.b32 %0|q, %2, %3, %4, %5;\n\t"
               "selp.u32 %1, 1, 0, q; }"
               : "=r"(result), "=r"(isValid)
               : "r"(value), "r"(OFFSET), "r"(maskAndClamp), "r"(memberMask));
  received[lane] = result;
  valid[lane] = isValid;
}

/// Runs `shuffleUp()` with `maskAndClamp` and prints the lanes whose result
/// differs with `gpu.shuffle up`'s semantics for the particular instance.
/// MLIR semantics mandate that lane k with OFFSET, that lane k must receive
/// k - 4's scalar with valid = true where k >= 4 and and valid = false otherwise.
static void check(const char *name, uint32_t maskAndClamp) {
  uint32_t *received, *valid;
  cudaMallocManaged(&received, 32 * sizeof(uint32_t));
  cudaMallocManaged(&valid, 32 * sizeof(uint32_t));
  shuffleUp<<<1, 32>>>(maskAndClamp, received, valid);
  cudaError_t error = cudaDeviceSynchronize();
  if (error != cudaSuccess) {
    printf("CUDA error: %s\n", cudaGetErrorString(error));
    return;
  }
  printf("%-4s mask_and_clamp=%u, wrong lanes:", name, maskAndClamp);
  int wrong = 0;
  // Technically isn't a source semantic but reading k outside WIDTH is UB
  for (uint32_t k = 0; k < WIDTH; ++k) {
    // Determine congruency between semantics
    bool canRead = k >= OFFSET;
    bool ok = canRead ? received[k] == 100u + k - OFFSET && valid[k] == 1
                         : valid[k] == 0;
    if (!ok) {
      printf(" %u", k);
      ++wrong;
    }
  }
  printf("%s\n", wrong ? "" : " none");
  cudaFree(received);
  cudaFree(valid);
}

int main() {
  cudaDeviceProp device;
  cudaGetDeviceProperties(&device, 0);
  int driver = 0, runtime = 0;
  cudaDriverGetVersion(&driver);
  cudaRuntimeGetVersion(&runtime);
  printf("%s, compute capability %d.%d, CUDA driver %d.%d, runtime %d.%d\n",
         device.name, device.major, device.minor, driver / 1000,
         driver % 1000 / 10, runtime / 1000, runtime % 1000 / 10);
  check("MLIR", 32 - WIDTH); // MLIR lowering mask_and_clamp
  check("zero", 0);          // Our derivation for mask_and_clamp
  return 0;
}