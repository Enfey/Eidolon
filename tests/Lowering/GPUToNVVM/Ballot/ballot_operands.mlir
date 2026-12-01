// RUN: eidolon %s | FileCheck %s
// RUN: not eidolon %s --target=%S/Inputs/ballot_small_mask.mlir | FileCheck %s --check-prefix=MASK

gpu.module @ballots {
  // MLIR's own lowering.
  // CHECK-LABEL: @ballot_i32
  // CHECK-NEXT:  on lanes 0-31: the target refines the source

  // A member mask specified in NVVM that names lanes 0 to 15 whilst all 32 lanes execute
  // the ballot. Lanes 16 to 31 run it outside the mask, and the target gives 0 for
  // their bits. We know this to never occur for NVVM via ballot.mlir, but we demonstrate
  // the UB condition regardless; this test ever failing would suggest a glaring issue
  // in upstream MLIR.
  // condition.
  // MASK-LABEL: @ballot_i32
  // MASK-NEXT:  on lanes 0-31: the target does not refine the source
  // MASK-NEXT:  the target can have undefined behaviour: a lane outside the member mask runs nvvm.vote.sync
  // MASK-NEXT:  at {{.*}}ballot_small_mask.mlir:5:10
  // MASK-NEXT:  example:
  // MASK-NEXT:  argument 0 (i1) {{.*}}
  // MASK-NEXT:  result 0 (i32) can differ on lanes 0-31
  func.func @ballot_i32(%predicate: i1) -> i32 {
    %result = gpu.ballot %predicate : i32
    return %result : i32
  }
}