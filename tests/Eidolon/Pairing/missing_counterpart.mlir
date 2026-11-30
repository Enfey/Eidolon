// RUN: not eidolon %s --target=%S/Inputs/no_functions.mlir 2>&1 | FileCheck %s

// The target has gpu.module, but the corresponding function is missing as per Inputs/no_functions.mlir
// CHECK: error: no function named @kernels::@identity in the target
gpu.module @kernels {
  func.func @identity(%x: i32) -> i32 {
    return %x : i32
  }
}