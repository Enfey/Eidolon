// RUN: not eidolon %s --target=%S/Inputs/argument_i64.mlir 2>&1 | FileCheck %s

// CHECK: error: has different argument types from its source
gpu.module @arguments {
  func.func @identity_i32(%x: i32) -> i32 {
    return %x : i32
  }
}