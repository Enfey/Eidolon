// RUN: not eidolon %s --target=%S/Inputs/result_width_i64.mlir 2>&1 | FileCheck %s --check-prefix=WIDTH
// RUN: not eidolon %s --target=%S/Inputs/result_count_struct.mlir 2>&1 | FileCheck %s --check-prefix=COUNT

gpu.module @results {
  // WIDTH: error: returns result 0 as 64 bits, yet the source returns it as 32 bits
  
  // COUNT: error: returns 2 scalars, yet the source returns 1 scalars
  func.func @identity_i32(%x: i32) -> i32 {
    return %x : i32
  }
}