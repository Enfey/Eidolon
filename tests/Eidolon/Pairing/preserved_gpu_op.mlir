// RUN: not eidolon %s --target=%S/Inputs/preserved_gpu_op.mlir 2>&1 | FileCheck %s

// The target's function is an llvm.func, so it is not identical to the source,
// but it still contains the source's gpu.shuffle, thus it is not a lowered
// representation

// CHECK: remark: function @shuffles::@shuffle_xor is not lowered in the target, so it is not checked
// CHECK: error: nothing to check: the target lowers no function of the source
gpu.module @shuffles {
  func.func @shuffle_xor(%x: f32) -> f32 {
    %offset = arith.constant 1 : i32
    %width = arith.constant 32 : i32
    %result, %valid = gpu.shuffle xor %x, %offset, %width : f32
    return %result : f32
  }
}