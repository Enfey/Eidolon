// RUN: eidolon %s | FileCheck %s

gpu.module @shuffles {
  // CHECK-LABEL: @shuffle_idx_w_23_vo_arg
  // CHECK-NEXT:  on lanes 0-22: the target refines the source
  func.func @shuffle_idx_w_23_vo_arg(%x: f32, %offset: i32) -> (f32, i1) {
    %width = arith.constant 23 : i32
    %result, %valid = gpu.shuffle idx %x, %offset, %width : f32
    return %result, %valid : f32, i1
  }

  // CHECK-LABEL: @shuffle_idx_w_32_vo_arg
  // CHECK-NEXT:  on lanes 0-31: the target refines the source
  func.func @shuffle_idx_w_32_vo_arg(%x: f32, %offset: i32) -> (f32, i1) {
    %width = arith.constant 32 : i32
    %result, %valid = gpu.shuffle idx %x, %offset, %width : f32
    return %result, %valid : f32, i1
  }
}