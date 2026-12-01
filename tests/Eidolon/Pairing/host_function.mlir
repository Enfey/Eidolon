// RUN: eidolon %s 2>&1 | FileCheck %s

// This file will be extended to denote a realistic host function and 
// corresponding GPU kernel once the appropriate support for gpu.return implemented.

// CHECK: remark: function @host is not lowered in the target, so it is not checked
func.func @host(%x: f32) -> f32 {
  return %x : f32
}

gpu.module @shuffles {
  // CHECK-LABEL: @shuffle_down_w_23_o_4_v_arg
  // CHECK-NEXT:  on lanes 0-22: the target refines the source
  func.func @shuffle_down_w_23_o_4_v_arg(%x: f32) -> f32 {
    %offset = arith.constant 4 : i32
    %width = arith.constant 23 : i32
    %result, %valid = gpu.shuffle down %x, %offset, %width : f32
    return %result : f32
  }
}
