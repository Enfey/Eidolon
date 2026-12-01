// RUN: not eidolon --solver-timeout=1 %s | FileCheck %s --check-prefix=TIMEOUT

// TIMEOUT-LABEL: @shuffle_down_w_23_vo_arg
// TIMEOUT-NEXT:  on lanes 0-22: unknown: solver gave up
gpu.module @shuffles {
  func.func @shuffle_down_w_23_vo_arg(%x: f32, %offset: i32) -> (f32, i1) {
    %width = arith.constant 23 : i32
    %result, %valid = gpu.shuffle down %x, %offset, %width : f32
    return %result, %valid : f32, i1
  }
}