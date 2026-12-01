// RUN: not eidolon %s | FileCheck %s
// RUN: not eidolon %s 2>&1 | FileCheck %s --check-prefix=ERROR

gpu.module @width {
  // Ephemeral. Until we make the width an unknown that is uniform across lanes
  // this test should fail. 
  // CHECK-LABEL:  @shuffle_up_vow_arg
  // ERROR: error: 'gpu.shuffle' op needs a constant width (temporary)
  func.func @shuffle_up_vow_arg(%x: f32, %offset: i32, %width: i32) -> (f32, i1) {
    %result, %valid = gpu.shuffle down %x, %offset, %width : f32
    return %result, %valid : f32, i1
  }
}