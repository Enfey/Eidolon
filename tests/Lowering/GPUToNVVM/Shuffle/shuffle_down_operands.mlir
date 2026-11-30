// RUN: eidolon %s | FileCheck %s
// RUN: not eidolon %s --target=%S/Inputs/shuffle_down_wide_mask.mlir | FileCheck %s --check-prefix=WIDEMASK

gpu.module @shuffles {
  // MLIR's own lowering.
  // CHECK-LABEL: @shuffle_down_w_23_o_4_v_arg
  // CHECK-NEXT:  on lanes 0-22: the target refines the source

  // Denotes a target whose member mask specifies a lane that is not permitted by source width.
  // WIDEMASK-LABEL: @shuffle_down_w_23_o_4_v_arg
  // WIDEMASK-NEXT:  on lanes 0-22: the target does not refine the source
  // WIDEMASK-NEXT:  the target can have undefined behaviour: the member mask of nvvm.shfl.sync names a lane that does not run the shuffle
  // WIDEMASK-NEXT:  at {{.*}}shuffle_down_wide_mask.mlir:13:12
  // WIDEMASK-NEXT:  example:
  // WIDEMASK-NEXT:  argument 0 (f32) {{.*}}
  // WIDEMASK-NOT:   can differ
  func.func @shuffle_down_w_23_o_4_v_arg(%x: f32) -> (f32, i1) {
    %offset = arith.constant 4 : i32
    %width = arith.constant 23 : i32
    %result, %valid = gpu.shuffle down %x, %offset, %width : f32
    return %result, %valid : f32, i1
  }
}