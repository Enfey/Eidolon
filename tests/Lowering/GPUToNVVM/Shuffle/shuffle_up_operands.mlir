// RUN: not eidolon %s | FileCheck %s
// RUN: eidolon %s --target=%S/Inputs/shuffle_up_zero.mlir | FileCheck %s --check-prefix=ZERO
// RUN: not eidolon %s --target=%S/Inputs/shuffle_up_small_mask.mlir | FileCheck %s --check-prefix=MASK

// Corresponding files in Inputs/ are lowered instances of functions that appear here, with
// the operands of nvvm.shfl.sync altered.
gpu.module @shuffles {
  // MLIR's actual lowering via `convert-gpu-to-nvvm`, with 32 - width set as mask_and_clamp 
  // in nvvm.shfl.sync. The target is validated in hardware_validation/shfl_up_operands.
  // CHECK-LABEL: @shuffle_up_w_23_o_4_v_arg
  // CHECK-NEXT:  on lanes 0-22: the target does not refine the source
  // CHECK-NEXT:  result 0 (f32) can differ on lanes 4-12
  // CHECK-NEXT:  example for lane 4 (first recorded difference):
  // CHECK-NEXT:  argument 0 (f32) {{.*}}
  // CHECK-NEXT:  source {{.*}}
  // CHECK-NEXT:  target {{.*}}
  // CHECK-NEXT:  result 1 (i1) can differ on lanes 4-12

  // 0 set as mask_and_clamp in nvvm.shfl.sync. Satisfies both PTX and MLIR's semantics for the clamp.
  // ZERO-LABEL: @shuffle_up_w_23_o_4_v_arg
  // ZERO-NEXT:  on lanes 0-22: the target refines the source

  // MASK-LABEL: @shuffle_up_w_23_o_4_v_arg
  // MASK-NEXT:  on lanes 0-22: the target does not refine the source
  // MASK-NEXT:  the target can have undefined behaviour: a lane outside the member mask runs nvvm.shfl.sync
  // MASK-NEXT:  at {{.*}}shuffle_up_small_mask.mlir:13:12
  // MASK-NEXT:  example:
  // MASK-NEXT:  argument 0 (f32) {{.*}}
  // MASK-NEXT:  result 0 (f32) can differ on lanes 12-22
  func.func @shuffle_up_w_23_o_4_v_arg(%x: f32) -> (f32, i1) {
    %offset = arith.constant 4 : i32
    %width = arith.constant 23 : i32
    %result, %valid = gpu.shuffle up %x, %offset, %width : f32
    return %result, %valid : f32, i1
  }
}