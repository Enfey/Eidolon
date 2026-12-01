module {
  gpu.module @shuffles {
    llvm.func @shuffle_up_w_23_o_4_v_arg(%arg0: f32) -> !llvm.struct<(f32, i1)> attributes {llvm.emit_c_interface} {
      %0 = llvm.mlir.constant(4 : i32) : i32
      %1 = llvm.mlir.constant(23 : i32) : i32
      %2 = llvm.mlir.constant(1 : i32) : i32
      %3 = llvm.mlir.constant(-1 : i32) : i32
      %4 = llvm.mlir.constant(32 : i32) : i32
      %5 = llvm.sub %4, %1 : i32
      %6 = llvm.lshr %3, %5 : i32
      %zero = llvm.mlir.constant(0 : i32) : i32    // Clamp of zero much like shuffle_up_zero
      %smask = llvm.mlir.constant(255 : i32) : i32 // Restrict shuffle to first 8 lanes
      %7 = nvvm.shfl.sync up %smask, %arg0, %0, %zero {return_value_and_is_valid} : f32 -> !llvm.struct<(f32, i1)>
      %8 = llvm.extractvalue %7[0] : !llvm.struct<(f32, i1)>
      %9 = llvm.extractvalue %7[1] : !llvm.struct<(f32, i1)>
      %10 = llvm.mlir.poison : !llvm.struct<(f32, i1)>
      %11 = llvm.insertvalue %8, %10[0] : !llvm.struct<(f32, i1)>
      %12 = llvm.insertvalue %9, %11[1] : !llvm.struct<(f32, i1)>
      llvm.return %12 : !llvm.struct<(f32, i1)>
    }
    llvm.func @_mlir_ciface_shuffle_up_w_23_o_4_v_arg(%arg0: !llvm.ptr, %arg1: f32) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @shuffle_up_w_23_o_4_v_arg(%arg1) : (f32) -> !llvm.struct<(f32, i1)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, i1)>, !llvm.ptr
      llvm.return
    }
  }
}