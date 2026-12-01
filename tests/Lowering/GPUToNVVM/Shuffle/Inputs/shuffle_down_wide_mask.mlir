module {
  gpu.module @shuffles {
    llvm.func @shuffle_down_w_23_o_4_v_arg(%arg0: f32) -> !llvm.struct<(f32, i1)> attributes {llvm.emit_c_interface} {
      %0 = llvm.mlir.constant(4 : i32) : i32
      %1 = llvm.mlir.constant(23 : i32) : i32
      %2 = llvm.mlir.constant(1 : i32) : i32
      %3 = llvm.mlir.constant(-1 : i32) : i32
      %4 = llvm.mlir.constant(32 : i32) : i32
      %5 = llvm.sub %4, %1 : i32
      %6 = llvm.lshr %3, %5 : i32
      %7 = llvm.sub %1, %2 : i32
      %wmask = llvm.mlir.constant(16777215 : i32) : i32 // Lanes 0-23
      %8 = nvvm.shfl.sync down %wmask, %arg0, %0, %7 {return_value_and_is_valid} : f32 -> !llvm.struct<(f32, i1)>
      %9 = llvm.extractvalue %8[0] : !llvm.struct<(f32, i1)>
      %10 = llvm.extractvalue %8[1] : !llvm.struct<(f32, i1)>
      %11 = llvm.mlir.poison : !llvm.struct<(f32, i1)>
      %12 = llvm.insertvalue %9, %11[0] : !llvm.struct<(f32, i1)>
      %13 = llvm.insertvalue %10, %12[1] : !llvm.struct<(f32, i1)>
      llvm.return %13 : !llvm.struct<(f32, i1)>
    }
    llvm.func @_mlir_ciface_shuffle_down_w_23_o_4_v_arg(%arg0: !llvm.ptr, %arg1: f32) attributes {llvm.emit_c_interface} {
      %0 = llvm.call @shuffle_down_w_23_o_4_v_arg(%arg1) : (f32) -> !llvm.struct<(f32, i1)>
      llvm.store %0, %arg0 : !llvm.struct<(f32, i1)>, !llvm.ptr
      llvm.return
    }
  }
}