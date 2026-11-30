gpu.module @results {
  llvm.func @identity_i32(%arg0: i32) -> !llvm.struct<(i32, i32)> {
    %0 = llvm.mlir.poison : !llvm.struct<(i32, i32)>
    %1 = llvm.insertvalue %arg0, %0[0] : !llvm.struct<(i32, i32)>
    %2 = llvm.insertvalue %arg0, %1[1] : !llvm.struct<(i32, i32)>
    llvm.return %2 : !llvm.struct<(i32, i32)>
  }
}