gpu.module @results {
  llvm.func @identity_i32(%arg0: i32) -> i64 {
    %0 = llvm.mlir.constant(0 : i64) : i64
    llvm.return %0 : i64
  }
}