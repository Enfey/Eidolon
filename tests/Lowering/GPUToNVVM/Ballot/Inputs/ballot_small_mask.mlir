gpu.module @ballots {
  llvm.func @ballot_i32(%arg0: i1) -> i32 attributes {llvm.emit_c_interface} {
    %0 = llvm.mlir.constant(-1 : i32) : i32
    %smask = llvm.mlir.constant(65535 : i32) : i32 // 0-15
    %1 = nvvm.vote.sync ballot %smask, %arg0 -> i32
    llvm.return %1 : i32
  }
  llvm.func @_mlir_ciface_ballot_i32(%arg0: i1) -> i32 attributes {llvm.emit_c_interface} {
    %0 = llvm.call @ballot_i32(%arg0) : (i1) -> i32
    llvm.return %0 : i32
  }
}


