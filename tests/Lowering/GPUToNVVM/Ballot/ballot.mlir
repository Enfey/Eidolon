// RUN: eidolon %s | FileCheck %s

gpu.module @ballots {
  // CHECK-LABEL: @ballot_i32
  // CHECK-NEXT:  on lanes 0-31: the target refines the source
  func.func @ballot_i32(%predicate: i1) -> i32 {
    %result = gpu.ballot %predicate : i32
    return %result : i32
  }

  // CHECK-LABEL: @ballot_i64
  // CHECK-NEXT:  on lanes 0-31: the target refines the source
  func.func @ballot_i64(%predicate: i1) -> i64 {
    %result = gpu.ballot %predicate : i64
    return %result : i64
  }
}