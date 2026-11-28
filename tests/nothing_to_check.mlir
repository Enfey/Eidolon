// RUN: not eidolon %s 2>&1 | FileCheck %s

// CHECK: remark: function @outside_gpu_module is not lowered in the target, so it is not checked
// CHECK: error: nothing to check: the target lowers no function of the source
func.func @outside_gpu_module(%a: i32) -> i32 {
  func.return %a : i32
}