add_mlir_library(EidolonLib
  Lowering.cpp
  Walk.cpp
  Evaluate.cpp
  Refinement.cpp
  Pairing.cpp

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRFuncDialect
  MLIRFunctionInterfaces
  MLIRGPUDialect
  MLIRGPUToNVVMTransforms
  MLIRIR
  MLIRLLVMDialect
  MLIRNVVMDialect
  MLIRPass
)
