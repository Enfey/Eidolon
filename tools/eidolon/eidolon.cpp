//===----------------------------------------------------------------------===//
///
/// \file
/// This file implements the eidolon tool, which parses a module, lowers a copy
/// of the module, then walks the original's functions alongside the lowered's
/// functions.
///
//===----------------------------------------------------------------------===//

#include "eidolon/Lowering.h"
#include "eidolon/Pairing.h"
#include "eidolon/Refinement.h"
#include "eidolon/Walk.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/InitAllDialects.h"
#include "mlir/InitAllExtensions.h"
#include "mlir/Parser/Parser.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"

using namespace llvm;
using namespace mlir;

static cl::opt<std::string>
  inputFilename(cl::Positional, // Would expect a flag otherwise
                cl::desc("<input file>"), cl::Required);

static cl::opt<bool> printLowered("print-lowered",
                                  cl::desc("Prints the lowered module instead of walking it"));

static cl::opt<bool>
    printWalk("print-walk", cl::desc("Prints source and target function pairs "
                                     "as pseudocode and does not validate"));

static cl::opt<unsigned>
    solverTimeout("solver-timeout",
                  cl::desc("Limits the time the solver spends to solve a "
                           "particular condition (infinite by default)."),
                  cl::value_desc("milliseconds"), cl::init(0));

static cl::opt<std::string>
    targetFilename("target",
                   cl::desc("Checks this file as the target as opposed to "
                            "lowering the supplied input"),
                   cl::value_desc("file"));

/// Prints `source` and `target` labels and then checks that `target` refines
/// source according to `eidlon::checkRefinement`. If --print-walk was passed
/// then the pseudocode is sent to `outs()`. Returns whether the pair 'passes'
/// i.e., the `target` refines the `source` and whether the walk failed or
/// succeeded should the flag be passed.
static FailureOr<bool> processPair(FunctionOpInterface source,
                                   FunctionOpInterface target,
                                   const eidolon::RefinementConfig &config) {
  outs() << "@" << source.getName() << "\n";
  if (printWalk) {
    outs() << "  source\n";
    if (failed(eidolon::walkFunction(source, outs())))
      return failure();
    outs() << "  target\n";
    if (failed(eidolon::walkFunction(target, outs())))
      return failure();
    return true;
  }
  FailureOr<eidolon::Verdict> verdict =
      eidolon::checkRefinement(source, target, config, outs());
  if (failed(verdict))
    return failure();
  return *verdict == eidolon::Verdict::Refines;
}

static LogicalResult eidolonExec(MLIRContext &context) {
  SourceMgr sourceMgr;
  SourceMgrDiagnosticHandler diagnosticHandler(sourceMgr, &context);

  OwningOpRef<ModuleOp> source =
      parseSourceFile<ModuleOp>(inputFilename, sourceMgr, &context);
  if (!source)
    return failure();

  OwningOpRef<ModuleOp> target;
  if (!targetFilename.empty()) {
    target = parseSourceFile<ModuleOp>(targetFilename, &context);
    if (!target)
      return failure();
  } else {
    target = source->clone();
    if (failed(eidolon::lowerToNVVM(*target)))
      return failure();
  }

  if (printLowered) {
    target->print(outs());
    outs() << "\n";
    return success();
  }

  // Pair each function in the source with the function it was lowered to, and
  // check refinement for each pair
  FailureOr<SmallVector<eidolon::FunctionPair>> pairs =
      eidolon::pairFunctions(*source, *target);
  if (failed(pairs))
    return failure();
  eidolon::RefinementConfig config;
  config.solverTimeoutMs = solverTimeout;
  bool allRefine = true;
  for (eidolon::FunctionPair pair : *pairs) {
    FailureOr<bool> passes = processPair(pair.source, pair.target, config);
    if (failed(passes))
      return failure();
    if (!*passes)
      allRefine = false;
  }
  return success(allRefine);
}

int main(int argc, char **argv) {
  InitLLVM init(argc, argv);
  cl::ParseCommandLineOptions(argc, argv, "Eidolon\n");

  DialectRegistry registry;
  registerAllDialects(registry);
  registerAllExtensions(registry);
  MLIRContext context(registry);
  return failed(eidolonExec(context));
}
