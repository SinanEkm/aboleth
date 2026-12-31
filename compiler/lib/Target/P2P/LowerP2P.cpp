#include "aboleth/Target/Passes.h"
#include "aboleth/Target/QueueLowering.h"
#include "aboleth/Target/TritonBridge.h"
#include "aboleth/Target/TritonEmit.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include <cstdlib>
#include <cstdint>
#include <limits>
#include <optional>

namespace mlir::aboleth {

#define GEN_PASS_DEF_ABOLETHLOWERP2PPASS
#include "aboleth/Target/Passes.h.inc"

namespace {

struct LowerP2P : public impl::AbolethLowerP2PPassBase<LowerP2P> {
  using Base::Base;

  void runOnOperation() override;
};

using emit::addressOffset;
using emit::i32Constant;
using emit::packInlinePayload;
using emit::pointerAddress;
using emit::pointerFromAddress;
using emit::store32;
using emit::store64;

void emitCopyLoop(OpBuilder &builder, Location loc, Value sourceAddress,
                  Value destinationAddress, Value bytes, std::int32_t step,
                  Type elementType, bool perThread = false,
                  Value start = {}) {
  if (!start)
    start = arith::ConstantOp::create(
        builder, loc, builder.getI32Type(), builder.getI32IntegerAttr(0));
  Value increment = arith::ConstantOp::create(
      builder, loc, builder.getI32Type(), builder.getI32IntegerAttr(step));
  auto loop =
      scf::ForOp::create(builder, loc, start, bytes, increment);
  builder.setInsertionPoint(loop.getBody()->getTerminator());
  Value offset = arith::ExtUIOp::create(
      builder, loc, builder.getI64Type(), loop.getInductionVar());
  Value source = pointerFromAddress(
      builder, loc,
      arith::AddIOp::create(builder, loc, sourceAddress, offset), elementType);
  Value destination = pointerFromAddress(
      builder, loc,
      arith::AddIOp::create(builder, loc, destinationAddress, offset),
      elementType);
  Value value = triton::LoadOp::create(
      builder, loc, source, triton::CacheModifier::NONE,
      triton::EvictionPolicy::NORMAL, /*isVolatile=*/false);
  if (perThread) {
    // Triton emits a scalar tt.store once per block, from lane 0; a
    // detached fragment's calling thread owns its own copy, so the store
    // must land from every caller.
    if (step == 8) {
      emit::storeThrough64(builder, loc, destination, value,
                           /*perThread=*/true);
    } else {
      Value widened = arith::ExtUIOp::create(
          builder, loc, builder.getI32Type(), value);
      triton::ElementwiseInlineAsmOp::create(
          builder, loc, TypeRange{builder.getI32Type()},
          "{ mov.b32 $0, $2; st.global.b8 [$1], $2; }",
          "=r,l,r", /*isPure=*/false, /*pack=*/1,
          ValueRange{destination, widened});
    }
    return;
  }
  triton::StoreOp::create(builder, loc, destination, value,
                          triton::CacheModifier::NONE,
                          triton::EvictionPolicy::NORMAL);
}

// A detached caller's 8-byte-aligned copy. The 8-byte loop serializes one
// load and one store per word, so a lone thread moving kilobytes over NVLink
// is load-latency bound; when both addresses are 16-byte aligned, the body
// instead moves 64 bytes per iteration as four 16-byte loads in flight
// before their four stores, and the 8-byte loop takes the tail.
void emitDetachedWideCopy(OpBuilder &builder, Location loc,
                          Value sourceAddress, Value destinationAddress,
                          Value bytes) {
  constexpr std::int32_t kChunkBytes = 64;
  Value combined = arith::OrIOp::create(builder, loc, sourceAddress,
                                        destinationAddress);
  Value misalignment = arith::AndIOp::create(
      builder, loc, combined,
      arith::ConstantOp::create(builder, loc, builder.getI64Type(),
                                builder.getI64IntegerAttr(15)));
  Value aligned16 = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::eq, misalignment,
      arith::ConstantOp::create(builder, loc, builder.getI64Type(),
                                builder.getI64IntegerAttr(0)));
  auto conditional = scf::IfOp::create(builder, loc, TypeRange{}, aligned16,
                                       /*withElseRegion=*/true);
  builder.setInsertionPoint(conditional.thenBlock()->getTerminator());
  Value body = arith::AndIOp::create(
      builder, loc, bytes,
      arith::ConstantOp::create(builder, loc, builder.getI32Type(),
                                builder.getI32IntegerAttr(~(kChunkBytes - 1))));
  {
    OpBuilder::InsertionGuard guard(builder);
    auto loop = scf::ForOp::create(
        builder, loc,
        arith::ConstantOp::create(builder, loc, builder.getI32Type(),
                                  builder.getI32IntegerAttr(0)),
        body,
        arith::ConstantOp::create(builder, loc, builder.getI32Type(),
                                  builder.getI32IntegerAttr(kChunkBytes)));
    builder.setInsertionPoint(loop.getBody()->getTerminator());
    Value offset = arith::ExtUIOp::create(builder, loc, builder.getI64Type(),
                                          loop.getInductionVar());
    Value source = arith::AddIOp::create(builder, loc, sourceAddress, offset);
    Value destination =
        arith::AddIOp::create(builder, loc, destinationAddress, offset);
    // Every caller runs its own copy (Triton's scalar tt.store would land
    // from lane 0 only): per-thread inline asm, stores as storeThrough64's.
    triton::ElementwiseInlineAsmOp::create(
        builder, loc, TypeRange{builder.getI32Type()},
        "{ .reg .b64 w<8>; "
        "ld.global.v2.u64 {w0, w1}, [$1]; "
        "ld.global.v2.u64 {w2, w3}, [$1+16]; "
        "ld.global.v2.u64 {w4, w5}, [$1+32]; "
        "ld.global.v2.u64 {w6, w7}, [$1+48]; "
        "st.global.L1::no_allocate.v2.u64 [$2], {w0, w1}; "
        "st.global.L1::no_allocate.v2.u64 [$2+16], {w2, w3}; "
        "st.global.L1::no_allocate.v2.u64 [$2+32], {w4, w5}; "
        "st.global.L1::no_allocate.v2.u64 [$2+48], {w6, w7}; "
        "mov.b32 $0, 0; }",
        "=r,l,l", /*isPure=*/false, /*pack=*/1,
        ValueRange{source, destination});
  }
  emitCopyLoop(builder, loc, sourceAddress, destinationAddress, bytes,
               /*step=*/8, builder.getI64Type(), /*perThread=*/true, body);
  builder.setInsertionPoint(conditional.elseBlock()->getTerminator());
  emitCopyLoop(builder, loc, sourceAddress, destinationAddress, bytes,
               /*step=*/8, builder.getI64Type(), /*perThread=*/true);
}

bool forceScalarCopies() {
  const char *configured = std::getenv("ABOLETH_P2P_SCALAR");
  if (configured == nullptr || configured[0] == '\0')
    return false;
  llvm::StringRef value(configured);
  return value != "0" && !value.equals_insensitive("false") &&
         !value.equals_insensitive("off");
}

bool cooperativeCopiesEnabled() {
  const char *configured = std::getenv("ABOLETH_P2P_COOP");
  if (configured == nullptr || configured[0] == '\0')
    return true;
  llvm::StringRef value(configured);
  return value != "0" && !value.equals_insensitive("false") &&
         !value.equals_insensitive("off");
}

std::int32_t cooperativeMinimumBytes() {
  constexpr std::int32_t fallback = 256;
  const char *configured = std::getenv("ABOLETH_P2P_COOP_MIN");
  if (configured == nullptr || configured[0] == '\0')
    return fallback;
  char *end = nullptr;
  long value = std::strtol(configured, &end, 10);
  if (end == configured || *end != '\0' || value < 8 ||
      value > std::numeric_limits<std::int32_t>::max() - 7)
    return fallback;
  return static_cast<std::int32_t>((value + 7) & ~7L);
}

// The cooperative chunk, in 8-byte elements. Each iteration's loads feed
// its stores, so the chunk is the copy's memory-level parallelism: 2048
// elements (16 KiB; 64 per lane of a one-warp launch) keep enough loads in
// flight to run a multi-MiB NVLink copy at link rate, where 256 left it
// load-latency bound (3x slower at 4 MiB), and 4096
// spills. When the payload size is a compile-time constant (Tier 2 bakes
// it) the chunk shrinks to the smallest power of two covering it, so a
// small put carries no masked-off lanes. ABOLETH_P2P_COOP_ELEMENTS (a power
// of two in [32, 4096], the planner's choice included) overrides both.
std::int32_t cooperativeElements(Value bytes) {
  constexpr std::int32_t kDefault = 2048;
  constexpr std::int32_t kMinimum = 32;
  if (const char *configured = std::getenv("ABOLETH_P2P_COOP_ELEMENTS");
      configured != nullptr && configured[0] != '\0') {
    char *end = nullptr;
    long value = std::strtol(configured, &end, 10);
    if (end != configured && *end == '\0' && value >= kMinimum &&
        value <= 4096 && (value & (value - 1)) == 0)
      return static_cast<std::int32_t>(value);
  }
  // The constant operation itself, not m_ConstantInt: a trait's TypeID is
  // not shared across the plugin boundary (ForwardInlinePayloads.cpp).
  auto constant = bytes.getDefiningOp<arith::ConstantOp>();
  auto integer =
      constant ? dyn_cast<IntegerAttr>(constant.getValue()) : IntegerAttr{};
  if (!integer)
    return kDefault;
  const std::uint64_t words = (integer.getValue().getZExtValue() + 7) / 8;
  std::int32_t elements = kMinimum;
  while (elements < kDefault && static_cast<std::uint64_t>(elements) < words)
    elements *= 2;
  return elements;
}

void emitCooperativeCopy(OpBuilder &builder, Location loc,
                         Value sourceAddress, Value destinationAddress,
                         Value bytes) {
  // TTIR-to-TTGIR distributes each chunk across the launch warps, while the
  // mask handles a final partial chunk. The chunk is tunable because large MoE
  // payloads need substantially more memory-level parallelism than signals.
  const std::int32_t elements = cooperativeElements(bytes);
  constexpr std::int32_t kElementBytes = 8;
  const std::int32_t blockBytes =
      elements * kElementBytes;

  Value zero = arith::ConstantOp::create(
      builder, loc, builder.getI32Type(), builder.getI32IntegerAttr(0));
  Value increment = arith::ConstantOp::create(
      builder, loc, builder.getI32Type(),
      builder.getI32IntegerAttr(blockBytes));
  auto loop =
      scf::ForOp::create(builder, loc, zero, bytes, increment);
  builder.setInsertionPoint(loop.getBody()->getTerminator());

  auto indexType =
      RankedTensorType::get({elements}, builder.getI32Type());
  Value indices = triton::MakeRangeOp::create(
      builder, loc, indexType, 0, elements);
  Value elementBytes = arith::ConstantOp::create(
      builder, loc, builder.getI32Type(),
      builder.getI32IntegerAttr(kElementBytes));
  Value elementBytesTensor =
      triton::SplatOp::create(builder, loc, indexType, elementBytes);
  Value byteOffsets = arith::MulIOp::create(
      builder, loc, indexType, indices, elementBytesTensor);
  Value remaining = arith::SubIOp::create(
      builder, loc, bytes, loop.getInductionVar());
  Value remainingTensor =
      triton::SplatOp::create(builder, loc, indexType, remaining);
  auto maskType =
      RankedTensorType::get({elements}, builder.getI1Type());
  Value mask = arith::CmpIOp::create(
      builder, loc, maskType, arith::CmpIPredicate::ult,
      byteOffsets, remainingTensor);

  Value chunkElements = arith::DivUIOp::create(
      builder, loc, loop.getInductionVar(), elementBytes);
  Value chunkElementsTensor =
      triton::SplatOp::create(builder, loc, indexType, chunkElements);
  Value elementOffsets = arith::AddIOp::create(
      builder, loc, indexType, chunkElementsTensor, indices);

  Type elementType = builder.getI64Type();
  auto pointerType = triton::getPointerType(elementType);
  auto pointerTensorType =
      RankedTensorType::get({elements}, pointerType);
  Value source = pointerFromAddress(
      builder, loc, sourceAddress, elementType);
  Value destination = pointerFromAddress(
      builder, loc, destinationAddress, elementType);
  Value sourcePointers =
      triton::SplatOp::create(builder, loc, pointerTensorType, source);
  Value destinationPointers =
      triton::SplatOp::create(builder, loc, pointerTensorType,
                              destination);
  sourcePointers = triton::AddPtrOp::create(
      builder, loc, pointerTensorType, sourcePointers, elementOffsets);
  destinationPointers = triton::AddPtrOp::create(
      builder, loc, pointerTensorType, destinationPointers,
      elementOffsets);
  Value values = triton::LoadOp::create(
      builder, loc, sourcePointers, mask, triton::CacheModifier::NONE,
      triton::EvictionPolicy::NORMAL, /*isVolatile=*/false);
  triton::StoreOp::create(
      builder, loc, destinationPointers, values, mask,
      triton::CacheModifier::NONE, triton::EvictionPolicy::NORMAL,
      /*ignoreCta=*/false);
}

// The one-warp form: a detached fragment may not impose a block barrier on
// its caller, so the cooperative copy's fence synchronizes the calling warp
// only — the caller's contract is to enter with all 32 lanes of one warp.
void emitWarpFence(Operation *insertionPoint) {
  OpBuilder builder(insertionPoint);
  OperationState state(
      insertionPoint->getLoc(),
      triton::ElementwiseInlineAsmOp::getOperationName());
  state.addAttribute(
      "asm_string",
      builder.getStringAttr(
          "bar.warp.sync 0xffffffff;\nmembar.sys;\nmov.u32 $0, 0;"));
  state.addAttribute(
      "constraints", builder.getStringAttr("=r"));
  state.addAttribute("pure", builder.getBoolAttr(false));
  state.addAttribute(
      "packed_element", builder.getI32IntegerAttr(1));
  state.addTypes(builder.getI32Type());
  builder.create(state);
}

// The cooperative copy's ordering. bar.sync orders every thread's tile
// stores before what the CTA does next; when a signal follows in the same
// submission, its release-system exchange is cumulative over those stores
// (they happen before it through the barrier), so it publishes the tile to a
// peer-GPU acquirer and the copy needs no system fence of its own. Without a
// later signal the copy keeps membar.sys. A loopback peer on the same device
// needs only GPU scope.
void emitCooperativeFence(Operation *insertionPoint, bool systemFence) {
  OpBuilder builder(insertionPoint);
  if (emit::hipDeviceLibrary(builder)) {
    triton::ElementwiseInlineAsmOp::create(
        builder, insertionPoint->getLoc(), TypeRange{builder.getI32Type()},
        "s_barrier\n\tv_mov_b32 $0, 0", "=v", /*isPure=*/false, /*pack=*/1, ValueRange{});
    if (systemFence)
      emit::hipCall(builder, insertionPoint->getLoc(), builder.getI64Type(),
                    "aboleth_hip_fence", {});
    return;
  }
  OperationState state(
      insertionPoint->getLoc(),
      triton::ElementwiseInlineAsmOp::getOperationName());
  state.addAttribute(
      "asm_string",
      builder.getStringAttr(
          systemFence ? "bar.sync 0;\nmembar.sys;\nmov.u32 $0, 0;"
                      : "bar.sync 0;\nmov.u32 $0, 0;"));
  state.addAttribute(
      "constraints", builder.getStringAttr("=r"));
  state.addAttribute("pure", builder.getBoolAttr(false));
  state.addAttribute(
      "packed_element", builder.getI32IntegerAttr(1));
  state.addTypes(builder.getI32Type());
  // Triton's inline-asm conversion requires a result. The dummy move
  // keeps the side-effecting barrier/fence representable through TTIR.
  builder.create(state);
}

// --- P2P staging elision ----------------------------------------------------
//
// When a kernel packs sparse or computed elements into a local staging buffer
// solely to feed a P2P `aboleth.post_put`, lowerPostPut would otherwise write
// the payload to local HBM, synchronize the CTA, read it back out of local HBM,
// and copy it over NVLink. On P2P the remote destination is directly
// store-addressable by the GPU, so when the compiler proves:
//   1. `post_put` is unconditional (constant-true predicate),
//   2. an exclusive producer store (or contiguous `scf.for` packing loop) writes
//      the exact `[0, bytes)` byte range into `srcBase`,
//   3. `srcBase` has no other uses and no subsequent load aliases it, and
//   4. the remote destination pointer's defining slice can be hoisted before
//      the producer without aliasing any intervening write,
// we redirect the producer store directly to remote peer memory (with a
// runtime alignment select + tiny byte-copy fallback when the remote pointer
// is byte-typed) and eliminate the redundant HBM round-trip and copy loops.

std::optional<std::int64_t> constantIntValue(Value value) {
  if (auto constant = value.getDefiningOp<arith::ConstantIntOp>())
    return constant.value();
  if (auto constant = value.getDefiningOp<arith::ConstantOp>()) {
    if (auto attr = dyn_cast<IntegerAttr>(constant.getValue()))
      return attr.getInt();
  }
  return std::nullopt;
}

Value stripPtrBitcasts(Value value) {
  while (auto cast = value.getDefiningOp<triton::BitcastOp>())
    value = cast.getSrc();
  return value;
}

Value stripIntCasts(Value value) {
  while (Operation *def = value.getDefiningOp()) {
    if (auto trunc = dyn_cast<arith::TruncIOp>(def)) {
      value = trunc.getIn();
    } else if (auto ext = dyn_cast<arith::ExtUIOp>(def)) {
      value = ext.getIn();
    } else if (auto ext = dyn_cast<arith::ExtSIOp>(def)) {
      value = ext.getIn();
    } else {
      break;
    }
  }
  return value;
}

// Trace a pointer back to its underlying base value for conservative
// non-aliasing checks (distinct function BlockArguments never alias here).
Value rootPointer(Value ptr) {
  while (Operation *def = ptr.getDefiningOp()) {
    if (auto addptr = dyn_cast<triton::AddPtrOp>(def)) {
      ptr = addptr.getPtr();
    } else if (auto cast = dyn_cast<triton::BitcastOp>(def)) {
      ptr = cast.getSrc();
    } else if (auto splat = dyn_cast<triton::SplatOp>(def)) {
      ptr = splat.getSrc();
    } else if (auto itp = dyn_cast<triton::IntToPtrOp>(def)) {
      ptr = itp.getSrc();
    } else if (auto pti = dyn_cast<triton::PtrToIntOp>(def)) {
      ptr = pti.getSrc();
    } else {
      break;
    }
  }
  return ptr;
}

bool areDistinctFunctionArgs(Value a, Value b) {
  auto argA = dyn_cast<BlockArgument>(a);
  auto argB = dyn_cast<BlockArgument>(b);
  if (!argA || !argB || argA == argB)
    return false;
  return argA.getOwner() == argB.getOwner() &&
         isa_and_nonnull<triton::FuncOp>(argA.getOwner()->getParentOp());
}

bool matchesScaledCount(Value bytes, Value count, std::int64_t elemBytes) {
  Value b = stripIntCasts(bytes);
  Value c = stripIntCasts(count);
  if (auto bConst = constantIntValue(b)) {
    if (auto cConst = constantIntValue(c))
      return *bConst == (*cConst) * elemBytes;
    return false;
  }
  if (elemBytes == 1)
    return b == c;
  if (auto mul = b.getDefiningOp<arith::MulIOp>()) {
    if (auto k = constantIntValue(mul.getRhs());
        k && *k == elemBytes && stripIntCasts(mul.getLhs()) == c)
      return true;
    if (auto k = constantIntValue(mul.getLhs());
        k && *k == elemBytes && stripIntCasts(mul.getRhs()) == c)
      return true;
  }
  if ((elemBytes & (elemBytes - 1)) == 0) {
    std::int64_t shift = 0;
    for (std::int64_t v = elemBytes; v > 1; v >>= 1)
      ++shift;
    if (auto shl = b.getDefiningOp<arith::ShLIOp>()) {
      if (auto k = constantIntValue(shl.getRhs());
          k && *k == shift && stripIntCasts(shl.getLhs()) == c)
        return true;
    }
  }
  return false;
}

bool matchesRange0To(Value value, std::int64_t expectedEnd) {
  value = stripIntCasts(value);
  auto range = value.getDefiningOp<triton::MakeRangeOp>();
  return range && range.getStart() == 0 && range.getEnd() == expectedEnd;
}

bool matchesSplatOf(Value value, Value expectedScalar) {
  if (auto splat = value.getDefiningOp<triton::SplatOp>())
    return stripIntCasts(splat.getSrc()) == stripIntCasts(expectedScalar);
  return false;
}

bool matchesLoopIndex(Value idx, Value iv, std::int64_t blockSize) {
  auto add = idx.getDefiningOp<arith::AddIOp>();
  if (!add)
    return false;
  return (matchesSplatOf(add.getLhs(), iv) &&
          matchesRange0To(add.getRhs(), blockSize)) ||
         (matchesSplatOf(add.getRhs(), iv) &&
          matchesRange0To(add.getLhs(), blockSize));
}

bool matchesUpperBoundMask(Value mask, Value idx, Value ub) {
  if (!mask)
    return false;
  auto cmp = mask.getDefiningOp<arith::CmpIOp>();
  if (!cmp)
    return false;
  auto pred = cmp.getPredicate();
  if ((pred == arith::CmpIPredicate::slt ||
       pred == arith::CmpIPredicate::ult) &&
      cmp.getLhs() == idx && matchesSplatOf(cmp.getRhs(), ub))
    return true;
  if ((pred == arith::CmpIPredicate::sgt ||
       pred == arith::CmpIPredicate::ugt) &&
      cmp.getRhs() == idx && matchesSplatOf(cmp.getLhs(), ub))
    return true;
  return false;
}

struct StagedProducer {
  Operation *producerOp = nullptr; // scf::ForOp or triton::StoreOp in block
  Operation *hoistAnchor = nullptr;
  OpOperand *basePtrUse = nullptr; // operand referencing srcBase to redirect
  Value srcBase;
  Type elemType;
  std::int64_t elemBytes = 0;
};

// Verify that `srcBase` is used exclusively by the staging store and the
// `BindLocalRegionOp` feeding `put`, and that no subsequent load in the
// enclosing function reads from the same root buffer.
bool verifyExclusiveStaging(Value srcBase, OpOperand *storeUse,
                            BindLocalRegionOp binding, PostPutOp put,
                            Operation *producerOp) {
  if (!binding.getRegion().hasOneUse() ||
      *binding.getRegion().user_begin() != put.getOperation())
    return false;

  // Every use of srcBase (transitively through tt.bitcast) must be either
  // `storeUse` or the `binding` feeding this put.
  SmallVector<Value> worklist{srcBase};
  llvm::DenseSet<Value> visited;
  bool sawBinding = false;
  bool sawStoreUse = false;
  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    if (!visited.insert(cur).second)
      continue;
    for (OpOperand &use : cur.getUses()) {
      if (&use == storeUse) {
        sawStoreUse = true;
        continue;
      }
      Operation *user = use.getOwner();
      if (user == binding.getOperation()) {
        sawBinding = true;
        continue;
      }
      if (auto cast = dyn_cast<triton::BitcastOp>(user)) {
        worklist.push_back(cast.getResult());
        continue;
      }
      return false;
    }
  }
  if (!sawBinding || !sawStoreUse)
    return false;

  // No operation after `producerOp` in the enclosing block may read from a
  // pointer that might alias `srcBase`.
  Value srcRoot = rootPointer(srcBase);
  for (Operation *op = producerOp->getNextNode(); op; op = op->getNextNode()) {
    bool aliasedRead = false;
    op->walk([&](Operation *nested) {
      if (nested == binding.getOperation() || nested == put.getOperation())
        return WalkResult::advance();
      if (nested->hasTrait<OpTrait::IsTerminator>() ||
          nested->getName().getStringRef() == "ttg.barrier")
        return WalkResult::advance();
      if (nested->getDialect() &&
          nested->getDialect()->getNamespace() ==
              AbolethDialect::getDialectNamespace())
        return WalkResult::advance();
      if (isMemoryEffectFree(nested))
        return WalkResult::advance();
      if (auto load = dyn_cast<triton::LoadOp>(nested)) {
        if (!areDistinctFunctionArgs(rootPointer(load.getPtr()), srcRoot)) {
          aliasedRead = true;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      }
      if (isa<triton::StoreOp>(nested) || nested->getNumRegions() != 0)
        return WalkResult::advance();
      auto effects = dyn_cast<MemoryEffectOpInterface>(nested);
      if (!effects || effects.hasEffect<MemoryEffects::Read>()) {
        aliasedRead = true;
        return WalkResult::interrupt();
      }
      return WalkResult::advance();
    });
    if (aliasedRead)
      return false;
  }
  return true;
}

std::optional<StagedProducer> matchStagedProducer(PostPutOp put,
                                                  SubmitOp submission) {
  auto predConst = constantIntValue(put.getPredicate());
  if (!predConst || *predConst == 0)
    return std::nullopt;

  auto binding = put.getSource().getDefiningOp<BindLocalRegionOp>();
  if (!binding)
    return std::nullopt;
  Value srcBase = stripPtrBitcasts(binding.getPointer());
  auto srcPtrType = dyn_cast<triton::PointerType>(srcBase.getType());
  if (!srcPtrType)
    return std::nullopt;
  Type elemType = srcPtrType.getPointeeType();
  if (!elemType.isIntOrFloat())
    return std::nullopt;
  unsigned bits = elemType.getIntOrFloatBitWidth();
  if (bits != 8 && bits != 16 && bits != 32 && bits != 64)
    return std::nullopt;
  std::int64_t elemBytes = bits / 8;

  Block *block = submission->getBlock();
  if (put->getBlock() != block)
    return std::nullopt;

  // Find the single direct consumer of `srcBase` that feeds a tensor tt.store
  // (either via `tt.splat %srcBase` or `tt.addptr %srcBase, %iv` -> `tt.splat`).
  triton::StoreOp matchedStore;
  OpOperand *basePtrUse = nullptr;
  Operation *producerOp = nullptr;
  Operation *hoistAnchor = nullptr;

  for (OpOperand &use : srcBase.getUses()) {
    Operation *user = use.getOwner();
    if (user == binding.getOperation() || isa<triton::BitcastOp>(user))
      continue;
    if (basePtrUse != nullptr)
      return std::nullopt; // multiple non-binding uses

    triton::SplatOp splat;
    triton::AddPtrOp ivAddPtr;
    if (auto s = dyn_cast<triton::SplatOp>(user)) {
      splat = s;
    } else if (auto ap = dyn_cast<triton::AddPtrOp>(user)) {
      if (!ap.getResult().hasOneUse())
        return std::nullopt;
      splat = dyn_cast<triton::SplatOp>(*ap.getResult().user_begin());
      ivAddPtr = ap;
    }
    if (!splat || !splat.getResult().hasOneUse())
      return std::nullopt;
    auto vecAddPtr =
        dyn_cast<triton::AddPtrOp>(*splat.getResult().user_begin());
    if (!vecAddPtr || !vecAddPtr.getResult().hasOneUse())
      return std::nullopt;
    auto store =
        dyn_cast<triton::StoreOp>(*vecAddPtr.getResult().user_begin());
    if (!store || store.getPtr() != vecAddPtr.getResult())
      return std::nullopt;
    auto tensorPtrType = dyn_cast<RankedTensorType>(store.getPtr().getType());
    if (!tensorPtrType || tensorPtrType.getRank() != 1)
      return std::nullopt;
    std::int64_t vecLen = tensorPtrType.getDimSize(0);
    if (vecLen <= 0)
      return std::nullopt;

    // Pattern A: store lives directly inside an `scf.for` in `block`.
    if (auto loop = dyn_cast<scf::ForOp>(store->getParentOp())) {
      if (loop->getBlock() != block || !loop->isBeforeInBlock(submission))
        return std::nullopt;
      auto lb = constantIntValue(loop.getLowerBound());
      auto step = constantIntValue(loop.getStep());
      if (!lb || *lb != 0 || !step || *step != vecLen)
        return std::nullopt;
      Value ub = loop.getUpperBound();
      if (!matchesScaledCount(put.getBytes(), ub, elemBytes))
        return std::nullopt;

      Value iv = loop.getInductionVar();
      Value vecOff = vecAddPtr.getOffset();
      bool indexOk = false;
      Value fullIdx;
      if (!ivAddPtr) {
        indexOk = matchesLoopIndex(vecOff, iv, vecLen);
        fullIdx = vecOff;
      } else if (stripIntCasts(ivAddPtr.getOffset()) == stripIntCasts(iv) &&
                 matchesRange0To(vecOff, vecLen)) {
        indexOk = true;
      }
      if (!indexOk)
        return std::nullopt;

      // Mask must guard [0, ub), or ub must be a positive constant multiple of
      // vecLen when unmasked.
      if (Value mask = store.getMask()) {
        if (!fullIdx || !matchesUpperBoundMask(mask, fullIdx, ub))
          return std::nullopt;
      } else {
        auto ubConst = constantIntValue(ub);
        if (!ubConst || *ubConst <= 0 || (*ubConst % vecLen) != 0)
          return std::nullopt;
      }

      matchedStore = store;
      basePtrUse = &use;
      producerOp = loop.getOperation();
      hoistAnchor = producerOp;
      if (user->getBlock() == block && user->isBeforeInBlock(producerOp))
        hoistAnchor = user;
    } else if (store->getBlock() == block &&
               store->isBeforeInBlock(submission)) {
      // Pattern B: single-block vector store `tt.store (srcBase + arange(0,N))`
      if (ivAddPtr || !matchesRange0To(vecAddPtr.getOffset(), vecLen))
        return std::nullopt;
      if (Value mask = store.getMask()) {
        auto cmp = mask.getDefiningOp<arith::CmpIOp>();
        if (!cmp)
          return std::nullopt;
        Value countVal;
        auto pred = cmp.getPredicate();
        if ((pred == arith::CmpIPredicate::slt ||
             pred == arith::CmpIPredicate::ult) &&
            cmp.getLhs() == vecAddPtr.getOffset()) {
          if (auto sp = cmp.getRhs().getDefiningOp<triton::SplatOp>())
            countVal = sp.getSrc();
        } else if ((pred == arith::CmpIPredicate::sgt ||
                    pred == arith::CmpIPredicate::ugt) &&
                   cmp.getRhs() == vecAddPtr.getOffset()) {
          if (auto sp = cmp.getLhs().getDefiningOp<triton::SplatOp>())
            countVal = sp.getSrc();
        }
        if (!countVal)
          return std::nullopt;
        auto countConst = constantIntValue(stripIntCasts(countVal));
        if (!countConst || *countConst <= 0 || *countConst > vecLen)
          return std::nullopt;
        if (!matchesScaledCount(put.getBytes(), countVal, elemBytes))
          return std::nullopt;
      } else {
        auto bytesConst = constantIntValue(stripIntCasts(put.getBytes()));
        if (!bytesConst || *bytesConst != vecLen * elemBytes)
          return std::nullopt;
      }
      matchedStore = store;
      basePtrUse = &use;
      producerOp = store.getOperation();
      hoistAnchor = producerOp;
      if (user->getBlock() == block && user->isBeforeInBlock(producerOp))
        hoistAnchor = user;
    } else {
      return std::nullopt;
    }
  }

  if (!matchedStore || !basePtrUse || !producerOp)
    return std::nullopt;
  if (!verifyExclusiveStaging(srcBase, basePtrUse, binding, put, producerOp))
    return std::nullopt;

  StagedProducer result;
  result.producerOp = producerOp;
  result.hoistAnchor = hoistAnchor;
  result.basePtrUse = basePtrUse;
  result.srcBase = srcBase;
  result.elemType = elemType;
  result.elemBytes = elemBytes;
  return result;
}

// Collect the backward slice of `remotePtr` that lies in `block` at or after
// `hoistAnchor`, proving it can be safely hoisted ahead of `hoistAnchor`.
bool collectHoistableSlice(Value remotePtr, Operation *hoistAnchor,
                           Block *block,
                           SmallVectorImpl<Operation *> &toHoist) {
  llvm::SmallSetVector<Operation *, 16> slice;
  SmallVector<Value> worklist{remotePtr};

  while (!worklist.empty()) {
    Value cur = worklist.pop_back_val();
    Operation *def = cur.getDefiningOp();
    if (!def)
      continue; // block argument dominates the entire block
    if (def->getBlock() != block) {
      // Must come from a strictly dominating outer block, never nested inside
      // an op inside `block` (like `producerOp`).
      if (hoistAnchor->isProperAncestor(def))
        return false;
      continue;
    }
    if (def->isBeforeInBlock(hoistAnchor))
      continue;
    if (!slice.insert(def))
      continue;
    if (def->getNumRegions() != 0)
      return false;
    if (def->getDialect() &&
        def->getDialect()->getNamespace() ==
            AbolethDialect::getDialectNamespace())
      return false;

    if (!isMemoryEffectFree(def)) {
      auto load = dyn_cast<triton::LoadOp>(def);
      if (!load)
        return false;
      Value loadRoot = rootPointer(load.getPtr());
      // Prove no memory-writing operation between `hoistAnchor` and `def`
      // can alias `load`.
      for (Operation *op = hoistAnchor; op && op != def;
           op = op->getNextNode()) {
        bool mayAlias = false;
        op->walk([&](Operation *nested) {
          if (nested->getNumRegions() != 0)
            return WalkResult::advance();
          if (isMemoryEffectFree(nested))
            return WalkResult::advance();
          if (auto store = dyn_cast<triton::StoreOp>(nested)) {
            if (!areDistinctFunctionArgs(loadRoot,
                                         rootPointer(store.getPtr()))) {
              mayAlias = true;
              return WalkResult::interrupt();
            }
            return WalkResult::advance();
          }
          if (isa<triton::LoadOp>(nested))
            return WalkResult::advance();
          // Unknown side-effecting op (barrier, atomic, inline asm, etc.):
          // check if it has write effects.
          auto effects = dyn_cast<MemoryEffectOpInterface>(nested);
          if (!effects || effects.hasEffect<MemoryEffects::Write>()) {
            mayAlias = true;
            return WalkResult::interrupt();
          }
          return WalkResult::advance();
        });
        if (mayAlias)
          return false;
      }
    }

    for (Value operand : def->getOperands())
      worklist.push_back(operand);
  }

  toHoist.assign(slice.begin(), slice.end());
  llvm::sort(toHoist, [](Operation *a, Operation *b) {
    return a->isBeforeInBlock(b);
  });
  return true;
}

bool tryElideStagedP2PPut(SubmitOp submission, PostPutOp op,
                          bool publishedBySignal) {
  auto matched = matchStagedProducer(op, submission);
  if (!matched)
    return false;
  auto destination = materializeRemoteRegion(op.getDestination(), op);
  if (failed(destination))
    return false;

  Block *block = submission->getBlock();
  SmallVector<Operation *> toHoist;
  if (!collectHoistableSlice(destination->pointer, matched->hoistAnchor, block,
                             toHoist))
    return false;

  // Hoist the remote destination address computation before the producer.
  for (Operation *hoisted : toHoist)
    hoisted->moveBefore(matched->hoistAnchor);

  Location loc = op.getLoc();
  OpBuilder preBuilder(matched->hoistAnchor);

  bool staticallyAligned = (matched->elemBytes == 1);
  if (auto remotePtrTy =
          dyn_cast<triton::PointerType>(destination->pointer.getType())) {
    Type remoteElem = remotePtrTy.getPointeeType();
    if (remoteElem.isIntOrFloat() &&
        remoteElem.getIntOrFloatBitWidth() >=
            static_cast<unsigned>(matched->elemBytes * 8))
      staticallyAligned = true;
  }

  if (staticallyAligned) {
    Value remoteTyped = destination->pointer;
    if (remoteTyped.getType() != matched->srcBase.getType())
      remoteTyped = triton::BitcastOp::create(
          preBuilder, loc, matched->srcBase.getType(), remoteTyped);
    matched->basePtrUse->set(remoteTyped);

    if (!submission.getProducerBarrier())
      emitCooperativeFence(submission, /*systemFence=*/!publishedBySignal);
    else if (!publishedBySignal)
      emitCooperativeFence(submission, /*systemFence=*/true);
    return true;
  }

  // Dynamic byte-typed remote pointer: check alignment once before the packing
  // loop. On the fast path (aligned, e.g. 8-byte ghost slots) the packing loop
  // writes directly over NVLink; on the rare unaligned path it falls back to
  // local staging plus a byte-wise copy after the CTA barrier.
  Value remoteAddr = pointerAddress(preBuilder, loc, destination->pointer);
  Value srcAddr = pointerAddress(preBuilder, loc, matched->srcBase);
  Value alignMask = arith::ConstantOp::create(
      preBuilder, loc, preBuilder.getI64Type(),
      preBuilder.getI64IntegerAttr(matched->elemBytes - 1));
  Value misalign = arith::AndIOp::create(preBuilder, loc, remoteAddr, alignMask);
  Value zero64 = arith::ConstantOp::create(preBuilder, loc,
                                           preBuilder.getI64Type(),
                                           preBuilder.getI64IntegerAttr(0));
  Value aligned = arith::CmpIOp::create(
      preBuilder, loc, arith::CmpIPredicate::eq, misalign, zero64);
  Value targetAddr =
      arith::SelectOp::create(preBuilder, loc, aligned, remoteAddr, srcAddr);
  Value targetPtr =
      pointerFromAddress(preBuilder, loc, targetAddr, matched->elemType);
  matched->basePtrUse->set(targetPtr);

  OpBuilder postBuilder(submission);
  if (!submission.getProducerBarrier())
    emitCooperativeFence(submission, /*systemFence=*/false);

  Value unaligned = arith::XOrIOp::create(
      postBuilder, loc, aligned,
      arith::ConstantOp::create(postBuilder, loc, postBuilder.getI1Type(),
                                postBuilder.getBoolAttr(true)));
  auto fallback = scf::IfOp::create(postBuilder, loc, TypeRange{}, unaligned,
                                    /*withElseRegion=*/false);
  postBuilder.setInsertionPoint(fallback.thenBlock()->getTerminator());
  emitCopyLoop(postBuilder, loc, srcAddr, remoteAddr, op.getBytes(),
               /*step=*/1, postBuilder.getI8Type(), /*perThread=*/false);
  if (!publishedBySignal)
    emitCooperativeFence(submission, /*systemFence=*/true);
  return true;
}

LogicalResult lowerPostPut(SubmitOp submission, PostPutOp op, bool detached,
                           llvm::StringRef copyMode, bool publishedBySignal,
                           bool elideStaging) {
  Operation *insertionPoint = submission.getOperation();
  OpBuilder builder(insertionPoint);
  Location loc = op.getLoc();
  if (elideStaging && !detached && copyMode.empty() &&
      !emit::hipDeviceLibrary(builder)) {
    if (tryElideStagedP2PPut(submission, op, publishedBySignal))
      return success();
  }
  auto source = materializeLocalRegion(op.getSource(), op);
  auto destination = materializeRemoteRegion(op.getDestination(), op);
  if (failed(source) || failed(destination))
    return failure();
  auto conditional = scf::IfOp::create(
      builder, loc, TypeRange{}, op.getPredicate(),
      /*withElseRegion=*/false);
  builder.setInsertionPoint(
      conditional.thenBlock()->getTerminator());
  Value sourceAddress =
      pointerAddress(builder, loc, source->pointer);
  Value destinationAddress =
      pointerAddress(builder, loc, destination->pointer);

  // An explicit copy mode is the generator's decision (a detached fragment
  // may not read build-machine environment); empty keeps the in-kernel
  // env-driven behaviour, with 'wide' as the detached fallback because the
  // cooperative path's block fence is illegal in a detached function.
  std::string mode = copyMode.str();
  if (mode.empty() && detached)
    mode = "wide";

  if (detached && emit::hipDeviceLibrary(builder)) {
    emit::hipCall(builder, loc, builder.getI64Type(), "aboleth_hip_copy",
                  {destinationAddress, sourceAddress, op.getBytes(),
                   i32Constant(builder, loc, mode == "warp")});
    return success();
  }

  if (mode == "scalar" || (mode.empty() && forceScalarCopies())) {
    emitCopyLoop(builder, loc, sourceAddress, destinationAddress, op.getBytes(),
                 /*step=*/1, builder.getI8Type(), detached);
    return success();
  }

  Value bytes64 = arith::ExtUIOp::create(
      builder, loc, builder.getI64Type(), op.getBytes());
  Value combined = arith::OrIOp::create(
      builder, loc,
      arith::OrIOp::create(
          builder, loc, sourceAddress, destinationAddress),
      bytes64);
  Value alignmentMask = arith::ConstantOp::create(
      builder, loc, builder.getI64Type(), builder.getI64IntegerAttr(7));
  Value misalignment =
      arith::AndIOp::create(builder, loc, combined, alignmentMask);
  Value zero64 = arith::ConstantOp::create(
      builder, loc, builder.getI64Type(), builder.getI64IntegerAttr(0));
  Value aligned = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::eq, misalignment, zero64);

  auto widthConditional = scf::IfOp::create(
      builder, loc, TypeRange{}, aligned, /*withElseRegion=*/true);
  builder.setInsertionPoint(
      widthConditional.thenBlock()->getTerminator());
  if (mode == "warp") {
    // One-warp cooperative copy: the tensor distributes over the calling
    // warp's 32 lanes and the fence synchronizes that warp only. The
    // caller's contract is to enter with a full warp.
    emitCooperativeCopy(builder, loc, sourceAddress,
                        destinationAddress, op.getBytes());
    emitWarpFence(
        widthConditional.thenBlock()->getTerminator());
  } else if (mode == "wide" && detached) {
    emitDetachedWideCopy(builder, loc, sourceAddress, destinationAddress,
                         op.getBytes());
  } else if (mode == "wide") {
    emitCopyLoop(builder, loc, sourceAddress, destinationAddress,
                 op.getBytes(), /*step=*/8, builder.getI64Type(), detached);
  } else if (cooperativeCopiesEnabled()) {
    Value minimum = arith::ConstantOp::create(
        builder, loc, builder.getI32Type(),
        builder.getI32IntegerAttr(cooperativeMinimumBytes()));
    Value cooperative = arith::CmpIOp::create(
        builder, loc, arith::CmpIPredicate::uge, op.getBytes(), minimum);
    auto sizeConditional = scf::IfOp::create(
        builder, loc, TypeRange{}, cooperative,
        /*withElseRegion=*/true);
    builder.setInsertionPoint(
        sizeConditional.thenBlock()->getTerminator());
    emitCooperativeCopy(builder, loc, sourceAddress,
                        destinationAddress, op.getBytes());
    emitCooperativeFence(
        sizeConditional.thenBlock()->getTerminator(),
        /*systemFence=*/!publishedBySignal);
    builder.setInsertionPoint(
        sizeConditional.elseBlock()->getTerminator());
    emitCopyLoop(builder, loc, sourceAddress, destinationAddress,
                 op.getBytes(), /*step=*/8, builder.getI64Type(), detached);
  } else {
    emitCopyLoop(builder, loc, sourceAddress, destinationAddress,
                 op.getBytes(), /*step=*/8, builder.getI64Type(), detached);
  }
  builder.setInsertionPoint(
      widthConditional.elseBlock()->getTerminator());
  emitCopyLoop(builder, loc, sourceAddress, destinationAddress, op.getBytes(),
               /*step=*/1, builder.getI8Type(), detached);
  return success();
}

LogicalResult lowerPostSignal(Operation *insertionPoint, PostSignalOp op,
                              bool detached, bool releaseStoreSignal,
                              emit::StoreOrder order =
                                  emit::StoreOrder::ReleaseSys) {
  OpBuilder builder(insertionPoint);
  Location loc = op.getLoc();
  auto signalValue = materializeSignalValue(builder, op.getSource(), op);
  auto destination = materializeRemoteRegion(op.getDestination(), op);
  if (failed(signalValue) || failed(destination))
    return failure();
  auto destinationType =
      dyn_cast<triton::PointerType>(destination->pointer.getType());
  if (!destinationType || !destinationType.getPointeeType().isInteger(64))
    return op.emitError("P2P signals require an i64 destination");

  Value value = *signalValue;
  if (emit::hipDeviceLibrary(builder) && op.getExpected())
    return op.emitError("HIP P2P cannot realize an explicitly checked CAS publication");
  if (detached && emit::hipDeviceLibrary(builder)) {
    emit::releaseStore64(builder, loc, destination->pointer, value,
                          /*firstLaneOnly=*/false);
    return success();
  }
  if (releaseStoreSignal) {
    // One-way posted release-system (or relaxed-system after a shared
    // fence.acq_rel.sys) store: avoids NVLink atomic round-trips and
    // Triton's scalar-atomic bar.sync broadcast.
    emit::releaseStore64(builder, loc, destination->pointer, value,
                         /*firstLaneOnly=*/!detached, order);
    return success();
  }
  if (detached) {
    // A scalar tt.atomic_rmw executes once per block; each detached caller
    // publishes its own epoch.
    triton::ElementwiseInlineAsmOp::create(
        builder, loc, TypeRange{builder.getI64Type()},
        "atom.release.sys.global.exch.b64 $0, [$1], $2;",
        "=l,l,l", /*isPure=*/false, /*pack=*/1,
        ValueRange{destination->pointer, value});
    return success();
  }
  triton::AtomicRMWOp::create(
      builder, loc, builder.getI64Type(), triton::RMWOp::XCHG,
      destination->pointer, value, /*mask=*/nullptr,
      triton::MemSemantic::RELEASE,
      triton::MemSyncScope::SYSTEM);
  return success();
}

// Register values written straight to the peer: the payload packs into 32-bit
// little-endian words (or 64-bit stores when wideInlineStores is enabled on
// an 8-byte-aligned destination), and a tail that is not a whole word is
// written with narrower stores so no neighbouring byte is touched. The
// destination must be at least four-byte aligned.
LogicalResult lowerPostInline(Operation *insertionPoint, PostInlineOp op,
                              bool detached, bool wideInlineStores) {
  OpBuilder builder(insertionPoint);
  Location loc = op.getLoc();
  auto destination = materializeRemoteRegion(op.getDestination(), op);
  if (failed(destination))
    return failure();
  const std::uint64_t bytes = op.getPayloadBytes();
  bool aligned8 = false;
  if (wideInlineStores) {
    if (auto ptrType =
            dyn_cast<triton::PointerType>(destination->pointer.getType())) {
      Type elem = ptrType.getPointeeType();
      if (elem.isIntOrFloat() && elem.getIntOrFloatBitWidth() >= 64)
        aligned8 = true;
    }
  }
  bool allI64 = aligned8 && !op.getValues().empty() &&
                bytes == op.getValues().size() * 8 &&
                llvm::all_of(op.getValues(), [](Value v) {
                  return v.getType().isInteger(64);
                });
  SmallVector<Value> words;
  if (!allI64)
    words = packInlinePayload(
        builder, loc, op.getValues(), static_cast<std::uint32_t>((bytes + 3) / 4));
  auto conditional = scf::IfOp::create(builder, loc, TypeRange{},
                                       op.getPredicate(),
                                       /*withElseRegion=*/false);
  builder.setInsertionPoint(conditional.thenYield());
  Value base = pointerAddress(builder, loc, destination->pointer);
  if (allI64) {
    for (auto [index, value] : llvm::enumerate(op.getValues()))
      store64(builder, loc, base, index * 8, value, detached);
    return success();
  }
  auto storeNarrow = [&](std::uint64_t offset, Value word, unsigned width) {
    Value address = addressOffset(builder, loc, base, offset);
    if (!detached) {
      Type type = builder.getIntegerType(width);
      triton::StoreOp::create(
          builder, loc, pointerFromAddress(builder, loc, address, type),
          arith::TruncIOp::create(builder, loc, type, word),
          triton::CacheModifier::NONE, triton::EvictionPolicy::NORMAL);
      return;
    }
    // A detached caller is its own issuer, where a scalar tt.store would
    // narrow to one thread of a block it does not own. PTX stores a byte from
    // a 16-bit register.
    triton::ElementwiseInlineAsmOp::create(
        builder, loc, TypeRange{builder.getI32Type()},
        "{ mov.u32 $0, 0; st.global.b" + std::to_string(width) +
            " [$1], $2; }",
        "=r,l,h", /*isPure=*/false, /*pack=*/1,
        ValueRange{address, arith::TruncIOp::create(
                                builder, loc, builder.getI16Type(), word)});
  };
  for (std::size_t index = 0; index < words.size();) {
    const std::uint64_t offset = index * 4;
    const std::uint64_t remaining = bytes - offset;
    if (aligned8 && remaining >= 8 && index + 1 < words.size()) {
      Value lo = emit::zeroExtend64(builder, loc, words[index]);
      Value hi = arith::ShLIOp::create(
          builder, loc, emit::zeroExtend64(builder, loc, words[index + 1]),
          emit::i64Constant(builder, loc, 32));
      Value pair = arith::OrIOp::create(builder, loc, lo, hi);
      store64(builder, loc, base, offset, pair, detached);
      index += 2;
      continue;
    }
    Value word = words[index];
    ++index;
    if (remaining >= 4) {
      store32(builder, loc, base, offset, word, detached);
      continue;
    }
    if (remaining >= 2) {
      storeNarrow(offset, word, 16);
      word = arith::ShRUIOp::create(builder, loc, word,
                                    i32Constant(builder, loc, 16));
    }
    if (remaining % 2)
      storeNarrow(offset + (remaining & 2), word, 8);
  }
  return success();
}

LogicalResult lowerWaitSignal(WaitSignalOp op) {
  OpBuilder builder(op);
  Location loc = op.getLoc();
  auto signal = materializeLocalRegion(op.getSignal(), op);
  if (failed(signal))
    return failure();
  auto signalType =
      dyn_cast<triton::PointerType>(signal->pointer.getType());
  if (!signalType || !signalType.getPointeeType().isInteger(64))
    return op.emitError("P2P wait_signal requires an i64 signal");

  auto loop =
      scf::WhileOp::create(builder, loc, TypeRange{}, ValueRange{});

  Block *before = builder.createBlock(&loop.getBefore());
  builder.setInsertionPointToStart(before);
  Value observed =
      emit::acquireLoad64(builder, loc, signal->pointer);
  Value keepWaiting = arith::CmpIOp::create(
      builder, loc, arith::CmpIPredicate::ult, observed, op.getExpected());
  scf::ConditionOp::create(builder, loc, keepWaiting, ValueRange{});

  Block *after = builder.createBlock(&loop.getAfter());
  builder.setInsertionPointToStart(after);
  scf::YieldOp::create(builder, loc);
  return success();
}

LogicalResult lowerSystemFence(SystemFenceOp) {
  // A phase fence exists to order payload writes ahead of a separately
  // published queue head. Over peer memory the payload is ordinary stores and
  // every signal is a release-scope-system exchange, so the signal already
  // carries that ordering and there is no wire to fence against.
  return success();
}

LogicalResult lowerPublishHead(PublishHeadOp) {
  // Publication rings an mlx5 doorbell for externally constructed WQEs. Peer
  // memory has no queue, so the transfers are already visible when the
  // signal's release store retires.
  return success();
}

void emitSingleLaneSystemFence(Operation *insertionPoint) {
  OpBuilder builder(insertionPoint);
  Location loc = insertionPoint->getLoc();
  triton::ElementwiseInlineAsmOp::create(
      builder, loc, TypeRange{builder.getI32Type()},
      "{ .reg .pred first; .reg .u32 tid; "
      "mov.u32 tid, %tid.x; setp.eq.u32 first, tid, 0; "
      "mov.u32 $0, 0; @first fence.acq_rel.sys; }",
      "=r", /*isPure=*/false, /*pack=*/1, ValueRange{});
}

bool isFusibleFanoutSubmission(SubmitOp submission) {
  if (submission.getExternalPublication())
    return false;
  bool sawSignal = false;
  for (Value transfer : submission.getTransfers()) {
    Operation *def = transfer.getDefiningOp();
    if (auto signal = dyn_cast_or_null<PostSignalOp>(def)) {
      if (signal.getExpected())
        return false;
      sawSignal = true;
      continue;
    }
    if (isa_and_nonnull<PostPutOp, PostInlineOp>(def)) {
      // Do not reorder a payload transfer that follows a signal in the same
      // submission.
      if (sawSignal)
        return false;
      continue;
    }
    return false;
  }
  return sawSignal;
}

bool isSafeBetweenFanoutSubmissions(Operation *op) {
  if (op->getNumRegions() != 0)
    return false;
  if (isa<EndpointOp, BindRemoteRegionOp, BindLocalRegionOp, PostPutOp,
          PostInlineOp, PostSignalOp, PollOp>(op))
    return true;
  if (isa<triton::LoadOp>(op))
    return true;
  return isMemoryEffectFree(op);
}

// Group maximal runs of >= 2 consecutive independent P2P submissions in the
// same block so their payload stores can be issued in parallel ahead of one
// shared `fence.acq_rel.sys` followed by `st.relaxed.sys` signals.
llvm::DenseMap<Operation *, bool> findSharedFenceGroups(ModuleOp module) {
  llvm::DenseMap<Operation *, bool> groupEnd;
  module.walk([&](Block *block) {
    SmallVector<SubmitOp> currentRun;
    auto flushRun = [&]() {
      if (currentRun.size() >= 2) {
        for (std::size_t i = 0; i < currentRun.size(); ++i)
          groupEnd[currentRun[i].getOperation()] = (i + 1 == currentRun.size());
      }
      currentRun.clear();
    };
    for (Operation &op : *block) {
      if (auto submission = dyn_cast<SubmitOp>(&op)) {
        if (!isFusibleFanoutSubmission(submission)) {
          flushRun();
          continue;
        }
        if (!currentRun.empty() && submission.getProducerBarrier())
          flushRun();
        currentRun.push_back(submission);
        continue;
      }
      if (!currentRun.empty() && !isSafeBetweenFanoutSubmissions(&op))
        flushRun();
    }
    flushRun();
  });
  return groupEnd;
}

} // namespace

void LowerP2P::runOnOperation() {
  if (!hipDeviceLibrary.empty()) {
    if (!detached && !copyMode.empty()) {
      getOperation().emitError("HIP copy-mode selection requires a detached fragment");
      return signalPassFailure();
    }
    if (detached)
      getOperation()->setAttr("aboleth.hip-detached", UnitAttr::get(&getContext()));
    getOperation()->setAttr("aboleth.hip-device-library",
                            StringAttr::get(&getContext(), hipDeviceLibrary));
  }
  const bool detachedFragment = detached;
  const std::string mode = copyMode;
  const bool useReleaseStore = releaseStoreSignal;
  const bool useWideInline = wideInlineStores;
  const bool useElideStaging = elideStaging;
  const bool useSharedFence =
      sharedFence && useReleaseStore && !detachedFragment &&
      hipDeviceLibrary.empty();
  llvm::DenseMap<Operation *, bool> sharedFenceGroupEnd;
  if (useSharedFence)
    sharedFenceGroupEnd = findSharedFenceGroups(getOperation());
  SmallVector<PostSignalOp> deferredSignals;

  // Peer memory needs no queue: a submission is just its transfers, and
  // completion is established by the release store the signal already emits.
  auto lowerSubmission = [&](SubmitOp submission, PollOp) -> LogicalResult {
    if (submission.getExternalPublication())
      return submission.emitError(
          "P2P cannot delegate publication to an RDMA phase adapter");
    // A put ahead of the submission's last signal is published by that
    // signal's release (emitCooperativeFence).
    std::optional<std::size_t> lastSignal;
    if (failed(forEachTransfer(
            submission,
            [](PostPutOp, std::size_t) { return success(); },
            [&](PostSignalOp, std::size_t index) {
              lastSignal = index;
              return success();
            },
            /*onNop=*/{},
            [](PostInlineOp, std::size_t) { return success(); })))
      return failure();
    auto groupIt = sharedFenceGroupEnd.find(submission.getOperation());
    const bool inSharedGroup = (groupIt != sharedFenceGroupEnd.end());
    auto onPut = [&](PostPutOp put, std::size_t index) {
      return lowerPostPut(submission, put, detachedFragment, mode,
                          lastSignal && index < *lastSignal, useElideStaging);
    };
    auto onSignal = [&](PostSignalOp signal, std::size_t) -> LogicalResult {
      if (inSharedGroup) {
        deferredSignals.push_back(signal);
        return success();
      }
      return lowerPostSignal(submission, signal, detachedFragment,
                             useReleaseStore);
    };
    auto onInline = [&](PostInlineOp put, std::size_t) {
      return lowerPostInline(submission, put, detachedFragment, useWideInline);
    };
    if (failed(forEachTransfer(submission, onPut, onSignal, /*onNop=*/{},
                               onInline)))
      return failure();
    if (inSharedGroup && groupIt->second) {
      emitSingleLaneSystemFence(submission);
      for (PostSignalOp sig : deferredSignals) {
        if (failed(lowerPostSignal(submission, sig, /*detached=*/false,
                                   /*releaseStoreSignal=*/true,
                                   emit::StoreOrder::RelaxedSys)))
          return failure();
      }
      deferredSignals.clear();
    }
    return success();
  };

  auto lowerDrainOp = [&](DrainOp) -> LogicalResult {
    // A p2p put is complete when its stores retire, and the signal's
    // release-system exchange already publishes them: there is no queue to
    // drain, so `quiet` is vacuous — the same closed-form answer
    // lowerSystemFence and lowerPublishHead give.
    return success();
  };

  QueueLoweringHooks hooks;
  hooks.backendName = "P2P";
  hooks.requireUnusedTokens = true;
  hooks.lowerSubmission = lowerSubmission;
  hooks.lowerSystemFence = lowerSystemFence;
  hooks.lowerPublishHead = lowerPublishHead;
  hooks.lowerWaitSignal = lowerWaitSignal;
  hooks.lowerDrain = lowerDrainOp;
  if (failed(runQueueLowering(getOperation(), hooks)))
    signalPassFailure();
}

} // namespace mlir::aboleth
