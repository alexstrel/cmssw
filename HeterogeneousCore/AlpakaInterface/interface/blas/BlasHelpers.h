#ifndef HeterogeneousCore_AlpakaInterface_interface_blas_BlasHelpers_h
#define HeterogeneousCore_AlpakaInterface_interface_blas_BlasHelpers_h

#include "HeterogeneousCore/AlpakaInterface/interface/blas/WarpIntrinsics.h"

#include <concepts>
#include <type_traits>

//using namespace cms::alpakatools;

template <typename ReducerT, typename ReduceT, std::size_t N>
concept VecArrayReducer = requires(ReducerT const& f,
                                   cms::alpakatools::VecArray<ReduceT, N> const& x,
                                   cms::alpakatools::VecArray<ReduceT, N> const& y) {
  { f(x, y) } -> std::same_as<cms::alpakatools::VecArray<ReduceT, N>>;
};

namespace extfloat {

  template <std::floating_point T>
  class ExtendedFloat;

  template <std::floating_point T>
  constexpr auto fastTwoSum(T a, T b) {
    const T s = cms::alpakatools::blas::warp::add_rn(a, b);
    const T z = cms::alpakatools::blas::warp::sub_rn(s, a);
    const T t = cms::alpakatools::blas::warp::sub_rn(b, z);

    return ExtendedFloat<T>{s, t};
  }

  template <std::floating_point T>
  constexpr auto twoSum(T a, T b) {
    const T s = cms::alpakatools::blas::warp::add_rn(a, b);

    const T a_prime = cms::alpakatools::blas::warp::sub_rn(s, b);
    const T b_prime = cms::alpakatools::blas::warp::sub_rn(s, a_prime);

    const T delta_a = cms::alpakatools::blas::warp::sub_rn(a, a_prime);
    const T delta_b = cms::alpakatools::blas::warp::sub_rn(b, b_prime);

    const T t = cms::alpakatools::blas::warp::add_rn(delta_a, delta_b);

    return ExtendedFloat<T>{s, t};
  }

  template <std::floating_point T>
  constexpr auto twoProd(T a, T b) {
    const T s = cms::alpakatools::blas::warp::mul_rn(a, b);
    const T t = cms::alpakatools::blas::warp::fma_rn(a, b, -s);

    return ExtendedFloat<T>{s, t};
  }

  enum class UpdateKind { UpdateLowComponent, UpdateHighComponent, InvalidUpdate };

  template <std::floating_point T>
  class ExtendedFloat {
  public:
    using value_type = T;

    constexpr ExtendedFloat() = default;

    constexpr ExtendedFloat(ExtendedFloat const&) = default;
    constexpr ExtendedFloat(ExtendedFloat&&) = default;

    constexpr ExtendedFloat& operator=(ExtendedFloat const&) = default;
    constexpr ExtendedFloat& operator=(ExtendedFloat&&) = default;

    template <std::floating_point S>
    constexpr ExtendedFloat(const S hi, const S lo) : reg{static_cast<T>(hi), static_cast<T>(lo)} {}

    template <std::floating_point S>
    constexpr ExtendedFloat(const S hi) : reg{static_cast<T>(hi), static_cast<T>(0.)} {}

    template <std::floating_point S>
    constexpr ExtendedFloat& operator=(ExtendedFloat<S> const& other) {
      reg[0] = static_cast<T>(other.high());
      reg[1] = static_cast<T>(other.low());
      return *this;
    }

    template <std::floating_point S>
    constexpr ExtendedFloat& operator=(S val) {
      reg[0] = static_cast<T>(val);
      reg[1] = T{0.};
      return *this;
    }

    constexpr T const highComponent() const { return reg[0]; }
    constexpr T const lowComponent() const { return reg[1]; }

    template <UpdateKind which_update = UpdateKind::InvalidUpdate>
    constexpr void accum(T const v) {
      if constexpr (which_update == UpdateKind::UpdateLowComponent) {
        reg[1] = cms::alpakatools::blas::warp::add_rn(reg[1], v);
      } else if constexpr (which_update == UpdateKind::UpdateHighComponent) {
        reg[0] = cms::alpakatools::blas::warp::add_rn(reg[0], v);
      } else {
        //nop
      }
    }

    template <bool extended_sum = false>
    constexpr auto aggregate() const {
      if constexpr (extended_sum) {
        return fastTwoSum(reg[0], reg[1]);
      } else {
        return cms::alpakatools::blas::warp::add_rn(reg[0], reg[1]);
      }
    }

  private:
    T reg[2]{};
  };

  template <typename T>
  struct is_extended_float : std::false_type {};

  template <std::floating_point T>
  struct is_extended_float<ExtendedFloat<T>> : std::true_type {};

  template <typename T>
  concept ExtendedFloatType = is_extended_float<std::remove_cvref_t<T>>::value;

  template <typename T>
  struct floating_value;

  template <ExtendedFloatType T>
  struct floating_value<T> {
    using type = typename std::remove_cvref_t<T>::value_type;
  };

  template <std::floating_point T>
  struct floating_value<T> {
    using type = std::remove_cvref_t<T>;
  };

  template <typename T>
  using FloatingValueT = typename floating_value<std::remove_cvref_t<T>>::type;

  template <std::floating_point T>
  constexpr ExtendedFloat<T> operator+(ExtendedFloat<T> const& x, ExtendedFloat<T> const& y) {
    constexpr bool use_fast_two_sum = true;

    auto hi_sum = twoSum(x.highComponent(), y.highComponent());

    auto const lo_sum = twoSum(x.lowComponent(), y.lowComponent());

    hi_sum.template accum<UpdateKind::UpdateLowComponent>(lo_sum.highComponent());

    auto v = hi_sum.template aggregate<use_fast_two_sum>();

    v.template accum<UpdateKind::UpdateLowComponent>(lo_sum.lowComponent());

    return v.template aggregate<use_fast_two_sum>();
  }

  template <std::floating_point T>
  constexpr ExtendedFloat<T> operator*(ExtendedFloat<T> const& x, ExtendedFloat<T> const& y) {
    constexpr bool use_fast_two_sum = true;
    auto hi_prod = twoProd(x.highComponent(), y.highComponent());

    T const p = cms::alpakatools::blas::warp::mul_rn(x.highComponent(), y.lowComponent());
    T const c = cms::alpakatools::blas::warp::fma_rn(x.lowComponent(), y.highComponent(), p);

    hi_prod.template accum<UpdateKind::UpdateLowComponent>(c);

    return hi_prod.template aggregate<use_fast_two_sum>();
  }

  template <std::floating_point T>
  constexpr T const Hi(ExtendedFloat<T> const& x) {
    return x.highComponent();
  }

  template <std::floating_point T>
  constexpr T const Lo(ExtendedFloat<T> const& x) {
    return x.lowComponent();
  }

}  // namespace extfloat

namespace multireduce {
  /**
 * @brief Compute warp size
 *
 * @param mask Input lane index in the warp
 * 
 * @return compute lane mask:
 */
  template <alpaka::concepts::Acc TAcc>
    requires(std::is_same_v<alpaka::AccToTag<TAcc>, alpaka::TagGpuCudaRt> ||
             std::is_same_v<alpaka::AccToTag<TAcc>, alpaka::TagGpuHipRt>)
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool isFullWarp(TAcc const& acc) {
    using warp_mask_t = decltype(alpaka::warp::activemask(acc));

    constexpr std::uint32_t w_extent = alpaka::warp::getSizeCompileTime<TAcc>();

    warp_mask_t const mask = alpaka::warp::activemask(acc);

    std::uint32_t const nActiveLanes = alpaka::popcount(acc, mask);

    return nActiveLanes == w_extent;
  }

  template <alpaka::concepts::Acc TAcc>
    requires std::is_same_v<alpaka::Dev<TAcc>, alpaka::DevCpu>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE bool isFullWarp(TAcc const& acc) {
    return true;
  }

  /**
 * @brief Compute warp size
 *
 * @param mask Input lane index in the warp
 * 
 * @return compute lane mask:
 */
  template <alpaka::concepts::Acc TAcc>
    requires(std::is_same_v<alpaka::AccToTag<TAcc>, alpaka::TagGpuCudaRt> ||
             std::is_same_v<alpaka::AccToTag<TAcc>, alpaka::TagGpuHipRt>)
  ALPAKA_FN_ACC ALPAKA_FN_INLINE constexpr std::int32_t getWarpSize() {
    return alpaka::warp::getSizeCompileTime<TAcc>();
  }

  template <alpaka::concepts::Acc TAcc>
    requires std::is_same_v<alpaka::Dev<TAcc>, alpaka::DevCpu>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE constexpr std::int32_t getWarpSize() {
    return 1;
  }

  /**
 * @brief Check that given lane is active in the custom lane mask
 *
 * @param mask Input mask.
 * @param mask Input lane index in the warp
 * 
 * @return True if active, otherwise false.
 */
  template <alpaka::concepts::Acc TAcc>
  constexpr auto isWorkLane(decltype(alpaka::warp::activemask(std::declval<TAcc&>())) const work_mask,
                            std::uint32_t const lane_idx) -> bool {
    return ((work_mask >> lane_idx) & 1);
  }

  /**
 * @brief Returns logical index for a given physical lane index based on custom lane mask.
 * logical lane idx corresponds to lane id within a virtual subgroup of the threads in a warp
 * @tparam TAcc Alpaka accelerator type.
 * 
 * @param acc Alpaka accelerator instance.
 * @param mask Input bitmask.
 * @param lane_idx imput phys. lane index
 * 
 * @return Index of the lane in the mask 
 */
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE auto getLogicalLaneIdx(TAcc const& acc,
                                                        decltype(alpaka::warp::activemask(std::declval<TAcc&>()))
                                                            const mask,
                                                        std::uint32_t const lane_idx) -> std::uint32_t {
    if (lane_idx == 0)
      return lane_idx;  // nothing to do, phys idx coincide with the logical one.
    using TMask = decltype(mask);

    const TMask lane_mask = mask & ((static_cast<TMask>(1U) << lane_idx) - 1);
    return alpaka::popcount(acc, lane_mask);  // Count 1s below current lane
  }

  /**
 * @brief Returns physical lane index for a given logical lane index based on custom lane mask.
 * physics lane idx corresponds to the lane id within a warp
 * @tparam TAcc Alpaka accelerator type.
 * 
 * @param acc Alpaka accelerator instance.
 * @param mask Input mask.
 * @param logical_lane_idx input logical lane index
 * 
 * @return Physical index of the lane in the mask 
 */
  template <alpaka::concepts::Acc TAcc>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE auto getPhysicalLaneIdx(TAcc const& acc,
                                                         decltype(alpaka::warp::activemask(std::declval<TAcc&>()))
                                                             const mask,
                                                         std::int32_t logical_lane_idx) -> std::uint32_t {
    using signed_TMask = std::make_signed_t<std::remove_cvref_t<decltype(mask)>>;

    if constexpr (std::is_same_v<alpaka::Dev<TAcc>, alpaka::DevCpu>)
      return 0;

    signed_TMask m = mask;

    while (logical_lane_idx--)
      m &= (m - 1);

    const auto pos = alpaka::ffs(acc, m);

    return static_cast<std::uint32_t>(pos - 1);
  }

  /**
 * @brief generic warp reduction
 *
 * @tparam TAcc Alpaka accelerator type.
 * 
 * @param acc Alpaka accelerator instance.
 * @param in input value to reduce
 * @param f reducer 
 * 
 * @return return reduced value (propagated to all lanes in the mask by default)
 */

  template <alpaka::concepts::Acc TAcc, typename ReduceT, typename ReducerT, bool all = true>
    requires std::is_arithmetic_v<ReduceT>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE auto warpReduce(TAcc const& acc,
                                                 ReduceT const in,
                                                 std::uint32_t const lane_idx,
                                                 const ReducerT func) -> ReduceT {
    constexpr unsigned int w_extent = getWarpSize<TAcc>();

    ReduceT result = in;

    if constexpr (std::is_same_v<alpaka::Dev<TAcc>, alpaka::DevCpu>)
      return result;

    CMS_UNROLL_LOOP
    for (unsigned int offset = w_extent / 2; offset > 0; offset /= 2) {
      auto const val = alpaka::warp::shfl_down(acc, result, offset, w_extent);

      result = func(result, val);
    }

    if constexpr (all)
      result = alpaka::warp::shfl(acc, result, 0, w_extent);

    return result;
  }

  /*
   * Same as above but for extended float reductions
   */

  template <alpaka::concepts::Acc TAcc, typename ReduceT, typename ReducerT, bool all = true>
    requires(extfloat::is_extended_float<std::remove_cvref_t<ReduceT>>::value)
  ALPAKA_FN_ACC ALPAKA_FN_INLINE auto warpReduce(TAcc const& acc,
                                                 ReduceT const& in,
                                                 std::uint32_t const lane_idx,
                                                 const ReducerT func) -> ReduceT {
    using BaseFloatT = extfloat::FloatingValueT<ReduceT>;

    constexpr unsigned int w_extent = getWarpSize<TAcc>();

    ReduceT result = in;

    if constexpr (std::is_same_v<alpaka::Dev<TAcc>, alpaka::DevCpu>)
      return result;

    using warp_mask_t = decltype(alpaka::warp::activemask(acc));

    warp_mask_t work_mask = alpaka::warp::activemask(acc);

    CMS_UNROLL_LOOP
    for (unsigned int offset = w_extent / 2; offset > 0; offset /= 2) {
      BaseFloatT hi =
          cms::alpakatools::blas::warp::shfl_down_mask(acc, work_mask, result.highComponent(), offset, w_extent);
      BaseFloatT lo =
          cms::alpakatools::blas::warp::shfl_down_mask(acc, work_mask, result.lowComponent(), offset, w_extent);

      work_mask = work_mask >> offset;
      if (isWorkLane<TAcc>(work_mask, lane_idx) == false)
        break;

      result = func(result, ReduceT{hi, lo});
    }

    if constexpr (all) {
      BaseFloatT hi = alpaka::warp::shfl(acc, result.highComponent(), 0, w_extent);
      BaseFloatT lo = alpaka::warp::shfl(acc, result.lowComponent(), 0, w_extent);

      return ReduceT{hi, lo};
    }

    return result;
  }

  /*
   * Same as above but for VecArray reductions
   */
  template <alpaka::concepts::Acc TAcc, typename ReduceT, int N, typename ReducerT, bool all = true>
    requires(VecArrayReducer<ReducerT, ReduceT, N> && std::is_arithmetic_v<ReduceT>)
  ALPAKA_FN_ACC ALPAKA_FN_INLINE auto warpReduce(TAcc const& acc,
                                                 cms::alpakatools::VecArray<ReduceT, N> const& in,
                                                 std::uint32_t const lane_idx,
                                                 const ReducerT func) -> cms::alpakatools::VecArray<ReduceT, N> {
    constexpr unsigned int w_extent = getWarpSize<TAcc>();

    cms::alpakatools::VecArray<ReduceT, N> result = in;

    if constexpr (std::is_same_v<alpaka::Dev<TAcc>, alpaka::DevCpu>)
      return result;

    using warp_mask_t = decltype(alpaka::warp::activemask(acc));

    warp_mask_t work_mask = alpaka::warp::activemask(acc);

    CMS_UNROLL_LOOP
    for (unsigned int offset = w_extent / 2; offset > 0; offset /= 2) {
      cms::alpakatools::VecArray<ReduceT, N> tmp{};
      CMS_UNROLL_LOOP
      for (int i = 0; i < N; i++) {
        tmp[i] = cms::alpakatools::blas::warp::shfl_down_mask(acc, work_mask, result[i], offset, w_extent);
      }

      work_mask = work_mask >> offset;
      if (isWorkLane<TAcc>(work_mask, lane_idx) == false)
        break;

      result = func(result, tmp);
    }

    if constexpr (all) {
      CMS_UNROLL_LOOP
      for (int i = 0; i < N; i++) {
        result[i] = alpaka::warp::shfl(acc, result[i], 0, w_extent);
      }
    }

    return result;
  }

  /**
 * @brief Sparse warp reduction
 *
 * @tparam TAcc Alpaka accelerator type.
 * 
 * @param acc Alpaka accelerator instance
 * @param mask input mask 
 * @param in input value to reduce
 * @param f reducer 
 * 
 * @return return reduced value (propagated to all lanes in the mask by default)
 */
  template <alpaka::concepts::Acc TAcc, typename ReduceT, typename ReducerT, bool all = true>
    requires std::is_arithmetic_v<ReduceT>
  ALPAKA_FN_ACC ALPAKA_FN_INLINE auto warpSparseReduce(TAcc const& acc,
                                                       decltype(alpaka::warp::activemask(std::declval<TAcc&>()))
                                                           const mask,
                                                       std::uint32_t const lane_idx,
                                                       ReduceT const in,
                                                       const ReducerT func) -> ReduceT {
    constexpr std::uint32_t w_extent = getWarpSize<TAcc>();

    if constexpr (std::is_same_v<alpaka::Dev<TAcc>, alpaka::DevCpu>)
      return mask == 0 ? 0 : in;

    // Non-active lanes must skip the reduction:
    if (isWorkLane<TAcc>(mask, lane_idx) == false) {
      return in;
    }

    std::uint32_t nActiveLanes = alpaka::popcount(acc, mask);  // count number of active lanes

    // First check if this is just a single active lane in the warp:
    if (nActiveLanes == 1)
      return in;

    //Compute the next power of two:
    const std::uint32_t pow2 = w_extent - cms::alpakatools::blas::clz(acc, nActiveLanes - 1);
    const std::uint32_t pow2_boundary = 1 << pow2;

    const std::uint32_t logical_lane_idx = getLogicalLaneIdx<TAcc>(acc, mask, lane_idx);

    ReduceT res = in;

    CMS_UNROLL_LOOP
    for (std::uint32_t offset = pow2_boundary / 2; offset > 0; offset /= 2) {
      const std::uint32_t logical_src_lane_idx = logical_lane_idx + offset;
      const std::uint32_t src_lane_idx =
          (logical_src_lane_idx < nActiveLanes) ? getPhysicalLaneIdx<TAcc>(acc, mask, logical_src_lane_idx) : lane_idx;

      const ReduceT neigh_res = cms::alpakatools::blas::warp::shfl_mask(acc, mask, res, src_lane_idx, w_extent);

      if (logical_src_lane_idx < nActiveLanes)
        res = func(res, neigh_res);
    }

    if constexpr (all) {
      const auto low_lane_idx = getPhysicalLaneIdx(acc, mask, 0);
      res = cms::alpakatools::blas::warp::shfl_mask(acc, mask, res, low_lane_idx, w_extent);
    }

    return res;
  }

  template <alpaka::concepts::Acc TAcc, typename ReduceT, typename ReducerT, bool all = true>
    requires(extfloat::is_extended_float<std::remove_cvref_t<ReduceT>>::value)
  ALPAKA_FN_ACC ALPAKA_FN_INLINE auto warpSparseReduce(TAcc const& acc,
                                                       decltype(alpaka::warp::activemask(std::declval<TAcc&>()))
                                                           const mask,
                                                       std::uint32_t const lane_idx,
                                                       ReduceT const in,
                                                       const ReducerT func) -> ReduceT {
    using BaseFloatT = extfloat::FloatingValueT<ReduceT>;

    constexpr std::uint32_t w_extent = getWarpSize<TAcc>();

    if constexpr (std::is_same_v<alpaka::Dev<TAcc>, alpaka::DevCpu>)
      return mask == 0 ? ReduceT{0.} : in;

    // Non-active lanes must skip the reduction:
    if (isWorkLane<TAcc>(mask, lane_idx) == false) {
      return in;
    }
    std::uint32_t nActiveLanes = alpaka::popcount(acc, mask);  // count number of active lanes

    // First check if this is just a single active lane in the warp:
    if (nActiveLanes == 1)
      return in;
    //Compute the next power of two:
    const std::uint32_t pow2 = w_extent - cms::alpakatools::blas::clz(acc, nActiveLanes - 1);
    const std::uint32_t pow2_boundary = 1 << pow2;

    const std::uint32_t logical_lane_idx = getLogicalLaneIdx<TAcc>(acc, mask, lane_idx);

    ReduceT res = in;

    CMS_UNROLL_LOOP
    for (std::uint32_t offset = pow2_boundary / 2; offset > 0; offset /= 2) {
      const std::uint32_t logical_src_lane_idx = logical_lane_idx + offset;
      const std::uint32_t src_lane_idx =
          (logical_src_lane_idx < nActiveLanes) ? getPhysicalLaneIdx<TAcc>(acc, mask, logical_src_lane_idx) : lane_idx;

      BaseFloatT const neigh_res_hi =
          cms::alpakatools::blas::warp::shfl_mask(acc, mask, res.highComponent(), src_lane_idx, w_extent);
      BaseFloatT const neigh_res_lo =
          cms::alpakatools::blas::warp::shfl_mask(acc, mask, res.lowComponent(), src_lane_idx, w_extent);

      ReduceT neigh_res{neigh_res_hi, neigh_res_lo};

      if (logical_src_lane_idx < nActiveLanes)
        res = func(res, neigh_res);
    }

    if constexpr (all) {
      const auto low_lane_idx = getPhysicalLaneIdx(acc, mask, 0);

      BaseFloatT const res_hi =
          cms::alpakatools::blas::warp::shfl_mask(acc, mask, res.highComponent(), low_lane_idx, w_extent);
      BaseFloatT const res_lo =
          cms::alpakatools::blas::warp::shfl_mask(acc, mask, res.lowComponent(), low_lane_idx, w_extent);

      return ReduceT{res_hi, res_lo};
    }

    return res;
  }

  template <alpaka::concepts::Acc TAcc,
            typename ReduceT,
            int N,
            typename ReducerT,
            typename TMask = decltype(alpaka::warp::activemask(std::declval<TAcc&>())),
            bool all = true>
    requires(VecArrayReducer<ReducerT, ReduceT, N> && std::is_arithmetic_v<ReduceT>)
  ALPAKA_FN_ACC ALPAKA_FN_INLINE auto warpSparseReduce(TAcc const& acc,
                                                       decltype(alpaka::warp::activemask(std::declval<TAcc&>()))
                                                           const mask,
                                                       std::uint32_t const lane_idx,
                                                       cms::alpakatools::VecArray<ReduceT, N> const& in,
                                                       const ReducerT f) -> cms::alpakatools::VecArray<ReduceT, N> {
    constexpr std::uint32_t w_extent = getWarpSize<TAcc>();

    if constexpr (std::is_same_v<alpaka::Dev<TAcc>, alpaka::DevCpu>)
      return mask == 0 ? 0 : in;

    // Non-active lanes must skip the reduction:
    if (isWorkLane<TAcc>(mask, lane_idx) == false) {
      return in;
    }

    std::uint32_t nActiveLanes = alpaka::popcount(acc, mask);  // count number of active lanes

    // First check if this is just a single active lane in the warp:
    if (nActiveLanes == 1)
      return in;

    //Compute the next power of two:
    const std::uint32_t pow2 = w_extent - cms::alpakatools::blas::clz(acc, nActiveLanes - 1);
    const std::uint32_t pow2_boundary = 1 << pow2;

    const std::uint32_t logical_lane_idx = getLogicalLaneIdx<TAcc>(acc, mask, lane_idx);

    cms::alpakatools::VecArray<ReduceT, N> res = in;

    CMS_UNROLL_LOOP
    for (std::uint32_t offset = pow2_boundary / 2; offset > 0; offset /= 2) {
      const std::uint32_t logical_src_lane_idx = logical_lane_idx + offset;
      const std::uint32_t src_lane_idx =
          (logical_src_lane_idx < nActiveLanes) ? getPhysicalLaneIdx<TAcc>(acc, mask, logical_src_lane_idx) : lane_idx;

      cms::alpakatools::VecArray<ReduceT, N> neigh_res{};
      CMS_UNROLL_LOOP
      for (int i = 0; i < N; i++) {
        neigh_res[i] = cms::alpakatools::blas::warp::shfl_mask(acc, mask, res, src_lane_idx, w_extent);
      }

      if (logical_src_lane_idx < nActiveLanes)
        res = f(res, neigh_res);
    }

    if constexpr (all) {
      const auto low_lane_idx = getPhysicalLaneIdx(acc, mask, 0);
      CMS_UNROLL_LOOP
      for (int i = 0; i < N; i++) {
        res[i] = alpaka::warp::shfl(acc, mask, res, low_lane_idx, w_extent);
      }
    }

    return res;
  }
}  // namespace multireduce
#endif
