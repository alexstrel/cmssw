#ifndef HeterogeneousCore_AlpakaInterface_interface_blas_ExtendedFloat_h
#define HeterogeneousCore_AlpakaInterface_interface_blas_ExtendedFloat_h

#include "HeterogeneousCore/AlpakaInterface/interface/blas/WarpIntrinsics.h"

#include <concepts>
#include <type_traits>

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

#endif
