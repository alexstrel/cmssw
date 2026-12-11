#ifndef HeterogeneousCore_AlpakaInterface_interface_blas_alpakaTransformer_h
#define HeterogeneousCore_AlpakaInterface_interface_blas_alpakaTransformer_h

#include "HeterogeneousCore/AlpakaInterface/interface/VecArray.h"
#include "HeterogeneousCore/AlpakaInterface/interface/blas/BlasHelpers.h"

/**
 *  Collection of the transform kernels
 */

namespace cms::alpakatools {
  namespace transform {
    /**
     * Concept NonBoolIntegral excludes boolean types
     * */
    template <typename T>
    concept NonBoolIntegral = std::integral<std::remove_cvref_t<T>> && !std::same_as<std::remove_cvref_t<T>, bool>;

    /**
     * Concept  AreAllIntegralType checks that all provided types are integral (non-boolean) types.
     * */
    template <typename... T>
    concept AreAllIntegralType = (NonBoolIntegral<T> && ...);

    /**
     * Concept  AreAllFloatingPointType checks that all provided types are floating point types.
     * */
    template <typename... T>
    concept AreAllFloatingPointType = (std::floating_point<std::remove_cvref_t<T>> && ...);

    /**
     * Concept  AreAllFloatingPointType checks that all provided types are arithmetic types.
     * */
    template <typename... T>
    concept AreAllArithmeticType = sizeof...(T) > 0 && (AreAllIntegralType<T...> || AreAllFloatingPointType<T...>);

    template <typename... T>
      requires AreAllArithmeticType<T...>
    struct SloppyPrecisionSelector;

    /**
    * @brief Selects the scalar type with the lowest numerical precision
    *        among the underlying scalar types of an algebraic operation.
    *
    * Specializations expose the selected type through the member alias `type`.
    * */

    template <typename T>
    struct SloppyPrecisionSelector<T> {
      using type = std::remove_cvref_t<T>;
    };

    template <typename T, typename U, typename... V>
      requires AreAllArithmeticType<T, U, V...>
    struct SloppyPrecisionSelector<T, U, V...> {
    private:
      using t = std::remove_cvref_t<T>;
      using u = std::remove_cvref_t<U>;

      using tu = std::conditional_t<(std::numeric_limits<t>::digits <= std::numeric_limits<u>::digits), t, u>;

    public:
      using type = typename SloppyPrecisionSelector<tu, V...>::type;
    };

    template <typename... T>
      requires AreAllArithmeticType<T...>
    using sloppy_precision_t = typename SloppyPrecisionSelector<T...>::type;

    template <int n, bool use_sloppy = false>
    struct addBatched {
      template <typename Tx, typename Ty>
        requires VecArrayType<cms::alpakatools::VecArray<Tx *, n>> && VecArrayType<cms::alpakatools::VecArray<Ty *, n>>
      ALPAKA_FN_ACC void operator()(cms::alpakatools::VecArray<Tx *, n> const &x,
                                    cms::alpakatools::VecArray<Ty *, n> const &y,
                                    int i,
                                    int j,
                                    int k) {
        using x_t = std::remove_cvref_t<Tx>;
        using y_t = std::remove_cvref_t<Ty>;

        using ComputeT = std::conditional_t<use_sloppy, sloppy_precision_t<x_t, y_t>, y_t>;

        const ComputeT x_ = static_cast<ComputeT>(x[k][i]);
        const ComputeT y_ = static_cast<ComputeT>(y[k][i]);

        y[k][i] = static_cast<y_t>(x_ + y_);
      }
      //constexpr int flops() const { return 2; }  //! flops per element
    };

    template <int n, bool use_sloppy = false>
    struct subBatched {
      template <typename Tx, typename Ty>
        requires VecArrayType<cms::alpakatools::VecArray<Tx *, n>> && VecArrayType<cms::alpakatools::VecArray<Ty *, n>>
      ALPAKA_FN_ACC void operator()(cms::alpakatools::VecArray<Tx *, n> const &x,
                                    cms::alpakatools::VecArray<Ty *, n> const &y,
                                    int i,
                                    int j,
                                    int k) {
        using x_t = std::remove_cvref_t<Tx>;
        using y_t = std::remove_cvref_t<Ty>;

        using ComputeT = std::conditional_t<use_sloppy, sloppy_precision_t<x_t, y_t>, y_t>;

        const ComputeT x_ = static_cast<ComputeT>(x[k][i]);
        const ComputeT y_ = static_cast<ComputeT>(y[k][i]);

        y[k][i] = static_cast<y_t>(x_ - y_);
      }
      //constexpr int flops() const { return 2; }  //! flops per element
    };

    enum class ScaledArg { First = 1, Second = 2, Both = 0 };

    template <typename DataT, int n, ScaledArg whichArgToScale = ScaledArg::Both, bool useSloppy = false>
    struct scaledAddBatched {
      const DataT a;
      const DataT b;

      // compute ax + by
      scaledAddBatched(const DataT &a, const DataT &b) : a(a), b(b) {}

      // compute ax + y
      explicit scaledAddBatched(const DataT &a)
        requires(whichArgToScale == ScaledArg::First)
          : a(a), b{0} {}

      // compute x + ay
      explicit scaledAddBatched(const DataT &b)
        requires(whichArgToScale == ScaledArg::Second)
          : a{0}, b(b) {}

      template <alpaka::concepts::Acc TAcc, typename Tx, typename Ty>
        requires VecArrayType<cms::alpakatools::VecArray<Tx *, n>> && VecArrayType<cms::alpakatools::VecArray<Ty *, n>>
      ALPAKA_FN_ACC void operator()(TAcc const &acc,
                                    cms::alpakatools::VecArray<Tx *, n> const &x,
                                    cms::alpakatools::VecArray<Ty *, n> const &y,
                                    int i,
                                    int j,
                                    int k) {
        using x_t = std::remove_cvref_t<Tx>;
        using y_t = std::remove_cvref_t<Ty>;

        using ComputeT = std::conditional_t<useSloppy, sloppy_precision_t<x_t, y_t, DataT>, y_t>;

        const ComputeT x_ = static_cast<ComputeT>(x[k][i]);
        const ComputeT y_ = static_cast<ComputeT>(y[k][i]);

        if constexpr (whichArgToScale == ScaledArg::First) {
          const ComputeT a_ = static_cast<ComputeT>(a);
          const ComputeT res = alpaka::math::fma(acc, a_, x_, y_);
          y[k][i] = static_cast<y_t>(res);
        } else if constexpr (whichArgToScale == ScaledArg::Second) {
          const ComputeT b_ = static_cast<ComputeT>(b);
          const ComputeT res = alpaka::math::fma(acc, x_, b_, y_);
          y[k][i] = static_cast<y_t>(res);
        } else {
          const ComputeT a_ = static_cast<ComputeT>(a) * x_;
          const ComputeT b_ = static_cast<ComputeT>(b);
          const ComputeT res = alpaka::math::fma(acc, a_, b_, y_);
          y[k][i] = static_cast<y_t>(res);
        }
      }
      constexpr int flops() const {
        return (whichArgToScale == ScaledArg::First || whichArgToScale == ScaledArg::Second ? 3 : 4);
      }  //! flops per element
    };

    /*
     * What kind of reduction to perform:
     * Default - simply return reduction val (optional: in extended float format)
     * Norm2 - return norm squared val 
     */
    enum class ReduceKind { Default = 1, Norm2 = 2 };

    template <typename ReduceT,
              typename DataT,
              int n,
              ScaledArg whichArgToScale = ScaledArg::Both,
              ReduceKind kind = ReduceKind::Default,
              bool useSloppy = false>
    struct scaledAddReduceBatched {
      const DataT a;
      const DataT b;

      // compute ax + by and then return y (default) or y*y (norm2) per site (in extended format if requested)
      scaledAddReduceBatched(const DataT &a, const DataT &b) : a(a), b(b) {}

      // compute ax + y and then return  y (default) or y*y (norm2) per site (in extended format if requested)
      explicit scaledAddReduceBatched(const DataT &a)
        requires(whichArgToScale == ScaledArg::First)
          : a(a), b{0} {}

      // compute x + ay and then return  y (default) or y*y (norm2) per site (in extended format if requested)
      explicit scaledAddReduceBatched(const DataT &b)
        requires(whichArgToScale == ScaledArg::Second)
          : a{0}, b(b) {}

      template <alpaka::concepts::Acc TAcc, typename Tx, typename Ty>
        requires VecArrayType<cms::alpakatools::VecArray<Tx *, n>> && VecArrayType<cms::alpakatools::VecArray<Ty *, n>>
      ALPAKA_FN_ACC auto operator()(TAcc const &acc,
                                    cms::alpakatools::VecArray<Tx *, n> const &x,
                                    cms::alpakatools::VecArray<Ty *, n> const &y,
                                    int i,
                                    int j,
                                    int k) {
        using x_t = std::remove_cvref_t<Tx>;
        using y_t = std::remove_cvref_t<Ty>;

        using ComputeT = std::conditional_t<useSloppy, sloppy_precision_t<x_t, y_t, DataT>, y_t>;

        const ComputeT x_ = static_cast<ComputeT>(x[k][i]);
        const ComputeT y_ = static_cast<ComputeT>(y[k][i]);

        ComputeT res;

        if constexpr (whichArgToScale == ScaledArg::First) {
          const ComputeT a_ = static_cast<ComputeT>(a);
          res = alpaka::math::fma(acc, a_, x_, y_);
          y[k][i] = static_cast<y_t>(res);
        } else if constexpr (whichArgToScale == ScaledArg::Second) {
          const ComputeT b_ = static_cast<ComputeT>(b);
          res = alpaka::math::fma(acc, x_, b_, y_);
          y[k][i] = static_cast<y_t>(res);
        } else {
          const ComputeT a_ = static_cast<ComputeT>(a) * x_;
          const ComputeT b_ = static_cast<ComputeT>(b);
          res = alpaka::math::fma(acc, a_, b_, y_);
          y[k][i] = static_cast<y_t>(res);
        }

        if constexpr (extfloat::is_extended_float<ReduceT>::value) {
          using ReduceFloatT = extfloat::FloatingValueT<ReduceT>;
          return kind == ReduceKind::Default ? ReduceT(res, static_cast<ReduceFloatT>(0))
                                             : extfloat::twoProd<ReduceFloatT>(res, res);
        } else {
          return kind == ReduceKind::Default ? static_cast<ReduceT>(res) : static_cast<ReduceT>(res * res);
        }
      }
      constexpr int flops() const {
        return (whichArgToScale == ScaledArg::First || whichArgToScale == ScaledArg::Second ? 4 : 5);
      }  //! flops per element
    };

  }  // namespace transform
}  // namespace cms::alpakatools

#endif
