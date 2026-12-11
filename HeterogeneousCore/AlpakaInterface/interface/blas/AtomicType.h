#ifndef HeterogeneousCore_AlpakaInterface_interface_blas_AtomicType_h
#define HeterogeneousCore_AlpakaInterface_interface_blas_AtomicType_h

#include "HeterogeneousCore/AlpakaInterface/interface/VecArray.h"
#include <concepts>
#include <type_traits>

namespace cms::alpakatools {
  /**
  * Concept satisfied by scalar types that can be used with the supported atomic operations.
  *
  * The type must be an integral or floating-point type with a size of either
  * 32 or 64 bits.
  **/
  template <typename T>
  concept AtomicCompatibleScalar =
      (std::integral<std::remove_cvref_t<T>> || std::floating_point<std::remove_cvref_t<T>>) &&
      (sizeof(std::remove_cvref_t<T>) == 4 || sizeof(std::remove_cvref_t<T>) == 8);

  /**
  * Trait used to extract the underlying scalar type used for atomic operations.
  *
  * Specializations provide a member type `type` for supported atomic-compatible types.
  **/

  template <typename T>
  struct AtomicTrait;

  template <AtomicCompatibleScalar T>
  struct AtomicTrait<T> {
    using type = std::remove_cvref_t<T>;
  };

  template <typename T, int N>
  struct AtomicTrait<cms::alpakatools::VecArray<T, N>> {
    using type = typename AtomicTrait<std::remove_cvref_t<T>>::type;
  };

  template <typename T>
  using AtomicCompatibleTypeT = typename AtomicTrait<std::remove_cvref_t<T>>::type;

  template <typename T>
  concept AtomicCompatibleType = requires { typename AtomicTrait<std::remove_cvref_t<T>>::type; };

  template <AtomicCompatibleScalar T>
  constexpr inline std::size_t n_atomic_elements() {
    return 1;
  }

  template <VecArrayType T>
  constexpr inline std::size_t n_atomic_elements() {
    return T::N;
  }
}  // namespace cms::alpakatools

#endif
