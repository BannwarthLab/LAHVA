/// @file level1.cpp
/// @brief CPU C++ template implementations of Level-1 BLAS operations.
///
/// Provides C++ template functions for Level-1 BLAS vector-vector operations including
/// inner products, norms, vector addition, and scaling. Functions accept Matrix<T> and
/// Vector<T> types and forward to lower-level pointer-based CBLAS routines.

#include "../utils/utils.hpp"
#include "impl/blas/cpu/level1.h"
#include "impl/blas/cpu/level1.hpp"
#include "linalg.hpp"

namespace lahva
{
    namespace cpu
    {
        ///Dot product routines////////////////////////////////////////////////////////////////////

        /// @brief Computes the inner product of two tensors treated as vectors.
        ///
        /// Performs result = X^T * Y where X and Y are tensors with the same size.
        ///
        /// @tparam T Numerical element type (double, float).
        /// @param X First input tensor.
        /// @param Y Second input tensor.
        /// @return The inner product of tensors X and Y.
        template<typename T>
        T InnerVectorProduct(const Tensor_<T> &X, const Tensor_<T> &Y)
        {
            check_equal_size(X, Y);
            return InnerVectorProduct(X.size(), X.data(), Y.data());
        };

        /// @brief Computes the inner product of two tensors treated as vectors with strides.
        ///
        /// Performs result = X^T * Y where X and Y are tensors with the same size and specified strides.
        ///
        /// @tparam T Numerical element type (double, float).
        /// @param X First input tensor.
        /// @param strideX Stride between consecutive elements in tensor X.
        /// @param Y Second input tensor.
        /// @param strideY Stride between consecutive elements in tensor Y.
        /// @return The inner product of tensors X and Y.
        template<typename T>
        T InnerVectorProduct(const Tensor_<T> &X, const size_t strideX, const Tensor_<T> &Y, const size_t strideY)
        {
            return InnerVectorProduct(strided_count(X, strideX, Y, strideY), X.data(), strideX, Y.data(), strideY);
        };

        /// @brief Computes the addition of a scaled tensor to another tensor with specified strides.
        ///
        /// Performs y = y + a * x where x and y are tensors with specified strides.
        ///
        /// @tparam T Numerical element type (double, float).
        /// @param a Scalar multiplier for tensor x.
        /// @param x Input tensor x (not modified).
        /// @param ix Stride between consecutive elements in tensor x.
        /// @param y Input-output tensor y (destination / input-output).
        /// @param iy Stride between consecutive elements in tensor y.
        template<typename T>
        void AddVectors(const T a, const Tensor_<T> &x, const size_t ix, Tensor_<T> &y, const size_t iy)
        {
            AddVectors(strided_count(x, ix, y, iy), a, x.data(), ix, y.data(), iy);
        };

        /// @brief Computes the addition of a scaled tensor to another tensor (mixed precision version).
        ///
        /// Performs y = y + a * x where tensors x and y may have different element types.
        /// Useful for mixed-precision convenience calls.
        ///
        /// @tparam T Numerical element type of tensor x.
        /// @tparam U Numerical element type of tensor y.
        /// @param a Scalar multiplier for tensor x (cast to T).
        /// @param x Input tensor x (not modified).
        /// @param y Input-output tensor y (destination / input-output).
        template<typename T, typename U>
        void AddVectors(const double a, const Tensor_<T> &x, Tensor_<U> &y)
        {
            check_equal_size(x, y);
            if constexpr (std::is_same_v<T, U>)
            {
                AddVectors(x.size(), (T)a, x.data(), y.data());
                return;
            }
            else
            {
            #pragma omp parallel for shared(x, y)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(x.size()); i++)
            {
                y.data()[i] = static_cast<U>(a * x.data()[i] + y.data()[i]);
            }
            }
        }


        // Copy routines////////////////////////////////////////////////////////////////////
        /// @brief Copies elements from one tensor to another.
        ///
        /// Performs element-wise copy: y = x.
        ///
        /// @tparam T Numerical element type of both tensors.
        /// @param x Source tensor (not modified).
        /// @param y Destination tensor (overwritten).
        template<typename T>
        void CopyVectors(const Tensor_<T> &x, Tensor_<T> &y)
        {
            check_equal_size(x, y);
            CopyVectors(x.size(), x.data(), y.data());
        }

        /// @brief Copies elements from one tensor to another (mixed precision version).
        ///
        /// Performs element-wise type conversion: y[i] = (U)x[i].
        ///
        /// @tparam T Numerical element type of source tensor.
        /// @tparam U Numerical element type of destination tensor.
        /// @param x Source tensor (not modified).
        /// @param y Destination tensor (overwritten).
        template<typename T, typename U>
        void CopyVectors(const Tensor_<T> &x, Tensor_<U> &y)
        {
            if constexpr (std::is_same_v<T, U>)
            {
                CopyVectors(x.size(), x.data(), y.data());
                return;
            }
            else
            {
                check_equal_size(x, y);
            #pragma omp parallel for shared(x, y)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(x.size()); i++)
            {
                y.data()[i] = static_cast<U>(x.data()[i]);
            }
        }
        }

        /// @brief Copies elements from one tensor to another with specified strides.
        ///
        /// Performs element-wise copy with strides: y = x.
        ///
        /// @tparam T Numerical element type of both tensors.
        /// @param x Source tensor (not modified).
        /// @param ix Stride between consecutive elements in tensor x.
        /// @param y Destination tensor (overwritten).
        /// @param iy Stride between consecutive elements in tensor y.
        template<typename T>
        void CopyVectors(const Tensor_<T> &x, size_t ix, Tensor_<T> &y, size_t iy)
        {
            CopyVectors(strided_count(x, ix, y, iy), x.data(), ix, y.data(), iy);
        }

        // Swap routines////////////////////////////////////////////////////////////////////
       /// @brief Swaps elements of two tensors.
       ///
       /// Performs element-wise swap: x <-> y (unit stride version).
       ///
       /// @tparam T Numerical element type of both tensors.
       /// @param x First input-output tensor.
       /// @param y Second input-output tensor.
       template<typename T>
        void SwapVectors(Tensor_<T> &x, Tensor_<T> &y)
        {
            check_equal_size(x, y);
            SwapVectors(x.size(), x.data(), y.data());
        }


       /// @brief Swaps elements of two tensors with specified strides.
       ///
       /// Performs element-wise swap with strides: x <-> y.
       ///
       /// @tparam T Numerical element type of both tensors.
       /// @param x First input-output tensor.
       /// @param ix Stride between consecutive elements in tensor x.
       /// @param y Second input-output tensor.
       /// @param iy Stride between consecutive elements in tensor y.
        template<typename T>
        void SwapVectors(Tensor_<T> &x, size_t ix, Tensor_<T> &y, size_t iy)
        {
            SwapVectors(strided_count(x, ix, y, iy), x.data(), ix, y.data(), iy);
        }

        // Scale routines////////////////////////////////////////////////////////////////////
        /// @brief Scales a tensor by a scalar multiplier.
        ///
        /// Performs: x = a * x (unit stride version).
        ///
        /// @tparam T Numerical element type of the tensor.
        /// @param a Scalar multiplier for tensor x.
        /// @param x Input-output tensor to be scaled.
        template<typename T>
        void ScaleVector(const T a, Tensor_<T> &x)
        {
            ScaleVector(x.size(), a, x.data());
        }

        /// @brief Scales a tensor by a scalar multiplier with stride.
        ///
        /// Performs: x = a * x with specified stride.
        ///
        /// @tparam T Numerical element type of the tensor.
        /// @param a Scalar multiplier for tensor x.
        /// @param x Input-output tensor to be scaled.
        /// @param ix Stride between consecutive elements in tensor x.
        template<typename T>
        void ScaleVector(const T a, Tensor_<T> &x, size_t ix)
        {
            ScaleVector(strided_count(x, ix), a, x.data(), ix);
        };

        // Extrema in Vector routines////////////////////////////////////////////////////////
        /// @brief Finds the index of the element with the maximum absolute value in a tensor.
        ///
        /// Returns the index of the element with the maximum absolute value.
        ///
        /// @tparam T Numerical element type of the tensor.
        /// @param x Input tensor.
        /// @return Index (0-based) of the element with the maximum absolute value.
        template<typename T>
        int IndexMaxFromVector(const Tensor_<T> &x)
        {
            return IndexMaxFromVector(x.size(), x.data());
        }


        /// @brief Finds the index of the element with the maximum absolute value in a tensor with stride.
        ///
        /// Returns the index of the element with the maximum absolute value.
        ///
        /// @tparam T Numerical element type of the tensor.
        /// @param x Input tensor.
        /// @param ix Stride between consecutive elements in tensor x.
        /// @return Index (0-based) of the element with the maximum absolute value.
        template<typename T>
        int IndexMaxFromVector(const Tensor_<T> &x, const size_t ix)
        {
            return IndexMaxFromVector(strided_count(x, ix), x.data(), ix);
        }

        //// Explicit template instantiations
        template double InnerVectorProduct<double>(const Tensor_<double> &X, const Tensor_<double> &Y);
        template float InnerVectorProduct<float>(const Tensor_<float> &X, const Tensor_<float> &Y);
        template double InnerVectorProduct<double>(const Tensor_<double> &X, const size_t strideX, const Tensor_<double> &Y, const size_t strideY);
        template float InnerVectorProduct<float>(const Tensor_<float> &X, const size_t strideX, const Tensor_<float> &Y, const size_t strideY);
        ////
        template void AddVectors<double>(const double a, const Tensor_<double> &x, const size_t ix, Tensor_<double> &y, const size_t iy);
        template void AddVectors<float>(const float a, const Tensor_<float> &x, const size_t ix, Tensor_<float> &y, const size_t iy);
        template void AddVectors<double, double>(const double a, const Tensor_<double> &x, Tensor_<double> &y);
        template void AddVectors<float, float>(const double a, const Tensor_<float> &x, Tensor_<float> &y);
        template void AddVectors<double, float>(const double a, const Tensor_<double> &x, Tensor_<float> &y);
        template void AddVectors<float, double>(const double a, const Tensor_<float> &x, Tensor_<double> &y);
        ////
        template void CopyVectors<double, double>(const Tensor_<double> &x, Tensor_<double> &y);
        template void CopyVectors<float, float>(const Tensor_<float> &x, Tensor_<float> &y);
        template void CopyVectors<double, float>(const Tensor_<double> &x, Tensor_<float> &y);
        template void CopyVectors<float, double>(const Tensor_<float> &x, Tensor_<double> &y);
        template void CopyVectors<double>(const Tensor_<double> &x, size_t ix, Tensor_<double> &y, size_t iy);
        template void CopyVectors<float>(const Tensor_<float> &x, size_t ix, Tensor_<float> &y, size_t iy);
        ////
        template void SwapVectors<double>(Tensor_<double> &x, Tensor_<double> &y);
        template void SwapVectors<float>(Tensor_<float> &x, Tensor_<float> &y);
        template void SwapVectors<double>(Tensor_<double> &x, size_t ix, Tensor_<double> &y, size_t iy);
        template void SwapVectors<float>(Tensor_<float> &x, size_t ix, Tensor_<float> &y, size_t iy);
        ////
        template void ScaleVector<double>(const double a, Tensor_<double> &x);
        template void ScaleVector<float>(const float a, Tensor_<float> &x);
        template void ScaleVector<double>(const double a, Tensor_<double> &x, size_t ix);
        template void ScaleVector<float>(const float a, Tensor_<float> &x, size_t ix);
        ////
        template int IndexMaxFromVector<double>(const Tensor_<double> &x);
        template int IndexMaxFromVector<float>(const Tensor_<float> &x);
        template int IndexMaxFromVector<double>(const Tensor_<double> &x, const size_t ix);
        template int IndexMaxFromVector<float>(const Tensor_<float> &x, const size_t ix);
    } // namespace cpu
} // namespace lahva