/// @file additional-level2.cpp
/// @brief GPU implementations of additional Level-2 matrix operations.
///
/// Implements GPU versions of additional matrix operations including scaled matrix addition
/// with optional transposition using NVIDIA's cuBLAS library.

#include "impl/gpu/utils.hpp"
#include "impl/blas/gpu/additional-level2.hpp"
#include "linalg.hpp"
#include "runtime.hpp"
#include <type_traits>
namespace lahva
{
    namespace gpu
    {
        /// @brief Computes scaled matrix addition C = alpha*A + beta*B for double-precision (DGEAM).
        ///
        /// Performs general matrix addition with optional transposition of input matrices.
        /// Supports C = alpha*A + beta*B, C = alpha*A^T + beta*B, and other transpose combinations.
        ///
        /// @param cudart CUDA runtime instance.
        /// @param Ta Transposition flag for matrix A ('N' or 'T').
        /// @param Tb Transposition flag for matrix B ('N' or 'T').
        /// @param alpha Scalar factor for matrix A.
        /// @param a Input double-precision matrix.
        /// @param b Input double-precision matrix.
        /// @param beta Scalar factor for matrix B.
        /// @param c Output double-precision matrix, replaced with result.
        template<>
        void AddMatrices<double>(const CudaRuntime& cudart, const char* Ta, const char* Tb, const double alpha, const Matrix_<double>& a, const Matrix_<double>& b,
        const double beta, Matrix_<double>& c)
        {
            cublasOperation_t transa = get_trans(Ta);
            cublasOperation_t transb = get_trans(Tb);

            check_device_alloc( cudart, a);
            check_device_alloc( cudart, b);
            check_device_alloc( cudart, c);

            int m, n;
            std::tie(m, n) = check_same_shape_mm(a, b, c, transa, transb);

            size_t lda = get_leading(m, n, transa);
            size_t ldb = get_leading(m, n, transb);
            size_t ldc = get_leading(m, n);

            cudart.cublasSetStream_();
            get_cublas_error(cublasDgeam(cudart.handle, transa, transb, m, n, &alpha, a.gpu_data(), lda, &beta, b.gpu_data(), ldb, c.gpu_data(), ldc));
        };

        /// @brief Computes scaled matrix addition C = alpha*A + beta*B for single-precision (SGEAM).
        ///
        /// Performs general matrix addition with optional transposition of input matrices.
        /// Supports C = alpha*A + beta*B, C = alpha*A^T + beta*B, and other transpose combinations.
        ///
        /// @param cudart CUDA runtime instance.
        /// @param Ta Transposition flag for matrix A ('N' or 'T').
        /// @param Tb Transposition flag for matrix B ('N' or 'T').
        /// @param alpha Scalar factor for matrix A.
        /// @param a Input single-precision matrix.
        /// @param b Input single-precision matrix.
        /// @param beta Scalar factor for matrix B.
        /// @param c Output single-precision matrix, replaced with result.
        template<>
        void AddMatrices<float>(const CudaRuntime& cudart, const char* Ta, const char* Tb, const float alpha, const Matrix_<float>& a, const Matrix_<float>& b,
        const float beta, Matrix_<float>& c)
        {
            cublasOperation_t transa = get_trans(Ta);
            cublasOperation_t transb = get_trans(Tb);

            check_device_alloc( cudart, a);
            check_device_alloc( cudart, b);
            check_device_alloc( cudart, c);

            int m, n;
            std::tie(m, n) = check_same_shape_mm(a, b, c, transa, transb);

            size_t lda = get_leading(m, n, transa);
            size_t ldb = get_leading(m, n, transb);
            size_t ldc = get_leading(m, n);

            cudart.cublasSetStream_();
            get_cublas_error(cublasSgeam(cudart.handle, transa, transb, m, n, &alpha, a.gpu_data(), lda, &beta, b.gpu_data(), ldb, c.gpu_data(), ldc));
        };

        /// @brief Computes scaled matrix addition with default parameters for double-precision (DGEAM).
        ///
        /// Performs general matrix addition with matrices passed in different argument order.
        /// Parameters have defaults: Ta defaults to "N", Tb defaults to "N".
        ///
        /// @param cudart CUDA runtime instance.
        /// @param a Input double-precision matrix.
        /// @param b Input double-precision matrix.
        /// @param c Output double-precision matrix, replaced with result.
        /// @param alpha Scalar factor for matrix A.
        /// @param beta Scalar factor for matrix B.
        /// @param Ta Transposition flag for matrix A ('N' or 'T').
        /// @param Tb Transposition flag for matrix B ('N' or 'T').
        template<>
        void AddMatrices<double>(const CudaRuntime& cudart, const Matrix_<double>& a, const Matrix_<double>& b, Matrix_<double>& c,
        const double alpha, const double beta, const char* Ta, const char* Tb)
        {
            cublasOperation_t transa = get_trans(Ta);
            cublasOperation_t transb = get_trans(Tb);

            check_device_alloc( cudart, a);
            check_device_alloc( cudart, b);
            check_device_alloc( cudart, c);

            int m, n;
            std::tie(m, n) = check_same_shape_mm(a, b, c, transa, transb);

            size_t lda = get_leading(m, n, transa);
            size_t ldb = get_leading(m, n, transb);
            size_t ldc = get_leading(m, n);

            cudart.cublasSetStream_();
            get_cublas_error(cublasDgeam(cudart.handle, transa, transb, m, n, &alpha, a.gpu_data(), lda, &beta, b.gpu_data(), ldb, c.gpu_data(), ldc));
        };

        /// @brief Computes scaled matrix addition with default parameters for single-precision (SGEAM).
        ///
        /// Performs general matrix addition with matrices passed in different argument order.
        /// Parameters have defaults: Ta defaults to "N", Tb defaults to "N".
        ///
        /// @param cudart CUDA runtime instance.
        /// @param a Input single-precision matrix.
        /// @param b Input single-precision matrix.
        /// @param c Output single-precision matrix, replaced with result.
        /// @param alpha Scalar factor for matrix A.
        /// @param beta Scalar factor for matrix B.
        /// @param Ta Transposition flag for matrix A ('N' or 'T').
        /// @param Tb Transposition flag for matrix B ('N' or 'T').
        template<>
        void AddMatrices<float>(const CudaRuntime& cudart, const Matrix_<float>& a, const Matrix_<float>& b, Matrix_<float>& c,
        const float alpha , const float beta, const char* Ta, const char* Tb)
        {
            cublasOperation_t transa = get_trans(Ta);
            cublasOperation_t transb = get_trans(Tb);

            check_device_alloc( cudart, a);
            check_device_alloc( cudart, b);
            check_device_alloc( cudart, c);

            int m, n;
            std::tie(m, n) = check_same_shape_mm(a, b, c, transa, transb);

            size_t lda = get_leading(m, n, transa);
            size_t ldb = get_leading(m, n, transb);
            size_t ldc = get_leading(m, n);

            cudart.cublasSetStream_();
            get_cublas_error(cublasSgeam(cudart.handle, transa, transb, m, n, &alpha, a.gpu_data(), lda, &beta, b.gpu_data(), ldb, c.gpu_data(), ldc));
        };

        /// @brief Calls cuBLAS ?dgmm for a diagonal and a dense matrix.
        ///
        /// @param cudart CUDA runtime instance.
        /// @param side CUBLAS_SIDE_LEFT for diag(d) * A, CUBLAS_SIDE_RIGHT for A * diag(d).
        /// @param d Diagonal, length m (left) or n (right).
        /// @param a Input matrix A, shape (m x n).
        /// @param c Output matrix C, shape (m x n), may be the same matrix as A.
        template <typename T>
        static void diag_matrix_dgmm(const CudaRuntime &cudart, const cublasSideMode_t side, const Vector_<T> &d, const Matrix_<T> &a, Matrix_<T> &c)
        {
            check_device_alloc(cudart, d);
            check_device_alloc(cudart, a);
            check_device_alloc(cudart, c);

            int m, n;
            std::tie(m, n) = check_size_diag(d, a, c, side);

            size_t ld = get_leading(m, n);
            cudart.cublasSetStream_();
            if constexpr (std::is_same_v<T, double>)
            {
                get_cublas_error(cublasDdgmm(cudart.handle, side, m, n, a.gpu_data(), ld, d.gpu_data(), 1, c.gpu_data(), ld));
            }
            else
            {
                get_cublas_error(cublasSdgmm(cudart.handle, side, m, n, a.gpu_data(), ld, d.gpu_data(), 1, c.gpu_data(), ld));
            }
        }

        /// @brief Multiply a diagonal matrix with a dense matrix: C = diag(d) * A
        ///
        /// Scales row i of A by d[i].
        /// C may be the same matrix as A, in which case A is overwritten.
        ///
        /// @tparam T Numerical element type (double, float).
        /// @param cudart CUDA runtime instance.
        /// @param d Diagonal of the diagonal matrix, length m.
        /// @param a Input GPU matrix A, shape (m x n).
        /// @param c Output GPU matrix C, shape (m x n) (overwritten with the result).
        template <typename T>
        void DiagMatrixProduct(const CudaRuntime &cudart, const Vector_<T> &d, const Matrix_<T> &a, Matrix_<T> &c)
        {
            diag_matrix_dgmm(cudart, CUBLAS_SIDE_LEFT, d, a, c);
        }

        /// @brief Multiply a dense matrix with a diagonal matrix: C = A * diag(d)
        ///
        /// Scales column j of A by d[j].
        /// C may be the same matrix as A, in which case A is overwritten.
        ///
        /// @tparam T Numerical element type (double, float).
        /// @param cudart CUDA runtime instance.
        /// @param a Input GPU matrix A, shape (m x n).
        /// @param d Diagonal of the diagonal matrix, length n.
        /// @param c Output GPU matrix C, shape (m x n) (overwritten with the result).
        template <typename T>
        void DiagMatrixProduct(const CudaRuntime &cudart, const Matrix_<T> &a, const Vector_<T> &d, Matrix_<T> &c)
        {
            diag_matrix_dgmm(cudart, CUBLAS_SIDE_RIGHT, d, a, c);
        }

        template void DiagMatrixProduct(const CudaRuntime &, const Vector_<double> &, const Matrix_<double> &, Matrix_<double> &);
        template void DiagMatrixProduct(const CudaRuntime &, const Matrix_<double> &, const Vector_<double> &, Matrix_<double> &);
        template void DiagMatrixProduct(const CudaRuntime &, const Vector_<float> &, const Matrix_<float> &, Matrix_<float> &);
        template void DiagMatrixProduct(const CudaRuntime &, const Matrix_<float> &, const Vector_<float> &, Matrix_<float> &);
    } // namespace gpu
} // namespace lahva
