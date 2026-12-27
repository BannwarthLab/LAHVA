/// @file level3.cpp
/// @brief CPU C++ template implementations of Level-3 BLAS operations.
///
/// Provides C++ template functions for Level-3 BLAS matrix-matrix operations including
/// matrix multiplication. Supports optional transposition and scalar factors. Functions
/// accept Matrix<T> types and forward to lower-level pointer-based CBLAS GEMM routines.

#include "../utils/utils.hpp"
#include "impl/blas/cpu/level3.h"
#include "impl/blas/cpu/level3.hpp"
#include "impl/cpu/utils.hpp"
#include "linalg.hpp"

namespace lahva
{
    namespace cpu
    {
        
    /// @brief C++-style wrapper that multiplies two matrices stored in Matrix_<T> and
    ///        forwards the call to the lower-level pointer-based routine.
    ///
    /// This template adapts the C-style MatrixMatrixProduct that takes raw pointers
    /// into a convenient Matrix_<T>-based interface. It supports real and complex
    /// element types (T == double/float/complex_double/complex_float).
    ///
    /// @tparam T Numeric element type of matrices (matches Matrix_<T> template).
    /// @param Ta    Transpose option for A: "N" (no transpose, A), "T" (transpose, A^T), "C" (conjugate-transpose, A^H).
    /// @param Tb    Transpose option for B: "N" (no transpose, B), "T" (transpose, B^T), "C" (conjugate-transpose, B^H).
    /// @param alpha Scaling factor applied to op(A)*op(B).
    /// @param a     Left-hand input matrix (Matrix_<T>).
    /// @param b     Right-hand input matrix (Matrix_<T>).
    /// @param beta  Scaling factor applied to existing contents of c.
    /// @param c     Output matrix (Matrix_<T>) which receives the result.
        template<typename T>
        void MatrixMatrixProduct(const char *Ta, const char *Tb, const T alpha, const Matrix_<T> &a, const Matrix_<T> &b,
                                 const T beta, Matrix_<T> &c)
        {
            CBLAS_TRANSPOSE transa = get_trans(Ta);
            CBLAS_TRANSPOSE transb = get_trans(Tb);
            int m, n, k;
            std::tie(m, n, k) = check_size_mm(a, b, c, transa, transb);
            MatrixMatrixProduct(Ta, Tb, m, n, k, alpha, a.data(), b.data(), beta, c.data());
        };

        template void MatrixMatrixProduct(const char *Ta, const char *Tb, const double alpha, const Matrix_<double> &a, const Matrix_<double> &b,
                                 const double beta, Matrix_<double> &c);
        template void MatrixMatrixProduct(const char *Ta, const char *Tb, const float alpha, const Matrix_<float> &a, const Matrix_<float> &b,
                                 const float beta, Matrix_<float> &c); 
        template void MatrixMatrixProduct(const char *Ta, const char *Tb, const complex_double alpha, const Matrix_<complex_double> &a, const Matrix_<complex_double> &b,
                                 const complex_double beta, Matrix_<complex_double> &c);
        template void MatrixMatrixProduct(const char *Ta, const char *Tb, const complex_float alpha, const Matrix_<complex_float> &a, const Matrix_<complex_float> &b,
                                 const complex_float beta, Matrix_<complex_float> &c);

        /// @brief Block-diagonal matrix-matrix multiply with full transpose support (double precision).
        ///
        /// Performs C = alpha * op(A) * op(B) + beta * C where A is a block-diagonal matrix, B and C are dense matrices,
        /// and op(X) is X, X^T, or X^H depending on transpose flags `Ta` and `Tb`. Uses MKL batch GEMM to efficiently
        /// process groups of blocks with identical dimensions, falling back to sequential processing if batch GEMM is unavailable.
        ///
        /// @param Ta    Transpose option for A: "N" (no transpose, A), "T" (transpose, A^T), "C" (conjugate-transpose, A^H).
        /// @param Tb    Transpose option for B: "N" (no transpose, B), "T" (transpose, B^T), "C" (conjugate-transpose, B^H).
        /// @param alpha Scaling factor applied to op(A)*op(B).
        /// @param a     Block-diagonal input matrix (BlockDiagMatrix_<double>).
        /// @param b     Dense input matrix (Matrix_<double>).
        /// @param beta  Scaling factor applied to existing contents of c.
        /// @param c     Output dense matrix (Matrix_<double>).
        template <>
        void MatrixMatrixProduct(const char *Ta, const char *Tb, const double alpha, const BlockDiagMatrix_<double> &a, const Matrix_<double> &b,
                                 const double beta, Matrix_<double> &c)
        {

            CBLAS_TRANSPOSE transa = get_trans(Ta);
            CBLAS_TRANSPOSE transb = get_trans(Tb);

            int b_rows = static_cast<int>(b.shape().first);
            int m_out = static_cast<int>(c.shape().first);

            int m, n, k;
            std::tie(m, n, k) = check_size_mm(a, b, c, transa, transb);

            // Block offsets along op(A): transposing swaps its rows and columns
            const std::vector<int> &input_offsets = (transa == CblasNoTrans) ? a.get_col_offsets() : a.get_row_offsets();
            const std::vector<int> &output_offsets = (transa == CblasNoTrans) ? a.get_row_offsets() : a.get_col_offsets();
            // Rows of op(B) are columns of B when transposed
            const int b_stride = (transb == CblasNoTrans) ? 1 : b_rows;

            std::vector<const double*> a_array, b_array;
            std::vector<double*> c_array;

            // Reserve maximum number of elements to avoid reallocations
            size_t max_blocks = static_cast<size_t>(a.num_blocks());
            a_array.reserve(max_blocks);
            b_array.reserve(max_blocks);
            c_array.reserve(max_blocks);

#ifdef W_MKL
            std::vector<int> m_vals, k_vals, lda_vals, group_size;
            m_vals.reserve(max_blocks);
            k_vals.reserve(max_blocks);
            lda_vals.reserve(max_blocks);
            group_size.reserve(max_blocks);

            size_t i = 0;
            while (i < max_blocks) {
                Shape block_shape = a.get_block_shape(i);
                int block_m = static_cast<int>(block_shape.first);
                int block_k = static_cast<int>(block_shape.second);
                size_t group_start = i;

                // Find consecutive blocks with same dimensions
                while (i < max_blocks) {
                    Shape shape = a.get_block_shape(i);
                    if (static_cast<int>(shape.first) == block_m &&
                        static_cast<int>(shape.second) == block_k) {
                        ++i;
                    } else {
                        break;
                    }
                }

                size_t group_count = i - group_start;

                // Determine dimensions based on transpose
                int logical_m = (transa != CblasNoTrans) ? block_k : block_m;
                int logical_k = (transa != CblasNoTrans) ? block_m : block_k;

                // Add parameters once per group
                m_vals.push_back(logical_m);
                k_vals.push_back(logical_k);
                lda_vals.push_back(block_m);
                group_size.push_back(group_count);

                // Add pointers for all blocks in this group
                for (size_t j = group_start; j < i; ++j) {
                    a_array.push_back(static_cast<const double*>(a.get_block_data(j)));
                    b_array.push_back(b.data() + input_offsets[j] * b_stride);
                    c_array.push_back(c.data() + output_offsets[j]);
                }
            }

            // Fill constant arrays
            size_t group_count = group_size.size();
            std::vector<CBLAS_TRANSPOSE> transa_array(group_count, transa);
            std::vector<CBLAS_TRANSPOSE> transb_array(group_count, transb);
            std::vector<double> alpha_array(group_count, alpha);
            std::vector<double> beta_array(group_count, beta);
            std::vector<MKL_INT> n_array(group_count, n);
            std::vector<MKL_INT> ldb_array(group_count, b_rows);
            std::vector<MKL_INT> ldc_array(group_count, m_out);

            cblas_dgemm_batch(
                major,
                transa_array.data(),
                transb_array.data(),
                m_vals.data(),
                n_array.data(),
                k_vals.data(),
                alpha_array.data(),
                a_array.data(),
                lda_vals.data(),
                b_array.data(),
                ldb_array.data(),
                beta_array.data(),
                c_array.data(),
                ldc_array.data(),
                group_count,
                group_size.data()
            );
#else
            // OpenMP-parallelized fallback for non-MKL BLAS
#pragma omp parallel for
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(max_blocks); ++i) {
                Shape block_shape = a.get_block_shape(i);
                BLAS_INT block_m = static_cast<BLAS_INT>(block_shape.first);
                BLAS_INT block_k = static_cast<BLAS_INT>(block_shape.second);

                // Determine dimensions based on transpose
                BLAS_INT logical_m = (transa != CblasNoTrans) ? block_k : block_m;
                BLAS_INT logical_k = (transa != CblasNoTrans) ? block_m : block_k;

                cblas_dgemm(
                    major,
                    transa,
                    transb,
                    logical_m,
                    n,
                    logical_k,
                    alpha,
                    static_cast<const double*>(a.get_block_data(i)),
                    block_m,
                    b.data() + input_offsets[i] * b_stride,
                    b_rows,
                    beta,
                    c.data() + output_offsets[i],
                    m_out
                );
            }
#endif
        }

        /// @brief Block-diagonal matrix-matrix multiply with full transpose support (single precision).
        ///
        /// Performs C = alpha * op(A) * op(B) + beta * C where A is a block-diagonal matrix, B and C are dense matrices,
        /// and op(X) is X, X^T, or X^H depending on transpose flags `Ta` and `Tb`. Uses MKL batch GEMM to efficiently
        /// process groups of blocks with identical dimensions, falling back to sequential processing if batch GEMM is unavailable.
        /// Float variant.
        ///
        /// @param Ta    Transpose option for A: "N" (no transpose, A), "T" (transpose, A^T), "C" (conjugate-transpose, A^H).
        /// @param Tb    Transpose option for B: "N" (no transpose, B), "T" (transpose, B^T), "C" (conjugate-transpose, B^H).
        /// @param alpha Scaling factor applied to op(A)*op(B).
        /// @param a     Block-diagonal input matrix (BlockDiagMatrix_<float>).
        /// @param b     Dense input matrix (Matrix_<float>).
        /// @param beta  Scaling factor applied to existing contents of c.
        /// @param c     Output dense matrix (Matrix_<float>).
        template <>
        void MatrixMatrixProduct(const char *Ta, const char *Tb, const float alpha, const BlockDiagMatrix_<float> &a, const Matrix_<float> &b,
                                 const float beta, Matrix_<float> &c)
        {

            CBLAS_TRANSPOSE transa = get_trans(Ta);
            CBLAS_TRANSPOSE transb = get_trans(Tb);

            auto b_shape = b.shape();
            auto c_shape = c.shape();
            int b_rows = static_cast<int>(b_shape.first);
            int m_out = static_cast<int>(c_shape.first);

            int m, n, k;
            std::tie(m, n, k) = check_size_mm(a, b, c, transa, transb);

            // Block offsets along op(A): transposing swaps its rows and columns
            const std::vector<int> &input_offsets = (transa == CblasNoTrans) ? a.get_col_offsets() : a.get_row_offsets();
            const std::vector<int> &output_offsets = (transa == CblasNoTrans) ? a.get_row_offsets() : a.get_col_offsets();
            // Rows of op(B) are columns of B when transposed
            const int b_stride = (transb == CblasNoTrans) ? 1 : b_rows;

            std::vector<const float*> a_array, b_array;
            std::vector<float*> c_array;

            // Reserve maximum number of elements to avoid reallocations
            int max_blocks = static_cast<int>(a.num_blocks());
            a_array.reserve(max_blocks);
            b_array.reserve(max_blocks);
            c_array.reserve(max_blocks);

#ifdef W_MKL
            std::vector<MKL_INT> m_vals, k_vals, lda_vals, group_size;
            m_vals.reserve(max_blocks);
            k_vals.reserve(max_blocks);
            lda_vals.reserve(max_blocks);
            group_size.reserve(max_blocks);

            size_t i = 0;
            while (i < a.num_blocks()) {
                Shape block_shape = a.get_block_shape(i);
                MKL_INT block_m = static_cast<MKL_INT>(block_shape.first);
                MKL_INT block_k = static_cast<MKL_INT>(block_shape.second);
                size_t group_start = i;

                // Find consecutive blocks with same PHYSICAL dimensions
                while (i < a.num_blocks()) {
                    Shape shape = a.get_block_shape(i);
                    if (static_cast<MKL_INT>(shape.first) == block_m &&
                        static_cast<MKL_INT>(shape.second) == block_k) {
                        ++i;
                    } else {
                        break;
                    }
                }

                size_t group_count = i - group_start;

                // Determine logical dimensions based on transpose
                MKL_INT logical_m = (transa != CblasNoTrans) ? block_k : block_m;
                MKL_INT logical_k = (transa != CblasNoTrans) ? block_m : block_k;

                // Add parameters once per group
                m_vals.push_back(logical_m);
                k_vals.push_back(logical_k);
                lda_vals.push_back(block_m);
                group_size.push_back(group_count);

                // Add pointers for all blocks in this group
                for (size_t j = group_start; j < i; ++j) {
                    a_array.push_back(static_cast<const float*>(a.get_block_data(j)));
                    b_array.push_back(b.data() + input_offsets[j] * b_stride);
                    c_array.push_back(c.data() + output_offsets[j]);
                }
            }

            // Fill constant arrays
            size_t group_count = group_size.size();
            std::vector<CBLAS_TRANSPOSE> transa_array(group_count, transa);
            std::vector<CBLAS_TRANSPOSE> transb_array(group_count, transb);
            std::vector<float> alpha_array(group_count, alpha);
            std::vector<float> beta_array(group_count, beta);
            std::vector<MKL_INT> n_array(group_count, n);
            std::vector<MKL_INT> ldb_array(group_count, b_rows);
            std::vector<MKL_INT> ldc_array(group_count, m_out);

            cblas_sgemm_batch(
                major,
                transa_array.data(),
                transb_array.data(),
                m_vals.data(),
                n_array.data(),
                k_vals.data(),
                alpha_array.data(),
                a_array.data(),
                lda_vals.data(),
                b_array.data(),
                ldb_array.data(),
                beta_array.data(),
                c_array.data(),
                ldc_array.data(),
                group_count,
                group_size.data()
            );
#else
            // OpenMP-parallelized fallback for non-MKL BLAS
#pragma omp parallel for
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(a.num_blocks()); ++i) {
                Shape block_shape = a.get_block_shape(i);
                BLAS_INT block_m = static_cast<BLAS_INT>(block_shape.first);
                BLAS_INT block_k = static_cast<BLAS_INT>(block_shape.second);

                // Determine dimensions based on transpose
                BLAS_INT logical_m = (transa != CblasNoTrans) ? block_k : block_m;
                BLAS_INT logical_k = (transa != CblasNoTrans) ? block_m : block_k;

                cblas_sgemm(
                    major,
                    transa,
                    transb,
                    logical_m,
                    n,
                    logical_k,
                    alpha,
                    static_cast<const float*>(a.get_block_data(i)),
                    block_m,
                    b.data() + input_offsets[i] * b_stride,
                    b_rows,
                    beta,
                    c.data() + output_offsets[i],
                    m_out
                );
            }
#endif
        }

        /// @brief Dense matrix times block-diagonal matrix with full transpose support (double precision).
        ///
        /// Performs C = alpha * op(A) * op(B) + beta * C where B is a block-diagonal matrix, A and C are dense matrices,
        /// and op(X) is X, X^T, or X^H depending on transpose flags `Ta` and `Tb`. Uses MKL batch GEMM to efficiently
        /// process groups of blocks with identical dimensions, falling back to sequential processing if batch GEMM is unavailable.
        ///
        /// @param Ta    Transpose option for A: "N" (no transpose, A), "T" (transpose, A^T), "C" (conjugate-transpose, A^H).
        /// @param Tb    Transpose option for B: "N" (no transpose, B), "T" (transpose, B^T), "C" (conjugate-transpose, B^H).
        /// @param alpha Scaling factor applied to op(A)*op(B).
        /// @param a     Dense input matrix (Matrix_<double>).
        /// @param b     Block-diagonal input matrix (BlockDiagMatrix_<double>).
        /// @param beta  Scaling factor applied to existing contents of c.
        /// @param c     Output dense matrix (Matrix_<double>).
        template <>
        void MatrixMatrixProduct(const char *Ta, const char *Tb, const double alpha, const Matrix_<double> &a, const BlockDiagMatrix_<double> &b,
                                 const double beta, Matrix_<double> &c)
        {

            CBLAS_TRANSPOSE transa = get_trans(Ta);
            CBLAS_TRANSPOSE transb = get_trans(Tb);

            auto a_shape = a.shape();
            int m = static_cast<int>(a_shape.first);
            int k = static_cast<int>(a_shape.second);

            int m_out, n_out, k_out;
            std::tie(m_out, n_out, k_out) = check_size_mm(a, b, c, transa, transb);

            // Block offsets along op(B): transposing swaps its rows and columns
            const std::vector<int> &input_offsets = (transb == CblasNoTrans) ? b.get_row_offsets() : b.get_col_offsets();
            const std::vector<int> &output_offsets = (transb == CblasNoTrans) ? b.get_col_offsets() : b.get_row_offsets();
            // Columns of op(A) are rows of A when transposed
            const int a_stride = (transa == CblasNoTrans) ? m : 1;

            std::vector<const double*> a_array, b_array;
            std::vector<double*> c_array;

            // Reserve maximum number of elements to avoid reallocations
            int max_blocks = static_cast<int>(b.num_blocks());
            a_array.reserve(max_blocks);
            b_array.reserve(max_blocks);
            c_array.reserve(max_blocks);

#ifdef W_MKL
            std::vector<MKL_INT> m_vals, n_vals, k_vals, ldb_vals, group_size;
            m_vals.reserve(max_blocks);
            ldb_vals.reserve(max_blocks);
            n_vals.reserve(max_blocks);
            k_vals.reserve(max_blocks);
            group_size.reserve(max_blocks);

            size_t i = 0;
            while (i < b.num_blocks()) {
                Shape block_shape = b.get_block_shape(i);
                MKL_INT block_k = static_cast<MKL_INT>(block_shape.first);
                MKL_INT block_n = static_cast<MKL_INT>(block_shape.second);

                // Use transposed dimensions for grouping if transpose is applied
                MKL_INT current_k = (transb != CblasNoTrans) ? block_n : block_k;
                MKL_INT current_n = (transb != CblasNoTrans) ? block_k : block_n;
                size_t group_start = i;

                // Find consecutive blocks with same dimensions (accounting for transpose)
                while (i < b.num_blocks()) {
                    Shape shape = b.get_block_shape(i);
                    MKL_INT shape_k = static_cast<MKL_INT>(shape.first);
                    MKL_INT shape_n = static_cast<MKL_INT>(shape.second);
                    MKL_INT logical_k = (transb != CblasNoTrans) ? shape_n : shape_k;
                    MKL_INT logical_n = (transb != CblasNoTrans) ? shape_k : shape_n;
                    if (logical_k == current_k && logical_n == current_n) {
                        ++i;
                    } else {
                        break;
                    }
                }

                size_t group_count = i - group_start;

                // Determine m_val based on A's transpose flag
                MKL_INT m_val = (transa != CblasNoTrans) ? k : m;

                // Add parameters once per group
                m_vals.push_back(m_val);
                n_vals.push_back(current_n);
                k_vals.push_back(current_k);
                ldb_vals.push_back(block_k);
                group_size.push_back(group_count);

                // Add pointers for all blocks in this group
                for (size_t j = group_start; j < i; ++j) {
                    a_array.push_back(a.data() + input_offsets[j] * a_stride);
                    b_array.push_back(static_cast<const double*>(b.get_block_data(j)));
                    c_array.push_back(c.data() + output_offsets[j] * m_out);
                }
            }

            // Fill constant arrays
            size_t group_count = group_size.size();
            std::vector<CBLAS_TRANSPOSE> transa_array(group_count, transa);
            std::vector<CBLAS_TRANSPOSE> transb_array(group_count, transb);
            std::vector<double> alpha_array(group_count, alpha);
            std::vector<double> beta_array(group_count, beta);
            std::vector<MKL_INT> ldc_array(group_count, m_out);
            std::vector<MKL_INT> lda_array(group_count, m);

            cblas_dgemm_batch(
                major,
                transa_array.data(),
                transb_array.data(),
                m_vals.data(),
                n_vals.data(),
                k_vals.data(),
                alpha_array.data(),
                a_array.data(),
                lda_array.data(),
                b_array.data(),
                ldb_vals.data(),
                beta_array.data(),
                c_array.data(),
                ldc_array.data(),
                group_count,
                group_size.data()
            );
#else
            // OpenMP-parallelized fallback for non-MKL BLAS
#pragma omp parallel for
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(b.num_blocks()); ++i) {
                Shape block_shape = b.get_block_shape(i);
                BLAS_INT block_k = static_cast<BLAS_INT>(block_shape.first);
                BLAS_INT block_n = static_cast<BLAS_INT>(block_shape.second);

                // Use transposed dimensions if transpose is applied
                BLAS_INT logical_k = (transb != CblasNoTrans) ? block_n : block_k;
                BLAS_INT logical_n = (transb != CblasNoTrans) ? block_k : block_n;
                BLAS_INT m_val = (transa != CblasNoTrans) ? k : m;

                cblas_dgemm(
                    major,
                    transa,
                    transb,
                    m_val,
                    logical_n,
                    logical_k,
                    alpha,
                    a.data() + input_offsets[i] * a_stride,
                    m,
                    static_cast<const double*>(b.get_block_data(i)),
                    block_k,
                    beta,
                    c.data() + output_offsets[i] * m_out,
                    m_out
                );
            }
#endif
        }

        /// @brief Dense matrix times block-diagonal matrix with full transpose support (single precision).
        ///
        /// Performs C = alpha * op(A) * op(B) + beta * C where B is a block-diagonal matrix, A and C are dense matrices,
        /// and op(X) is X, X^T, or X^H depending on transpose flags `Ta` and `Tb`. Uses MKL batch GEMM to efficiently
        /// process groups of blocks with identical dimensions, falling back to sequential processing if batch GEMM is unavailable.
        /// Float variant.
        ///
        /// @param Ta    Transpose option for A: "N" (no transpose, A), "T" (transpose, A^T), "C" (conjugate-transpose, A^H).
        /// @param Tb    Transpose option for B: "N" (no transpose, B), "T" (transpose, B^T), "C" (conjugate-transpose, B^H).
        /// @param alpha Scaling factor applied to op(A)*op(B).
        /// @param a     Dense input matrix (Matrix_<float>).
        /// @param b     Block-diagonal input matrix (BlockDiagMatrix_<float>).
        /// @param beta  Scaling factor applied to existing contents of c.
        /// @param c     Output dense matrix (Matrix_<float>).
        template <>
        void MatrixMatrixProduct(const char *Ta, const char *Tb, const float alpha, const Matrix_<float> &a, const BlockDiagMatrix_<float> &b,
                                 const float beta, Matrix_<float> &c)
        {

            CBLAS_TRANSPOSE transa = get_trans(Ta);
            CBLAS_TRANSPOSE transb = get_trans(Tb);

            auto a_shape = a.shape();
            int m = static_cast<int>(a_shape.first);
            int k = static_cast<int>(a_shape.second);

            int m_out, n_out, k_out;
            std::tie(m_out, n_out, k_out) = check_size_mm(a, b, c, transa, transb);

            // Block offsets along op(B): transposing swaps its rows and columns
            const std::vector<int> &input_offsets = (transb == CblasNoTrans) ? b.get_row_offsets() : b.get_col_offsets();
            const std::vector<int> &output_offsets = (transb == CblasNoTrans) ? b.get_col_offsets() : b.get_row_offsets();
            // Columns of op(A) are rows of A when transposed
            const int a_stride = (transa == CblasNoTrans) ? m : 1;

            std::vector<const float*> a_array, b_array;
            std::vector<float*> c_array;

            // Reserve maximum number of elements to avoid reallocations
            int max_blocks = static_cast<int>(b.num_blocks());
            a_array.reserve(max_blocks);
            b_array.reserve(max_blocks);
            c_array.reserve(max_blocks);

#ifdef W_MKL
            std::vector<MKL_INT> m_vals, n_vals, k_vals, ldb_vals, group_size;
            m_vals.reserve(max_blocks);
            n_vals.reserve(max_blocks);
            k_vals.reserve(max_blocks);
            ldb_vals.reserve(max_blocks);
            group_size.reserve(max_blocks);

            size_t i = 0;
            while (i < b.num_blocks()) {
                Shape block_shape = b.get_block_shape(i);
                MKL_INT block_k = static_cast<MKL_INT>(block_shape.first);
                MKL_INT block_n = static_cast<MKL_INT>(block_shape.second);

                // Use transposed dimensions for grouping if transpose is applied
                MKL_INT current_k = (transb != CblasNoTrans) ? block_n : block_k;
                MKL_INT current_n = (transb != CblasNoTrans) ? block_k : block_n;
                size_t group_start = i;

                // Find consecutive blocks with same dimensions (accounting for transpose)
                while (i < b.num_blocks()) {
                    Shape shape = b.get_block_shape(i);
                    MKL_INT shape_k = static_cast<MKL_INT>(shape.first);
                    MKL_INT shape_n = static_cast<MKL_INT>(shape.second);
                    MKL_INT logical_k = (transb != CblasNoTrans) ? shape_n : shape_k;
                    MKL_INT logical_n = (transb != CblasNoTrans) ? shape_k : shape_n;
                    if (logical_k == current_k && logical_n == current_n) {
                        ++i;
                    } else {
                        break;
                    }
                }

                size_t group_count = i - group_start;

                // Determine m_val based on A's transpose flag
                MKL_INT m_val = (transa != CblasNoTrans) ? k : m;

                // Add parameters once per group
                m_vals.push_back(m_val);
                n_vals.push_back(current_n);
                k_vals.push_back(current_k);
                ldb_vals.push_back(block_k);
                group_size.push_back(group_count);

                // Add pointers for all blocks in this group
                for (size_t j = group_start; j < i; ++j) {
                    a_array.push_back(a.data() + input_offsets[j] * a_stride);
                    b_array.push_back(static_cast<const float*>(b.get_block_data(j)));
                    c_array.push_back(c.data() + output_offsets[j] * m_out);
                }
            }

            // Fill constant arrays
            size_t group_count = group_size.size();
            std::vector<CBLAS_TRANSPOSE> transa_array(group_count, transa);
            std::vector<CBLAS_TRANSPOSE> transb_array(group_count, transb);
            std::vector<float> alpha_array(group_count, alpha);
            std::vector<float> beta_array(group_count, beta);
            std::vector<MKL_INT> ldc_array(group_count, m_out);
            std::vector<MKL_INT> lda_array(group_count, m);

            cblas_sgemm_batch(
                major,
                transa_array.data(),
                transb_array.data(),
                m_vals.data(),
                n_vals.data(),
                k_vals.data(),
                alpha_array.data(),
                a_array.data(),
                lda_array.data(),
                b_array.data(),
                ldb_vals.data(),
                beta_array.data(),
                c_array.data(),
                ldc_array.data(),
                group_count,
                group_size.data()
            );
#else
            // OpenMP-parallelized fallback for non-MKL BLAS
#pragma omp parallel for
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(b.num_blocks()); ++i) {
                Shape block_shape = b.get_block_shape(i);
                BLAS_INT block_k = static_cast<BLAS_INT>(block_shape.first);
                BLAS_INT block_n = static_cast<BLAS_INT>(block_shape.second);

                // Use transposed dimensions if transpose is applied
                BLAS_INT logical_k = (transb != CblasNoTrans) ? block_n : block_k;
                BLAS_INT logical_n = (transb != CblasNoTrans) ? block_k : block_n;
                BLAS_INT m_val = (transa != CblasNoTrans) ? k : m;

                cblas_sgemm(
                    major,
                    transa,
                    transb,
                    m_val,
                    logical_n,
                    logical_k,
                    alpha,
                    a.data() + input_offsets[i] * a_stride,
                    m,
                    static_cast<const float*>(b.get_block_data(i)),
                    block_k,
                    beta,
                    c.data() + output_offsets[i] * m_out,
                    m_out
                );
            }
#endif
        }

        /// @brief Block-diagonal times block-diagonal matrix multiply with full transpose support.
        ///
        /// Performs C = alpha * op(A) * op(B) + beta * C where A, B and C are block-diagonal, multiplying matching
        /// blocks. Uses MKL batch GEMM to efficiently process consecutive blocks with identical dimensions, falling
        /// back to an OpenMP loop over the blocks if batch GEMM is unavailable.
        ///
        /// @tparam T Numeric element type (double or float).
        /// @param Ta    Transpose option for A: "N" (no transpose, A), "T" (transpose, A^T), "C" (conjugate-transpose, A^H).
        /// @param Tb    Transpose option for B: "N" (no transpose, B), "T" (transpose, B^T), "C" (conjugate-transpose, B^H).
        /// @param alpha Scaling factor applied to op(A)*op(B).
        /// @param a     Block-diagonal input matrix (BlockDiagMatrix_<T>).
        /// @param b     Block-diagonal input matrix (BlockDiagMatrix_<T>).
        /// @param beta  Scaling factor applied to existing contents of c.
        /// @param c     Block-diagonal output matrix (BlockDiagMatrix_<T>), which must not share storage with a or b.
        ///              If c has no blocks, it gets the blocks of the product, initialized to zero,
        ///              so beta has no effect.
        /// @throws std::invalid_argument if the block counts or block shapes of a, b and c do not match.
        template <typename T>
        void MatrixMatrixProduct(const char *Ta, const char *Tb, const T alpha, const BlockDiagMatrix_<T> &a, const BlockDiagMatrix_<T> &b,
                                 const T beta, BlockDiagMatrix_<T> &c)
        {
            CBLAS_TRANSPOSE transa = get_trans(Ta);
            CBLAS_TRANSPOSE transb = get_trans(Tb);

            // An output without blocks gets the blocks of the product
            if (c.num_blocks() == 0 && a.num_blocks() > 0) {
                c.set_block_shapes(product_block_shapes(Ta, Tb, a, b));
            }

            const size_t num_blocks = a.num_blocks();
            if (b.num_blocks() != num_blocks || c.num_blocks() != num_blocks) {
                throw std::invalid_argument("MatrixMatrixProduct: block-diagonal matrices must have the same number of blocks");
            }

            for (size_t i = 0; i < num_blocks; ++i) {
                const Shape sa = a.get_block_shape(i);
                const Shape sb = b.get_block_shape(i);
                const size_t op_a_rows = (transa != CblasNoTrans) ? sa.second : sa.first;
                const size_t op_a_cols = (transa != CblasNoTrans) ? sa.first : sa.second;
                const size_t op_b_rows = (transb != CblasNoTrans) ? sb.second : sb.first;
                const size_t op_b_cols = (transb != CblasNoTrans) ? sb.first : sb.second;
                if (op_a_cols != op_b_rows || c.get_block_shape(i) != Shape{op_a_rows, op_b_cols}) {
                    throw std::invalid_argument("MatrixMatrixProduct: block shapes of block-diagonal matrices do not match");
                }
            }

            if (num_blocks == 0) return;

#ifdef W_MKL
            std::vector<const T*> a_array, b_array;
            std::vector<T*> c_array;
            a_array.reserve(num_blocks);
            b_array.reserve(num_blocks);
            c_array.reserve(num_blocks);

            std::vector<MKL_INT> m_vals, n_vals, k_vals, lda_vals, ldb_vals, ldc_vals, group_size;

            size_t i = 0;
            while (i < num_blocks) {
                const Shape sa = a.get_block_shape(i);
                const Shape sb = b.get_block_shape(i);
                const size_t group_start = i;

                // Find consecutive blocks with same dimensions, which also fixes the shape of C
                while (i < num_blocks && a.get_block_shape(i) == sa && b.get_block_shape(i) == sb) {
                    a_array.push_back(static_cast<const T*>(a.get_block_data(i)));
                    b_array.push_back(static_cast<const T*>(b.get_block_data(i)));
                    c_array.push_back(static_cast<T*>(c.get_block_data(i)));
                    ++i;
                }

                // Add parameters once per group
                m_vals.push_back(static_cast<MKL_INT>((transa != CblasNoTrans) ? sa.second : sa.first));
                k_vals.push_back(static_cast<MKL_INT>((transa != CblasNoTrans) ? sa.first : sa.second));
                n_vals.push_back(static_cast<MKL_INT>((transb != CblasNoTrans) ? sb.first : sb.second));
                lda_vals.push_back(static_cast<MKL_INT>(sa.first));
                ldb_vals.push_back(static_cast<MKL_INT>(sb.first));
                ldc_vals.push_back(m_vals.back());
                group_size.push_back(static_cast<MKL_INT>(i - group_start));
            }

            // Fill constant arrays
            const size_t group_count = group_size.size();
            std::vector<CBLAS_TRANSPOSE> transa_array(group_count, transa);
            std::vector<CBLAS_TRANSPOSE> transb_array(group_count, transb);
            std::vector<T> alpha_array(group_count, alpha);
            std::vector<T> beta_array(group_count, beta);

            if constexpr (std::is_same_v<T, double>)
            {
                cblas_dgemm_batch(major, transa_array.data(), transb_array.data(), m_vals.data(), n_vals.data(), k_vals.data(),
                                  alpha_array.data(), a_array.data(), lda_vals.data(), b_array.data(), ldb_vals.data(),
                                  beta_array.data(), c_array.data(), ldc_vals.data(), group_count, group_size.data());
            }
            else if constexpr (std::is_same_v<T, float>)
            {
                cblas_sgemm_batch(major, transa_array.data(), transb_array.data(), m_vals.data(), n_vals.data(), k_vals.data(),
                                  alpha_array.data(), a_array.data(), lda_vals.data(), b_array.data(), ldb_vals.data(),
                                  beta_array.data(), c_array.data(), ldc_vals.data(), group_count, group_size.data());
            }
#else
            // OpenMP-parallelized fallback for non-MKL BLAS; block costs can vary a lot, so don't split them evenly
#pragma omp parallel for schedule(guided)
            for (std::int64_t i = 0; i < static_cast<std::int64_t>(num_blocks); ++i) {
                const Shape sa = a.get_block_shape(i);
                const Shape sb = b.get_block_shape(i);
                const BLAS_INT m = static_cast<BLAS_INT>((transa != CblasNoTrans) ? sa.second : sa.first);
                const BLAS_INT k = static_cast<BLAS_INT>((transa != CblasNoTrans) ? sa.first : sa.second);
                const BLAS_INT n = static_cast<BLAS_INT>((transb != CblasNoTrans) ? sb.first : sb.second);
                const BLAS_INT lda = static_cast<BLAS_INT>(sa.first);
                const BLAS_INT ldb = static_cast<BLAS_INT>(sb.first);
                const T *a_block = static_cast<const T*>(a.get_block_data(i));
                const T *b_block = static_cast<const T*>(b.get_block_data(i));
                T *c_block = static_cast<T*>(c.get_block_data(i));

                if constexpr (std::is_same_v<T, double>)
                {
                    cblas_dgemm(major, transa, transb, m, n, k, alpha, a_block, lda, b_block, ldb, beta, c_block, m);
                }
                else if constexpr (std::is_same_v<T, float>)
                {
                    cblas_sgemm(major, transa, transb, m, n, k, alpha, a_block, lda, b_block, ldb, beta, c_block, m);
                }
            }
#endif
        }

        template void MatrixMatrixProduct(const char *Ta, const char *Tb, const double alpha, const BlockDiagMatrix_<double> &a, const BlockDiagMatrix_<double> &b,
                                 const double beta, BlockDiagMatrix_<double> &c);
        template void MatrixMatrixProduct(const char *Ta, const char *Tb, const float alpha, const BlockDiagMatrix_<float> &a, const BlockDiagMatrix_<float> &b,
                                 const float beta, BlockDiagMatrix_<float> &c);


    /// @brief Symmetric matrix-matrix multiply (double precision).
    ///
    /// Performs C = alpha * A * B + beta * C when `side == CblasLeft`, or
    /// C = alpha * B * A + beta * C when `side == CblasRight`. Matrix A is
    /// assumed to be symmetric and stored according to the project's triangular
    /// convention (see `tri` in `const.h`). This wrapper adapts Matrix_<double>
    /// to the cblas_dsymm call.
    ///
    /// @param side  Side on which the symmetric matrix A appears (CblasLeft/CblasRight).
    /// @param alpha Scaling factor for the product involving A.
    /// @param a     Symmetric matrix A (Matrix_<double>).
    /// @param b     Matrix B (Matrix_<double>).
    /// @param beta  Scaling factor for existing contents of C.
    /// @param c     Output matrix C (Matrix_<double>), receives the result.
        void SymMatrixMatrixProduct(const CBLAS_SIDE side, const double alpha, const Matrix_<double> &a, const Matrix_<double> &b,
                                    const double beta, Matrix_<double> &c)
        {
            int m, n, k;
            std::tie(m, n, k) = check_size_mm(a, b, c);
            BLAS_INT lda = get_leading(m, k);
            BLAS_INT ldb = get_leading(k, n);
            BLAS_INT ldc = get_leading(m, n);
            cblas_dsymm(major, side, tri, m, n, alpha, a.data(), lda, b.data(), ldb, beta, c.data(), ldc);
        };

    /// @brief Symmetric matrix-matrix multiply (single precision).
    ///
    /// Float variant of SymMatrixMatrixProduct. Performs the same operation
    /// as the double-precision variant but calls cblas_ssymm under the hood.
    ///
    /// @param side  Side on which the symmetric matrix A appears (CblasLeft/CblasRight).
    /// @param alpha Scaling factor for the product involving A (float).
    /// @param a     Symmetric matrix A (Matrix_<float>).
    /// @param b     Matrix B (Matrix_<float>).
    /// @param beta  Scaling factor for existing contents of C (float).
    /// @param c     Output matrix C (Matrix_<float>), receives the result.
        void SymMatrixMatrixProduct(const CBLAS_SIDE side, const float alpha, const Matrix_<float> &a, const Matrix_<float> &b,
                                    const float beta, Matrix_<float> &c)
        {
            int m, n, k;
            std::tie(m, n, k) = check_size_mm(a, b, c);

            BLAS_INT lda = get_leading(m, k);
            BLAS_INT ldb = get_leading(k, n);
            BLAS_INT ldc = get_leading(m, n);

            cblas_ssymm(major, side, tri, m, n, alpha, a.data(), lda, b.data(), ldb, beta, c.data(), ldc);
        };

    } // namespace cpu
} // namespace lahva
