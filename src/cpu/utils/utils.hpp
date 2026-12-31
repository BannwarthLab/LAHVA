/// @file utils.hpp
/// @brief CPU utility functions for tensor and matrix dimension validation.

#pragma once
#include <stdexcept>
#include <tuple>
#include "const.h"
#include "linalg.hpp"

#include <assert.h>

namespace lahva{
    /// @brief Check that two tensors have equal size.
    ///
    /// Asserts that the total number of elements in v1 equals the total number
    /// of elements in v2. This is used to validate tensor arguments in operations
    /// that require operands of compatible dimensions.
    ///
    /// @tparam T Element type of first tensor.
    /// @tparam U Element type of second tensor.
    /// @param v1 First tensor to check.
    /// @param v2 Second tensor to check.
    template<typename T, typename U>
    void check_equal_size(const Tensor_<T>& v1, const Tensor_<U>& v2){
        assert(v1.size() == v2.size());
    };

    /// @brief Number of elements of a tensor that a stride visits.
    ///
    /// @param v Tensor treated as a vector.
    /// @param inc Stride between the visited elements.
    /// @return Number of visited elements: 1 + (v.size() - 1) / inc, or 0 for an empty tensor.
    /// @throw std::invalid_argument if the stride is 0.
    template<typename T>
    size_t strided_count(const Tensor_<T>& v, size_t inc){
        if (inc == 0) throw std::invalid_argument("The stride must be larger than 0");
        return v.size() == 0 ? 0 : 1 + (v.size() - 1) / inc;
    };

    /// @brief Number of elements that the strides visit in two tensors.
    ///
    /// @param v1 First tensor treated as a vector.
    /// @param inc1 Stride between the visited elements of v1.
    /// @param v2 Second tensor treated as a vector.
    /// @param inc2 Stride between the visited elements of v2.
    /// @return Number of visited elements, equal for both tensors.
    /// @throw std::invalid_argument if the strides visit a different number of elements in v1 and v2.
    template<typename T>
    size_t strided_count(const Tensor_<T>& v1, size_t inc1, const Tensor_<T>& v2, size_t inc2){
        const size_t n = strided_count(v1, inc1);
        if (strided_count(v2, inc2) != n)
            throw std::invalid_argument("The strides visit a different number of elements in the two vectors");
        return n;
    };

    namespace cpu
    {

    /// @brief Check that a vector holds n elements at the given stride.
    ///
    /// Without a stride the vector must have exactly n elements. With a stride it may be
    /// longer, as long as the last element at that stride is within the vector.
    ///
    /// @param size Number of elements in the vector.
    /// @param n Number of elements the operation accesses.
    /// @param inc Stride between the accessed elements.
    /// @return True if the vector is valid for the operation.
    inline bool fits_stride(size_t size, size_t n, size_t inc){
        if (inc == 1) return size == n;
        return n == 0 || size >= 1 + (n - 1) * inc;
    };

    /// @brief Validate matrix and vector dimensions for matrix-vector multiplication.
    ///
    /// Checks that the matrix and both vector operands have compatible dimensions
    /// for matrix-vector multiplication y := op(A) * x. The validation depends on
    /// whether the matrix is transposed: if not transposed, the matrix column count
    /// must equal x size and row count must equal result vector size. If transposed,
    /// the matrix row count must equal x size and column count must equal result size.
    ///
    /// @tparam T Element type of matrix and vectors.
    /// @param m Matrix operand (MatrixType).
    /// @param vmult Input vector x that is multiplied by the matrix.
    /// @param vres Output/result vector y.
    /// @param trans Transpose flag for the matrix (default: CblasNoTrans).
    /// @param incx Stride of the input vector x (default: 1).
    /// @param incy Stride of the output vector y (default: 1).
    /// @return Tuple of (nrow, ncol) - row and column counts of the matrix.
    /// @note MatrixType is either a Matrix_<T> or a BlockDiagMatrix_<T> type, which are compatible with the BLAS interface.
    template<typename MatrixType, typename VectorType>
    std::tuple<BLAS_INT, BLAS_INT> check_size_mv(const MatrixType& m, const VectorType& vmult, const VectorType& vres, CBLAS_TRANSPOSE trans = CblasNoTrans,
        size_t incx = 1, size_t incy = 1){
        Shape s = m.shape();
        BLAS_INT nrow = s.first;
        BLAS_INT ncol = s.second;
        if (trans == CblasNoTrans) {
            assert(fits_stride(vres.size(), nrow, incy));
            assert(fits_stride(vmult.size(), ncol, incx));

        }
        else {
            assert(fits_stride(vmult.size(), nrow, incx));
            assert(fits_stride(vres.size(), ncol, incy));

        }
        
        return std::make_tuple(nrow, ncol);
    };

    /// @brief Validate triangular matrix and vector dimensions for triangular matrix-vector multiplication.
    ///
    /// Checks that the triangular matrix and both vector operands have compatible dimensions
    /// for triangular matrix-vector multiplication x := op(A) * x. The validation depends on
    /// whether the matrix is transposed: if not transposed, the matrix column count must equal
    /// input vector size and row count must equal result vector size. If transposed, the matrix
    /// row count must equal input vector size and column count must equal result size.
    ///
    /// @tparam T Element type of matrix and vectors.
    /// @param m Triangular matrix operand (LowTriMatrix_<T>) in packed storage format.
    /// @param vmult Input vector that is multiplied by the matrix.
    /// @param vres Output/result vector.
    /// @param trans Transpose flag for the matrix (default: CblasNoTrans).
    /// @param incx Stride of the input vector x (default: 1).
    /// @param incy Stride of the output vector y (default: 1).
    /// @return Tuple of (nrow, ncol) - row and column counts of the triangular matrix.
    template<typename T>
    std::tuple<BLAS_INT, BLAS_INT> check_size_mv(const LowTriMatrix_<T>& m, const Tensor_<T>& vmult, const Tensor_<T>& vres, CBLAS_TRANSPOSE trans = CblasNoTrans,
        size_t incx = 1, size_t incy = 1){
        Shape s = m.shape();
        BLAS_INT nrow = s.first;
        BLAS_INT ncol = s.second;
        if (trans == CblasNoTrans) {
            assert(fits_stride(vres.size(), nrow, incy));
            assert(fits_stride(vmult.size(), ncol, incx));

        }
        else {
            assert(fits_stride(vmult.size(), nrow, incx));
            assert(fits_stride(vres.size(), ncol, incy));

        }
        
        return std::make_tuple(nrow, ncol);
    };

    /// @brief Validate matrix dimensions for matrix-matrix multiplication.
    ///
    /// Checks that three matrices have compatible dimensions for the operation
    /// C := op(A) * op(B) where op() indicates optional transpose. The validation
    /// ensures that: dimensions of the output matrix C match the untracked transposed
    /// dimensions of A and B, the inner dimension of op(A) matches the outer dimension
    /// of op(B), and all assertions will fail if dimensions are incompatible.
    ///
    /// @tparam T Element type of all matrices.
    /// @param a Left-hand matrix operand (MatrixTypeA).
    /// @param b Right-hand matrix operand (MatrixTypeB).
    /// @param c Output matrix (MatrixTypeC) to store the result.
    /// @param transa Transpose flag for matrix A (default: CblasNoTrans).
    /// @param transb Transpose flag for matrix B (default: CblasNoTrans).
    /// @return Tuple of (m, n, k) where m and n are dimensions of C, and k is the inner dimension.
    /// @note MatrixType is either a Matrix_<T> or a BlockDiagMatrix_<T> type, which are compatible with the BLAS interface.
    template<typename MatrixTypeA, typename MatrixTypeB, typename MatrixTypeC>
    std::tuple<BLAS_INT, BLAS_INT, BLAS_INT> check_size_mm(const MatrixTypeA& a, const MatrixTypeB& b, 
        const MatrixTypeC& c, CBLAS_TRANSPOSE transa = CblasNoTrans, CBLAS_TRANSPOSE transb = CblasNoTrans){
        
        Shape sa = a.shape();
        BLAS_INT nrowa = sa.first;
        BLAS_INT ncola = sa.second;

        Shape sb = b.shape();
        BLAS_INT nrowb = sb.first;
        BLAS_INT ncolb = sb.second;

        Shape sc = c.shape();
        BLAS_INT nrowc = sc.first;
        BLAS_INT ncolc = sc.second;

        BLAS_INT k;

        if (transa == CblasNoTrans) {
            if (transb == CblasNoTrans)
            {
                assert(ncola == nrowb);
                assert(nrowa == nrowc);
                assert(ncolb == ncolc);
                k = ncola;
            }
            else // B is transposed
            {
                assert(ncola == ncolb);
                assert(nrowa == nrowc);
                assert(nrowb == ncolc);
                k = ncola;
            }   
        }
        else // A is transposed 
        {
           if (transb == CblasNoTrans)
            {
                assert(nrowa == nrowb);
                assert(ncola == nrowc);
                assert(ncolb == ncolc);
                k = nrowa;
            }
            else // A and B are transposed
            {
                assert(nrowa == ncolb);
                assert(ncola == nrowc);
                assert(nrowb == ncolc);
                k = nrowa;
            }    
        }
        

        return std::make_tuple(nrowc, ncolc, k);
    };

    /// @brief Validate that matrices have the same shape for element-wise operations.
    ///
    /// Checks that three matrices have compatible dimensions for element-wise operations
    /// like matrix addition where op(A) and op(B) must have the same dimensions, and C
    /// must have the same dimensions as the results. This is stricter than matrix-matrix
    /// multiplication as it requires element-wise compatibility.
    ///
    /// @tparam T Element type of all matrices.
    /// @param a First input matrix (Matrix_<T>).
    /// @param b Second input matrix (Matrix_<T>).
    /// @param c Output matrix (Matrix_<T>).
    /// @param transa Transpose flag for matrix A (default: CblasNoTrans).
    /// @param transb Transpose flag for matrix B (default: CblasNoTrans).
    /// @return Tuple of (nrow, ncol) - dimensions of the output matrix.
    template<typename MatrixTypeA, typename MatrixTypeB, typename MatrixTypeC>
    std::tuple<BLAS_INT, BLAS_INT> check_same_shape_mm(const MatrixTypeA& a, const MatrixTypeB& b, 
        const MatrixTypeC& c, CBLAS_TRANSPOSE transa = CblasNoTrans, CBLAS_TRANSPOSE transb = CblasNoTrans){
        
        Shape sa = a.shape();
        BLAS_INT nrowa = sa.first;
        BLAS_INT ncola = sa.second;

        Shape sb = b.shape();
        BLAS_INT nrowb = sb.first;
        BLAS_INT ncolb = sb.second;

        Shape sc = c.shape();
        BLAS_INT nrowc = sc.first;
        BLAS_INT ncolc = sc.second;

        if (transa == CblasNoTrans) {
            if (transb == CblasNoTrans)
            {
                assert(ncola == ncolb);
                assert(nrowa == nrowb);
                assert(ncolb == ncolc);
                assert(nrowb == nrowc);
            }
            else // B is transposed
            {
                assert(ncola == nrowb);
                assert(nrowa == ncolb);
                assert(ncola == ncolc);
                assert(nrowa == nrowc);
            }   
        }
        else // A is transposed 
        {
           if (transb == CblasNoTrans)
            {
                assert(nrowa == ncolb);
                assert(ncola == nrowb);
                assert(ncolb == ncolc);
                assert(nrowb == nrowc);
            }
            else // A and B are transposed
            {
                assert(nrowa == nrowb);
                assert(ncola == ncolb);
                assert(ncolb == nrowc);
                assert(nrowa == ncolc);
            }    
        }
        

        return std::make_tuple(nrowc, ncolc);
    };

    /// @brief Validate dimensions for the product of a diagonal and a dense matrix.
    ///
    /// Asserts that C has the shape of A, and that the length of the diagonal equals the
    /// row count of A (diagonal on the left) or the column count of A (diagonal on the right).
    ///
    /// @tparam T Element type of the vector and matrices.
    /// @param d Diagonal of the diagonal matrix.
    /// @param a Input matrix A.
    /// @param c Output matrix C.
    /// @param side Side of the diagonal matrix (CblasLeft or CblasRight).
    /// @return Tuple of (nrow, ncol) - row and column counts of A and C.
    template<typename T>
    std::tuple<BLAS_INT, BLAS_INT> check_size_diag(const Vector_<T>& d, const Matrix_<T>& a, const Matrix_<T>& c, CBLAS_SIDE side)
    {
        Shape s = a.shape();
        BLAS_INT nrow = s.first;
        BLAS_INT ncol = s.second;

        assert(c.shape() == s);
        if (side == CblasLeft)
        {
            assert(d.size() == s.first);
        }
        else
        {
            assert(d.size() == s.second);
        }

        return std::make_tuple(nrow, ncol);
    };

    /// @brief Validate triangular matrix and vector dimensions for triangular matrix-vector solve.
    ///
    /// Checks that a triangular matrix and input vector have compatible dimensions
    /// for triangular matrix-vector solve operations x := op(A)^-1 * x.
    ///
    /// @tparam T Element type of matrix and vector.
    /// @param m Triangular matrix operand (LowTriMatrix_<T>) in packed storage format.
    /// @param vmult Input vector.
    /// @param incx Stride of the input vector (default: 1).
    /// @return Tuple of (nrow, ncol) - row and column counts of the triangular matrix.
    template<typename T>
    std::tuple<BLAS_INT, BLAS_INT> check_size_mv(const LowTriMatrix_<T>& m, const Tensor_<T>& vmult, size_t incx = 1)
    {
        Shape s = m.shape();
        BLAS_INT nrow = s.first;
        BLAS_INT ncol = s.second;

        assert(fits_stride(vmult.size(), ncol, incx));
       
        return std::make_tuple(nrow, ncol);
    };

    /// @brief Compute the leading dimension for BLAS column-major storage.
    ///
    /// Determines the leading dimension (memory stride between columns) for a matrix
    /// stored in column-major order. For non-transposed matrices, this is the number
    /// of rows. For transposed matrices, this is the number of columns.
    ///
    /// @param nrow Number of rows in the original matrix.
    /// @param ncol Number of columns in the original matrix.
    /// @param trans Transpose flag indicating the actual storage layout (default: CblasNoTrans).
    /// @return Leading dimension value for use with CBLAS routines.
    BLAS_INT get_leading(BLAS_INT nrow, BLAS_INT ncol, CBLAS_TRANSPOSE trans = CblasNoTrans);

    /// @brief Convert character transpose flag to CBLAS_TRANSPOSE enumeration.
    ///
    /// Translates a character representation of transpose operation to the corresponding
    /// CBLAS_TRANSPOSE enum value: "N" -> CblasNoTrans, "T" -> CblasTrans, "C" -> CblasConjTrans.
    ///
    /// @param T Character string "N" (no transpose), "T" (transpose), or "C" (conjugate transpose).
    /// @return Corresponding CBLAS_TRANSPOSE enumeration value.
    CBLAS_TRANSPOSE get_trans(const char* T);

} // namespace cpu
} // namespace lahva