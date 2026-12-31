#include "test_common.h"

using namespace lahva::gpu;
using lahva::Shape;
using lahva::CudaRuntime;

// ============================================================================
// Matrix Addition Tests
// ============================================================================

template<typename T>
int test_add_matrices(CudaRuntime& cudart)
{
    Matrix<T> A(Shape(2,3), {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    Matrix<T> B(Shape(2,3), {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
    Matrix<T> C(A.shape(), 0.0);

    AddMatrices(cudart, A, B, C, (T) 1.0, (T) 1.0);
    C.copy2host(cudart);
    cudart.synchronize();
    Matrix<T> res(A.shape(), {8.0, 10.0, 12.0, 14.0, 16.0, 18.0});
    if (!(check(C.data(), res.data(), res.size(), check_msg(get_type_name<T>(), "check 1"))))
    {
        std::cout << "Test failed: AddMatrices" << std::endl;
        return 1;
    }

    AddMatrices(cudart, "N", "N", (T)1.0, A, B, (T)1.0, C);
    C.copy2host(cudart);
    cudart.synchronize();
    if (!(check(C.data(), res.data(), res.size(), check_msg(get_type_name<T>(), "check 2"))))
    {
        std::cout << "Test failed: AddMatrices" << std::endl;
        return 1;
    }

    return 0;
};

template<typename T>
int test_add_matrices_transposed(CudaRuntime& cudart)
{
    Matrix<T> A(Shape(2,3), {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    Matrix<T> B(Shape(3,2), {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
    Matrix<T> C(A.shape(), 0.0);
    A.print();
    B.print();
    AddMatrices(cudart, A, B, C, (T)1.0, (T)1.0, "N", "T");
    C.copy2host(cudart);
    cudart.synchronize();
    Matrix<T> res(A.shape(), {8.0, 12.0, 11.0, 15.0, 14.0, 18.0});

    if (!(check(C.data(), res.data(), res.size(), check_msg(get_type_name<T>(), "check 1"))))
    {
        std::cout << "Test1 failed: AddMatrices" << std::endl;
        return 1;
    }

    AddMatrices(cudart, "N", "T", (T) 1.0, A, B, (T) 1.0, C);
    C.copy2host(cudart);
    cudart.synchronize();
    if (!(check(C.data(), res.data(), res.size(), check_msg(get_type_name<T>(), "check 2"))))
    {
        std::cout << "Test2 failed: AddMatrices" << std::endl;
        return 1;
    }    

    B = Matrix<T>(Shape(2,3), {7.0, 8.0, 9.0, 10.0, 11.0, 12.0});
    A = Matrix<T>(Shape(3,2), {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});

    AddMatrices(cudart, A, B, C, (T) 1.0, (T) 1.0, "T", "N");
    C.copy2host(cudart);
    cudart.synchronize();
    if (!(check(C.data(), res.data(), res.size(), check_msg(get_type_name<T>(), "check 3"))))
    {
        std::cout << "Test3 failed: AddMatrices" << std::endl;
        return 1;
    }

    AddMatrices(cudart, "T", "N", (T) 1.0, A, B, (T) 1.0, C);
    C.copy2host(cudart);
    cudart.synchronize();
    if (!(check(C.data(), res.data(), res.size(), check_msg(get_type_name<T>(), "check 4"))))
    {
        std::cout << "Test4 failed: AddMatrices" << std::endl;
        return 1;
    }

    A = Matrix<T>(Shape(2,3), {1.0, 2.0, 3.0, 4.0, 5.0, 6.0});
    res = Matrix<T>(Shape(3,2), {8.0, 12.0, 16.0, 10.0, 14.0, 18.0});
    C = Matrix<T>(Shape(3,2), 0.0);

    AddMatrices(cudart, A, B, C, (T) 1.0, (T) 1.0, "T", "T");
    C.copy2host(cudart);
    cudart.synchronize();
    if (!(check(C.data(), res.data(), res.size(), check_msg(get_type_name<T>(), "check 5"))))
    {
        std::cout << "Test5 failed: AddMatrices" << std::endl;
        return 1;
    }

    AddMatrices(cudart, "T", "T", (T) 1.0, A, B, (T) 1.0, C);
    C.copy2host(cudart);
    cudart.synchronize();
    if (!(check(C.data(), res.data(), res.size(), check_msg(get_type_name<T>(), "check 6"))))
    {
        std::cout << "Test6 failed: AddMatrices" << std::endl;
        return 1;
    }

    return 0;
};

// ============================================================================
// Diagonal matrix product tests
// ============================================================================

// Reference: the same product with the diagonal written out as a full matrix
template<typename T>
int test_diag_matrix_product(CudaRuntime& cudart)
{
    const size_t m = 37, n = 11;
    Matrix<T> A(Shape(m, n), 0.0);
    Vector<T> dl(m, (T) 0.0), dr(n, (T) 0.0);
    Matrix<T> Dl(Shape(m, m), 0.0), Dr(Shape(n, n), 0.0);
    for (size_t j = 0; j < n; j++)
        for (size_t i = 0; i < m; i++)
            A(i, j) = (T) (1.0 + i + 0.5 * j);
    for (size_t i = 0; i < m; i++) Dl(i, i) = dl[i] = (T) (0.25 * i - 2.0);
    for (size_t j = 0; j < n; j++) Dr(j, j) = dr[j] = (T) (3.0 - 0.5 * j);
    for (auto *mat : {&A, &Dl, &Dr}) mat->copy2device(cudart);
    dl.copy2device(cudart);
    dr.copy2device(cudart);

    // C starts with other values: it must be overwritten
    Matrix<T> C(A.shape(), 7.0), ref(A.shape(), 0.0);

    DiagMatrixProduct(cudart, dl, A, C);
    MatrixMatrixProduct(cudart, Dl, A, ref);
    C.copy2host(cudart);
    cudart.synchronize();
    ref.copy2host(cudart);
    cudart.synchronize();
    if (!(check(C.data(), ref.data(), ref.size(), check_msg(get_type_name<T>(), "left")))) return TEST_FAIL;

    Matrix<T> inplace(A);
    DiagMatrixProduct(cudart, dl, inplace, inplace);
    inplace.copy2host(cudart);
    cudart.synchronize();
    if (!(check(inplace.data(), ref.data(), ref.size(), check_msg(get_type_name<T>(), "left in-place")))) return TEST_FAIL;

    DiagMatrixProduct(cudart, A, dr, C);
    MatrixMatrixProduct(cudart, A, Dr, ref);
    C.copy2host(cudart);
    cudart.synchronize();
    ref.copy2host(cudart);
    cudart.synchronize();
    if (!(check(C.data(), ref.data(), ref.size(), check_msg(get_type_name<T>(), "right")))) return TEST_FAIL;

    inplace = A;
    DiagMatrixProduct(cudart, inplace, dr, inplace);
    inplace.copy2host(cudart);
    cudart.synchronize();
    if (!(check(inplace.data(), ref.data(), ref.size(), check_msg(get_type_name<T>(), "right in-place")))) return TEST_FAIL;

    return TEST_PASS;
}

// ============================================================================
// Main
// ============================================================================

int main(){
    int total_failures = 0;
    CudaRuntime cudart;

    // Matrix addition tests
    total_failures += test_add_matrices<double>(cudart);
    total_failures += test_add_matrices_transposed<double>(cudart);
    total_failures += test_add_matrices<float>(cudart);
    total_failures += test_add_matrices_transposed<float>(cudart);

    // Diagonal matrix product tests
    total_failures += test_diag_matrix_product<double>(cudart);
    total_failures += test_diag_matrix_product<float>(cudart);

    if (total_failures > 0) {
        std::cerr << "gpu/blas/additional-level2 tests: " << total_failures << " failures" << std::endl;
        return TEST_FAIL;
    }

    std::cout << "All gpu/blas/additional-level2 tests passed!" << std::endl;
    return TEST_PASS;
};