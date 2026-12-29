#include "test_common.h"
#include "array_utils.hpp"

using namespace lahva::gpu;
using lahva::CudaRuntime;

// ============================================================================
// Vector Operation Tests
// ============================================================================

template <typename T>
int test_v_addition_cpp(CudaRuntime& cudart){

    Vector<T> p(5, (T)2.0);
    Vector<T> s(5, (T)1.0);

    AddVectors(cudart, (T)1.0, p, s);
    p.copy2host(cudart);
    s.copy2host(cudart);

    auto sum = std::accumulate(s.begin(), s.end(), (double)0.0);

    if (!check<T>(sum, 3.0*p.size(), check_msg(get_type_name<T>(), "check 1"))) return TEST_FAIL;

    AddVectors(cudart, (T)1.0, p, 1, s, 1);
    p.copy2host(cudart);
    s.copy2host(cudart);

    auto sum_ = std::accumulate(s.begin(), s.end(), (double)0.0);

    if (!check<T>(sum_, 5.0*p.size(), check_msg(get_type_name<T>(), "check 2"))) return TEST_FAIL;

    return TEST_PASS;

};

template <typename T>
int test_v_addition_and_scale_cpp(CudaRuntime& cudart){
        Vector<T> p(5, (T)2.0);
    Vector<T> s(5, (T)1.0);

    AddVectors(cudart, (T)2.0, p, s);
    p.copy2host(cudart);
    s.copy2host(cudart);

    auto sum = std::accumulate(s.begin(), s.end(), (double)0.0);

    if (!check<T>(sum, 5.0*p.size(), check_msg(get_type_name<T>(), "check 1"))) return TEST_FAIL;

    AddVectors(cudart, (T)2.0, p, 1, s, 1);
    p.copy2host(cudart);
    s.copy2host(cudart);

    auto sum_ = std::accumulate(s.begin(), s.end(), (double)0.0);
    if (!check<T>(sum_, 9.0*p.size(), check_msg(get_type_name<T>(), "check 2"))) return TEST_FAIL;


    return TEST_PASS;

};

template <typename T>
int test_copy_v_cpp(CudaRuntime& cudart){

    
    Vector<T> p(5, (T)2.0);
    Vector<T> s(5);

    CopyVectors(cudart, p, s);
    p.copy2host(cudart);
    s.copy2host(cudart);

    auto sum_s = std::accumulate(s.begin(), s.end(), (double)0.0);
    auto sum_p = std::accumulate(p.begin(), p.end(), (double)0.0);

    if (!check<T>(sum_s, sum_p, check_msg(get_type_name<T>(), "check 1"))) return TEST_FAIL;

    CopyVectors(cudart, p, 1, s, 1);
    p.copy2host(cudart);
    s.copy2host(cudart);

    auto sum_s_ = std::accumulate(s.begin(), s.end(), (double)0.0);
    auto sum_p_ = std::accumulate(p.begin(), p.end(), (double)0.0);

    if (!check<T>(sum_s_, sum_p_, check_msg(get_type_name<T>(), "check 2"))) return TEST_FAIL;

    return TEST_PASS;
};

template <typename T>
int test_swap_v_cpp(CudaRuntime& cudart){

    
    Vector<T> p(5, (T)2.0);
    Vector<T> s(5, (T)1.0);

    SwapVectors(cudart, p, s);
    p.copy2host(cudart);
    s.copy2host(cudart);

    auto sum_s = std::accumulate(s.begin(), s.end(), (double)0.0);
    auto sum_p = std::accumulate(p.begin(), p.end(), (double)0.0);

    if (!check<T>(sum_s, 2.0*5, check_msg(get_type_name<T>(), "check 1"))) return TEST_FAIL;
    if (!check<T>(sum_p, 1.0*5, check_msg(get_type_name<T>(), "check 2"))) return TEST_FAIL;
    SwapVectors(cudart, p, 1, s, 1);
    p.copy2host(cudart);
    s.copy2host(cudart);

    auto sum_s_ = std::accumulate(s.begin(), s.end(), (double)0.0);
    auto sum_p_ = std::accumulate(p.begin(), p.end(), (double)0.0);

    if (!check<T>(sum_s_, 1.0*5, check_msg(get_type_name<T>(), "check 3"))) return TEST_FAIL;
    if (!check<T>(sum_p_, 2.0*5, check_msg(get_type_name<T>(), "check 4"))) return TEST_FAIL;

    return TEST_PASS;
};

template <typename T>
int test_scale_v_cpp(CudaRuntime& cudart){

    
    Vector<T> p(5, (T)2.0);

    ScaleVector(cudart, (T)2.0, p);
    p.copy2host(cudart);

    auto sum_p = std::accumulate(p.begin(), p.end(), (double)0.0);

    if (!check<T>(sum_p, 4.0*5, check_msg(get_type_name<T>(), "check 1"))) return TEST_FAIL;
    ScaleVector(cudart, (T)0.5, p, 1);
    p.copy2host(cudart);
    auto sum_p_ = std::accumulate(p.begin(), p.end(), (double)0.0);

    if (!check<T>(sum_p_, 2.0*5, check_msg(get_type_name<T>(), "check 2"))) return TEST_FAIL;

    return TEST_PASS;
};

template <typename T>
int test_inner_v_prod_cpp(CudaRuntime& cudart){

    
    Vector<T> p(5, (T)2.0);
    Vector<T> s(5, (T)1.0);

    auto prod = InnerVectorProduct(cudart, p, s);
    p.copy2host(cudart);
    s.copy2host(cudart);

    if (!check<T>(prod, 2.0*5, check_msg(get_type_name<T>(), "check 1"))) return TEST_FAIL;
    auto prod_ = InnerVectorProduct(cudart, p, 1, s, 1);
    p.copy2host(cudart);
    s.copy2host(cudart);

    if (!check<T>(prod_, prod, check_msg(get_type_name<T>(), "check 2"))) return TEST_FAIL;

    return TEST_PASS;
};

// x has 6 elements with stride 2 and y has 3 elements with stride 1, so 3 elements take part
template <typename T>
int test_strides_stay_inside_tensor(CudaRuntime& cudart) {
    Vector<T> x({1, 2, 3, 4, 5, 6});
    Vector<T> y({10, 20, 30});

    if (!check((double)InnerVectorProduct(cudart, x, (size_t)2, y, (size_t)1), 220.0, check_msg(get_type_name<T>(), "dot"))) return TEST_FAIL;
    AddVectors(cudart, (T)1, x, (size_t)2, y, (size_t)1);
    ScaleVector(cudart, (T)2, x, (size_t)2);
    x.copy2host(cudart);
    y.copy2host(cudart);
    cudart.synchronize();

    const double y_expected[] = {11, 23, 35}, x_expected[] = {2, 2, 6, 4, 10, 6};
    for (int i = 0; i < 3; i++)
        if (!check((double)y[i], y_expected[i], check_msg(get_type_name<T>(), "axpy"))) return TEST_FAIL;
    for (int i = 0; i < 6; i++)
        if (!check((double)x[i], x_expected[i], check_msg(get_type_name<T>(), "scal"))) return TEST_FAIL;

    // The strides visit 3 and 6 elements
    Vector<T> z(6, (T)0);
    try {
        CopyVectors(cudart, x, (size_t)2, z, (size_t)1);
    } catch (const std::invalid_argument &) {
        return TEST_PASS;
    }
    std::cerr << check_msg(get_type_name<T>(), "Different element counts did not throw") << std::endl;
    return TEST_FAIL;
}

// ============================================================================
// Main
// ============================================================================

int main(){
    CudaRuntime cudart;

    int total_failures = 0;

    // Vector operation tests
    total_failures += test_v_addition_cpp<double>(cudart);
    total_failures += test_v_addition_cpp<float>(cudart);
    total_failures += test_v_addition_and_scale_cpp<double>(cudart);
    total_failures += test_v_addition_and_scale_cpp<float>(cudart);
    total_failures += test_copy_v_cpp<double>(cudart);
    total_failures += test_copy_v_cpp<float>(cudart);
    total_failures += test_swap_v_cpp<double>(cudart);
    total_failures += test_swap_v_cpp<float>(cudart);
    total_failures += test_scale_v_cpp<double>(cudart);
    total_failures += test_scale_v_cpp<float>(cudart);
    total_failures += test_inner_v_prod_cpp<double>(cudart);
    total_failures += test_inner_v_prod_cpp<float>(cudart);

    total_failures += test_strides_stay_inside_tensor<double>(cudart);
    total_failures += test_strides_stay_inside_tensor<float>(cudart);

    if (total_failures > 0) {
        std::cerr << "gpu/blas/level1 tests: " << total_failures << " failures" << std::endl;
        return TEST_FAIL;
    }

    std::cout << "All gpu/blas/level1 tests passed!" << std::endl;
    return TEST_PASS;
};