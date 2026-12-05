#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include "kernels.hpp"

namespace {

int failures = 0;

/** Print one result line and count a failure if the check did not hold. */
void report(const std::string& name, bool ok) {
    std::cout << name << ": " << (ok ? "ok" : "WRONG") << "\n";
    if (!ok) ++failures;
}

/** True if the two vectors have the same length and every pair differs by less than tol. */
bool close_vec(const std::vector<double>& a, const std::vector<double>& b, double tol) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (!(std::fabs(a[i] - b[i]) < tol)) return false;
    return true;
}

/** Return a CSR matrix as a dense row-major n by n array. Only for tiny test matrices. */
std::vector<double> to_dense(const std::vector<std::int64_t>& indptr,
                             const std::vector<std::int64_t>& indices,
                             const std::vector<double>& data, int n) {
    std::vector<double> A(n * n, 0.0);
    for (int row = 0; row < n; ++row)
        for (std::int64_t p = indptr[row]; p < indptr[row + 1]; ++p)
            A[row * n + indices[p]] = data[p];
    return A;
}

/** Largest |(L L^T)(i,j) - K(i,j)| over the positions that L stores. */
double ic0_error_on_pattern(const std::vector<std::int64_t>& indptr,
                            const std::vector<std::int64_t>& indices,
                            const std::vector<double>& L_data,
                            const std::vector<double>& K_data, int n) {
    std::vector<double> L = to_dense(indptr, indices, L_data, n);
    double worst = 0.0;
    for (int row = 0; row < n; ++row)
        for (std::int64_t p = indptr[row]; p < indptr[row + 1]; ++p) {
            int col = static_cast<int>(indices[p]);
            double llt = 0.0;
            for (int k = 0; k < n; ++k) llt += L[row * n + k] * L[col * n + k];
            worst = std::max(worst, std::fabs(llt - K_data[p]));
        }
    return worst;
}

/** Build the lower triangle of a CSR matrix: count, allocate, fill. */
void lower_triangle(const std::vector<std::int64_t>& indptr,
                    const std::vector<std::int64_t>& indices,
                    const std::vector<double>& data, int n,
                    std::vector<std::int64_t>& L_indptr,
                    std::vector<std::int64_t>& L_indices,
                    std::vector<double>& L_data) {
    L_indptr.assign(n + 1, 99);
    lower_triangle_count(indptr.data(), indices.data(), n, L_indptr.data());
    std::int64_t nnz = L_indptr[n];
    L_indices.assign(nnz, -1);
    L_data.assign(nnz, -1.0);
    lower_triangle_fill(indptr.data(), indices.data(), data.data(), n,
                        L_indices.data(), L_data.data());
}

/** Transpose a CSR matrix: count, allocate, fill. Outputs start as junk on purpose. */
void transpose(const std::vector<std::int64_t>& indptr,
               const std::vector<std::int64_t>& indices,
               const std::vector<double>& data, int n,
               std::vector<std::int64_t>& T_indptr,
               std::vector<std::int64_t>& T_indices,
               std::vector<double>& T_data) {
    T_indptr.assign(n + 1, 99);
    transpose_count(indptr.data(), indices.data(), n, T_indptr.data());
    std::int64_t nnz = T_indptr[n];
    T_indices.assign(nnz, -1);
    T_data.assign(nnz, -1.0);
    transpose_fill(indptr.data(), indices.data(), data.data(), n,
                   T_indptr.data(), T_indices.data(), T_data.data());
}

/** Forward solve L y = r on a 3 by 3 lower-triangular matrix. */
void test_forward_solve() {
    std::vector<std::int64_t> indptr  = {0, 1, 3, 5};
    std::vector<std::int64_t> indices = {0, 0, 1, 1, 2};
    std::vector<double> data = {2.0, 1.0, 3.0, 4.0, 5.0};
    std::vector<double> r = {4.0, 5.0, 14.0};
    std::vector<double> y(3, 0.0);
    forward_solve(indptr.data(), indices.data(), data.data(), r.data(), 3, y.data());
    report("forward_solve", close_vec(y, {2.0, 1.0, 2.0}, 1e-14));
}

/** Matrix-vector product with the same 3 by 3 matrix. */
void test_matvec() {
    std::vector<std::int64_t> indptr  = {0, 1, 3, 5};
    std::vector<std::int64_t> indices = {0, 0, 1, 1, 2};
    std::vector<double> data = {2.0, 1.0, 3.0, 4.0, 5.0};
    std::vector<double> x = {1.0, 2.0, 3.0};
    std::vector<double> y(3, 0.0);
    matvec(indptr.data(), indices.data(), data.data(), x.data(), 3, y.data());
    report("matvec", close_vec(y, {2.0, 7.0, 23.0}, 1e-14));
}

/** Backward solve L^T z = y on a 3 by 3 upper-triangular matrix. */
void test_backward_solve() {
    std::vector<std::int64_t> indptr  = {0, 2, 4, 5};
    std::vector<std::int64_t> indices = {0, 1, 1, 2, 2};
    std::vector<double> data = {2.0, 1.0, 3.0, 4.0, 5.0};
    std::vector<double> y = {2.0, 1.0, 2.0};
    std::vector<double> z(3, 0.0);
    backward_solve(indptr.data(), indices.data(), data.data(), y.data(), 3, z.data());
    report("backward_solve", close_vec(z, {1.1, -0.2, 0.4}, 1e-14));
}

/** Lower triangle of a 4 by 4 matrix, starting from junk in the output. */
void test_lower_triangle() {
    std::vector<std::int64_t> indptr  = {0, 4, 7, 11, 14};
    std::vector<std::int64_t> indices = {0,1,2,3,  0,1,2,  0,1,2,3,  0,2,3};
    std::vector<double>       data    = {4,1,1,1,  1,4,1,  1,1,4,1,  1,1,4};
    std::vector<std::int64_t> L_indptr, L_indices;
    std::vector<double> L_data;
    lower_triangle(indptr, indices, data, 4, L_indptr, L_indices, L_data);
    report("lower_triangle indptr",  L_indptr  == std::vector<std::int64_t>({0, 1, 3, 6, 9}));
    report("lower_triangle indices", L_indices == std::vector<std::int64_t>({0, 0,1, 0,1,2, 0,2,3}));
    report("lower_triangle data",    L_data    == std::vector<double>({4, 1,4, 1,1,4, 1,1,4}));
}

/** IC(0) of a 4 by 4 matrix against the Python factor, and L L^T = K on the pattern. */
void test_ic0_4x4() {
    std::vector<std::int64_t> indptr  = {0, 1, 3, 6, 9};
    std::vector<std::int64_t> indices = {0, 0,1, 0,1,2, 0,2,3};
    std::vector<double> K_lower = {4, 1,4, 1,1,4, 1,1,4};
    std::vector<double> data = K_lower;
    incomplete_cholesky(indptr.data(), indices.data(), data.data(), 4);
    std::vector<double> want = {2.0, 0.5, 1.9364916731037085, 0.5, 0.38729833462074165,
                                1.8973665961010275, 0.5, 0.39528470752104744, 1.8957188610128877};
    report("ic0 4x4 matches Python", close_vec(data, want, 1e-12));
    report("ic0 4x4 L L^T = K on pattern",
           ic0_error_on_pattern(indptr, indices, data, K_lower, 4) < 1e-12);
}

/** IC(0) of a tridiagonal matrix is exact Cholesky, so L L^T = K everywhere. */
void test_ic0_tridiagonal() {
    const int n = 5;
    std::vector<std::int64_t> indptr  = {0, 1, 3, 5, 7, 9};
    std::vector<std::int64_t> indices = {0, 0,1, 1,2, 2,3, 3,4};
    std::vector<double> data = {2, -1,2, -1,2, -1,2, -1,2};
    incomplete_cholesky(indptr.data(), indices.data(), data.data(), n);
    std::vector<double> L = to_dense(indptr, indices, data, n);
    std::vector<double> LLt(n * n, 0.0), K(n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j)
            for (int k = 0; k < n; ++k) LLt[i * n + j] += L[i * n + k] * L[j * n + k];
    for (int i = 0; i < n; ++i) {
        K[i * n + i] = 2.0;
        if (i > 0) { K[i * n + i - 1] = -1.0; K[(i - 1) * n + i] = -1.0; }
    }
    report("ic0 tridiagonal L L^T = K", close_vec(LLt, K, 1e-12));
}

/** IC(0) of a matrix that is not positive definite gives NaN and does not crash. */
void test_ic0_breakdown() {
    std::vector<std::int64_t> indptr  = {0, 1, 3};
    std::vector<std::int64_t> indices = {0, 0, 1};
    std::vector<double> data = {1, 2, 1};
    incomplete_cholesky(indptr.data(), indices.data(), data.data(), 2);
    report("ic0 breakdown gives NaN", std::isnan(data[2]) && data[0] == 1.0 && data[1] == 2.0);
}

/** Transpose of a 3 by 3 lower-triangular matrix. */
void test_transpose_3x3() {
    std::vector<std::int64_t> indptr  = {0, 1, 3, 5};
    std::vector<std::int64_t> indices = {0, 0,1, 0,2};
    std::vector<double>       data    = {1, 2,3, 4,5};
    std::vector<std::int64_t> T_indptr, T_indices;
    std::vector<double> T_data;
    transpose(indptr, indices, data, 3, T_indptr, T_indices, T_data);
    report("transpose 3x3 indptr",  T_indptr  == std::vector<std::int64_t>({0, 3, 4, 5}));
    report("transpose 3x3 indices", T_indices == std::vector<std::int64_t>({0,1,2, 1, 2}));
    report("transpose 3x3 data",    T_data    == std::vector<double>({1,2,4, 3, 5}));
}

/** Transpose of a 4 by 4 lower-triangular matrix, and transposing twice gives it back. */
void test_transpose_4x4() {
    std::vector<std::int64_t> indptr  = {0, 1, 3, 6, 9};
    std::vector<std::int64_t> indices = {0, 0,1, 0,1,2, 0,2,3};
    std::vector<double>       data    = {1, 2,3, 4,5,6, 7,8,9};
    std::vector<std::int64_t> T_indptr, T_indices;
    std::vector<double> T_data;
    transpose(indptr, indices, data, 4, T_indptr, T_indices, T_data);
    report("transpose 4x4 indptr",  T_indptr  == std::vector<std::int64_t>({0, 4, 6, 8, 9}));
    report("transpose 4x4 indices", T_indices == std::vector<std::int64_t>({0,1,2,3, 1,2, 2,3, 3}));
    report("transpose 4x4 data",    T_data    == std::vector<double>({1,2,4,7, 3,5, 6,8, 9}));
    std::vector<std::int64_t> B_indptr, B_indices;
    std::vector<double> B_data;
    transpose(T_indptr, T_indices, T_data, 4, B_indptr, B_indices, B_data);
    report("transpose twice gives L back",
           B_indptr == indptr && B_indices == indices && B_data == data);
}

/** Whole IC(0) set-up on one matrix: lower triangle, factorise, transpose. */
void test_pipeline() {
    const int n = 4;
    std::vector<std::int64_t> indptr  = {0, 4, 7, 11, 14};
    std::vector<std::int64_t> indices = {0,1,2,3,  0,1,2,  0,1,2,3,  0,2,3};
    std::vector<double>       data    = {4,1,1,1,  1,4,1,  1,1,4,1,  1,1,4};
    std::vector<std::int64_t> L_indptr, L_indices;
    std::vector<double> L_data;
    lower_triangle(indptr, indices, data, n, L_indptr, L_indices, L_data);
    incomplete_cholesky(L_indptr.data(), L_indices.data(), L_data.data(), n);
    std::vector<double> want = {2.0, 0.5, 1.9364916731037085, 0.5, 0.38729833462074165,
                                1.8973665961010275, 0.5, 0.39528470752104744, 1.8957188610128877};
    report("pipeline factor matches Python", close_vec(L_data, want, 1e-12));

    std::vector<std::int64_t> T_indptr, T_indices;
    std::vector<double> T_data;
    transpose(L_indptr, L_indices, L_data, n, T_indptr, T_indices, T_data);
    std::vector<double> L = to_dense(L_indptr, L_indices, L_data, n);
    std::vector<double> T = to_dense(T_indptr, T_indices, T_data, n);
    std::vector<double> L_flipped(n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) L_flipped[j * n + i] = L[i * n + j];
    report("pipeline transpose equals L flipped", close_vec(T, L_flipped, 1e-15));
}

}

int main() {
    test_forward_solve();
    test_matvec();
    test_backward_solve();
    test_lower_triangle();
    test_ic0_4x4();
    test_ic0_tridiagonal();
    test_ic0_breakdown();
    test_transpose_3x3();
    test_transpose_4x4();
    test_pipeline();
    std::cout << (failures == 0 ? "ALL PASS" : "FAILURES: ") ;
    if (failures != 0) std::cout << failures;
    std::cout << "\n";
    return failures == 0 ? 0 : 1;
}