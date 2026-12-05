#pragma once
#include <vector>
#include <cstdint>

void lower_triangle_count(const std::int64_t* indptr, const std::int64_t* indices,
                          const int n, std::int64_t* L_indptr);

void lower_triangle_fill(const std::int64_t* indptr, const std::int64_t* indices,
                         const double* data, const int n,
                         std::int64_t* L_indices, double* L_data);

void incomplete_cholesky(const std::int64_t* indptr, const std::int64_t* indices, 
     double* data, const int n); 

void transpose_count(const std::int64_t* indptr, const std::int64_t* indices, 
    const int n, std::int64_t* T_indptr); 

void transpose_fill(const std::int64_t* indptr, const std::int64_t* indices,
    const double* data, const int n, const std::int64_t* T_indptr, 
    std::int64_t* T_indices, double*T_data); 

void forward_solve(const std::int64_t* indptr, const std::int64_t* indices, 
    const double* data, const double* r, const int n , double* y_fs) ; 

void backward_solve(const std::int64_t* indptr, const std::int64_t* indices, 
    const double* data, const double* y_fs, const int n , double* z_bs) ; 

void matvec(const std::int64_t* indptr, const std::int64_t* indices, 
    const double* data, const double* x, const int n , double* y_mv) ; 
