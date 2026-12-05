#include "kernels.hpp"
#include <cmath>
#include <unordered_map>
#include <vector>

void lower_triangle_count(const std::int64_t* indptr, const std::int64_t* indices, 
    const int n, std::int64_t* L_indptr)
    {
        L_indptr[0] = 0;
        
        for (std::int64_t row = 0; row<n; ++row){
            std::int64_t count = 0; 
            std::int64_t start = indptr[row]; 
            std::int64_t end = indptr[row+1]; 

            for (std::int64_t position = start; position<end; position++){
                if (indices[position] <= row){
                    count += 1; 
                }
            }
            L_indptr[row+1] = L_indptr[row] + count; 
        }
    }

void lower_triangle_fill(const std::int64_t* indptr, const std::int64_t* indices, 
    const double* data, const int n, std::int64_t* L_indices, double* L_data){

        std::int64_t write = 0; 
        for (std::int64_t row = 0; row<n; ++row){
            std::int64_t start = indptr[row]; 
            std::int64_t end = indptr[row+1]; 

            for (std::int64_t position = start; position<end; position++){
                if (indices[position] <= row){
                    L_indices[write] = indices[position]; 
                    L_data[write] = data[position]; 
                    write += 1; 
                } 
            }
        }
    }

void incomplete_cholesky(const std::int64_t* indptr, const std::int64_t* indices, 
     double* data, const int n)
    {
    for (std::int64_t row = 0; row < n; ++row){
        std::unordered_map < std::int64_t, double> memory; 
        std::int64_t start = indptr[row]; 
        std::int64_t end = indptr[row+1]; 

        for (std::int64_t position = start; position<end; position++){
            double row_sum = 0; 

            if (row == indices[position]){
                for (auto & [key,value]: memory){
                row_sum += value*value;}
                data[position] = std::sqrt(data[position]-row_sum); 
            }

            else if (row!= indices[position]){
                std::int64_t j = indices[position];
                double column_sum = 0; 

                for (std::int64_t q = indptr[j]; q<indptr[j+1] - 1; q++){
                    std::int64_t k = indices[q]; 

                    if (memory.find(k) != memory.end()){
                        column_sum += memory[k] *data[q];}
                }
                data[position] = (1/data[indptr[indices[position]+1]-1]) * (data[position] - column_sum); 
                memory[indices[position]] = data[position]; 
            }
        }
    }
}

void transpose_count(const std::int64_t* indptr, const std::int64_t* indices, 
    const int n, std::int64_t* T_indptr)
    {
        for (std::int64_t i = 0; i<=n; i++)
            T_indptr[i] = 0;
        
        for (std::int64_t row = 0; row<n; ++row){
            std::int64_t start = indptr[row]; 
            std::int64_t end = indptr[row+1]; 

            for (std::int64_t position = start; position<end; position++){
                std::int64_t column = indices[position]; 
                T_indptr[column+1] += 1; 
                }
            }
        for (std::int64_t i = 0; i<n; i++){
            T_indptr[i+1] += T_indptr[i]; 
        }
    }

void transpose_fill(const std::int64_t* indptr, const std::int64_t* indices,
    const double* data, const int n, const std::int64_t* T_indptr, 
    std::int64_t* T_indices, double*T_data)
    {
        std::vector<std::int64_t> next_free(T_indptr, T_indptr+n); 
        
        for (std::int64_t row = 0; row<n; ++row){
            std::int64_t start = indptr[row]; 
            std::int64_t end = indptr[row+1]; 

            for (std::int64_t position = start; position<end; position++){
                std::int64_t column = indices[position]; 
                std::int64_t spot = next_free[column] ;
                T_indices[spot] = row; 
                T_data[spot] = data[position]; 
                next_free[column] +=1; 
                }
            }
    }

void transpose_fill(const std::int64_t* indptr, const std::int64_t* indices, 
    const double* data, const int n, std::int64_t* L_indices, double* L_data){

        std::int64_t write = 0; 
        for (std::int64_t row = 0; row<n; ++row){
            std::int64_t start = indptr[row]; 
            std::int64_t end = indptr[row+1]; 

            for (std::int64_t position = start; position<end; position++){
                if (indices[position] <= row){
                    L_indices[write] = indices[position]; 
                    L_data[write] = data[position]; 
                    write += 1; 
                } 
            }
        }
    }

void forward_solve(const std::int64_t* indptr, const std::int64_t* indices, 
    const double* data, const double* r, const int n , double* y_fs) 
    {     
    for (int row = 0; row < n; ++row) { 
        int start = indptr[row]; 
        int end = indptr[row+1]; 
        double row_sum = 0.0; 

        for (int position = start ; position < end-1; ++position){ 
            row_sum += data[position] * y_fs[indices[position]]; 
        }
        y_fs[row] = ((r[row] - row_sum) / data[end-1]) ; 
    }
}

void backward_solve(const std::int64_t* indptr, const std::int64_t* indices, 
    const double* data, const double* y, const int n , double* z_bs) 
    {    
    for (int row = n-1; row >=0; --row) { 
        int start = indptr[row]; 
        int end = indptr[row+1]; 
        double row_sum = 0.0; 

        for (int position = start+1 ; position < end; ++position){ 
            row_sum += data[position] * z_bs[indices[position]]; 
        }
        z_bs[row] = ((y[row] - row_sum) / data[start]) ; 
    }
}

void matvec(const std::int64_t* indptr, const std::int64_t* indices, 
    const double* data, const double* x, const int n , double* y_mv) 
    {
        for (int row = 0; row < n; ++row) { 
            int start = indptr[row];
            int end = indptr[row+1]; 
            double row_sum = 0.0; 
            for (int position = start ; position <end; ++position){
                row_sum += data[position] * x[indices[position]]; 
            }
            y_mv[row] = row_sum; 
        }
    }