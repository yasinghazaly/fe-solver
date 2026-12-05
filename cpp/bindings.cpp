#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "kernels.hpp"
#include <algorithm>

namespace py = pybind11; 

using IntArray = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

void check_csr(const IntArray& indptr, const IntArray& indices, const DoubleArray& data)
{
    if (indptr.size() < 1) {
        throw py::value_error("indptr must have at least one entry");
    }
    if (indices.size() != data.size()) {
        throw py::value_error("indices and data must have the same length");
    }
    if (indptr.data()[indptr.size() - 1] != static_cast<std::int64_t>(indices.size())) {
        throw py::value_error("the last entry of indptr must equal the number of stored entries");
    }
}

void check_vector(const IntArray& indptr, const DoubleArray& vector)
{
    if (indptr.size() - 1 != vector.size()){
        throw py::value_error("vector length must equal the number of rows");
    }
}

py::tuple lower_triangle_py(const IntArray indptr, 
    const IntArray indices, const DoubleArray data)
    {
        check_csr(indptr,indices,data); 
        std::int64_t n = static_cast<std::int64_t>(indptr.size()-1); 
        py::array_t<std::int64_t> L_indptr(n+1); 

        lower_triangle_count(indptr.data(), indices.data(), n, L_indptr.mutable_data()); 

        std::int64_t nnz = static_cast<std::int64_t>(L_indptr.data()[n]); 
        py::array_t<std::int64_t> L_indices(nnz);
        py::array_t<double> L_data(nnz);

        lower_triangle_fill(indptr.data(), indices.data(),data.data(), n, L_indices.mutable_data(), L_data.mutable_data()); 

        return py::make_tuple(L_indptr, L_indices, L_data); 
    }

py::array_t<double> incomplete_cholesky_py(const IntArray indptr, 
    const IntArray indices, const DoubleArray data)
    {
        check_csr(indptr,indices,data); 
        py::array_t<double> L_data(data.size()); 
        std::copy(data.data(), data.data() + data.size(), L_data.mutable_data()); 
        std::int64_t n = static_cast<std::int64_t>(indptr.size()-1); 
        incomplete_cholesky(indptr.data(), indices.data(), L_data.mutable_data(), n); 

        return L_data; 
    }

py::tuple transpose_py(const IntArray indptr, 
    const IntArray indices, const DoubleArray data)
    {
        check_csr(indptr,indices,data); 
        std::int64_t n = static_cast<std::int64_t>(indptr.size()-1); 
        py::array_t<std::int64_t> T_indptr(n+1); 

        transpose_count(indptr.data(), indices.data(), n, T_indptr.mutable_data()); 

        std::int64_t nnz = static_cast<std::int64_t>(T_indptr.data()[n]); 
        py::array_t<std::int64_t> T_indices(nnz);
        py::array_t<double> T_data(nnz);

        transpose_fill(indptr.data(), indices.data(),data.data(), n, T_indptr.mutable_data(), T_indices.mutable_data(), T_data.mutable_data()); 

        return py::make_tuple(T_indptr, T_indices, T_data); 
    }

DoubleArray forward_solve_py(const IntArray indptr, 
    const IntArray indices, const DoubleArray data, 
    const DoubleArray r )
    {
        check_csr(indptr,indices,data); 
        check_vector(indptr,r); 
        std::int64_t n_fs = static_cast<std::int64_t>(r.size()); 
        py::array_t<double> y_fs(n_fs);
        forward_solve(indptr.data(), indices.data(), data.data(),r.data(), n_fs, y_fs.mutable_data()); 

        return y_fs; 
    }

DoubleArray backward_solve_py(const IntArray indptr, 
    const IntArray indices, const DoubleArray data, 
    const DoubleArray y_fs)
    {
        check_csr(indptr,indices,data); 
        check_vector(indptr,y_fs); 
        std::int64_t n_bs = static_cast<std::int64_t>(y_fs.size()); 
        py::array_t<double> z_bs(n_bs);
        backward_solve(indptr.data(), indices.data(), data.data(),y_fs.data(), n_bs, z_bs.mutable_data()); 

        return z_bs; 
    }

DoubleArray matvec_py(const IntArray indptr, 
    const IntArray indices, const DoubleArray data, 
    const DoubleArray x)
    {
        check_csr(indptr,indices,data); 
        check_vector(indptr,x); 
        std::int64_t n_matvec = static_cast<std::int64_t>(x.size()); 
        py::array_t<double> y_matvec(n_matvec);
        matvec(indptr.data(), indices.data(), data.data(),x.data(), n_matvec, y_matvec.mutable_data()); 

        return y_matvec; 
    }

PYBIND11_MODULE(_kernels,m)
{
    m.doc() = R"pbdoc(
            C++ kernels for the sparse solver.

            The CSR matrix-vector product, the IC(0) set-up (lower
            triangle, incomplete factorisation and transpose) and the
            forward and backward triangular solves, called from Python
            through pybind11. Arrays are read in place: index arrays must
            be int64 and value arrays float64, or pybind11 converts them,
            which costs a copy. incomplete_cholesky copies the values
            first, so the caller's array is unchanged. Every function
            checks that the CSR arrays and vectors have consistent
            lengths and raises ValueError if not.
            )pbdoc";
    m.def("lower_triangle", &lower_triangle_py, py::arg("indptr"), py::arg("indices"),
            py::arg("data"),
            R"pbdoc(
            Lower triangle of a square CSR matrix, diagonal included.

            C++ version of CSR.lower_triangle. Keeps every stored entry with
            column <= row. Columns increase within each row, so the diagonal is
            the last stored entry of each row. The input arrays are not changed.

            Parameters
            ----------
            indptr, indices : ndarray of int64
                CSR row pointers and column indices of K.
            data : ndarray of float64
                CSR values of K.

            Returns
            -------
            tuple of (indptr, indices, data)
                The CSR arrays of the lower triangle.
            )pbdoc");
    m.def("incomplete_cholesky", &incomplete_cholesky_py, py::arg("indptr"),
            py::arg("indices"), py::arg("data"),
            R"pbdoc(
            Incomplete Cholesky factorisation with zero fill-in, IC(0).

            C++ version of CSR.incomplete_cholesky. Takes the CSR arrays of the
            lower triangle of K and returns the values of L, which has exactly
            the same pattern. L L^T equals K at every stored position. If a
            value under the square root is negative, the result holds NaN at
            that diagonal entry. The input arrays are not changed.

            Parameters
            ----------
            indptr, indices : ndarray of int64
                CSR row pointers and column indices of the lower triangle of K.
            data : ndarray of float64
                CSR values of the lower triangle of K.

            Returns
            -------
            ndarray of float64
                The values of L, in the same order as indices.
            )pbdoc");
    m.def("transpose", &transpose_py, py::arg("indptr"), py::arg("indices"),
            py::arg("data"),
            R"pbdoc(
            Transpose of a square CSR matrix.

            C++ version of CSR.transpose. Entry (i, j) of the input becomes
            entry (j, i). Columns increase within each row of the result, so for
            a lower-triangular input the diagonal is the first stored entry of
            each row. The input arrays are not changed.

            Parameters
            ----------
            indptr, indices : ndarray of int64
                CSR row pointers and column indices.
            data : ndarray of float64
                CSR values.

            Returns
            -------
            tuple of (indptr, indices, data)
                The CSR arrays of the transpose.
            )pbdoc");
    m.def("forward_solve", &forward_solve_py, py::arg("indptr") , py::arg("indices"), 
            py::arg("data"), py::arg("r"), 
            R"pbdoc(
            Solve L y = r for lower-triangular L, from the top row down.

            C++ version of CSR.forward_solve. For each row,
            y(i) = (r(i) - sum of L(i, k) y(k)) / L(i, i), with the sum over the
            stored entries before the diagonal. The diagonal must be the last
            stored entry of each row, as it is for a factor from
            incomplete_cholesky.

            Parameters
            ----------
            indptr, indices : ndarray of int64
                CSR row pointers and column indices of L.
            data : ndarray of float64
                CSR values of L.
            r : ndarray of float64, shape (n,)

            Returns
            -------
            ndarray of float64, shape (n,)
            )pbdoc"); 
    m.def("backward_solve", &backward_solve_py, py::arg("indptr") , py::arg("indices"), 
            py::arg("data"), py::arg("y") , 
            R"pbdoc(
            Solve L^T z = y, from the bottom row up.

            C++ version of CSR.backward_solve. Takes the CSR arrays of L^T
            itself, not L. L^T is upper-triangular, so the diagonal is the
            first stored entry of each row. For each row,
            z(i) = (y(i) - sum of L^T(i, k) z(k)) / L^T(i, i), with the sum over
            the entries after the diagonal.

            Parameters
            ----------
            indptr, indices : ndarray of int64
                CSR row pointers and column indices of L^T.
            data : ndarray of float64
                CSR values of L^T.
            y : ndarray of float64, shape (n,)
                Usually the output of forward_solve.

            Returns
            -------
            ndarray of float64, shape (n,)
            )pbdoc"); 
    m.def("matvec", &matvec_py, py::arg("indptr") , py::arg("indices"), 
            py::arg("data"), py::arg("x") , 
            R"pbdoc(
            Matrix-vector product K @ x for a square CSR matrix.

            C++ version of CSR.matvec. For each row, the sum of its stored
            values times x at their columns. Rows with no entries give zero.

            Parameters
            ----------
            indptr, indices : ndarray of int64
                CSR row pointers and column indices of K.
            data : ndarray of float64
                CSR values of K.
            x : ndarray of float64, shape (n,)

            Returns
            -------
            ndarray of float64, shape (n,)
            )pbdoc"); 
}
