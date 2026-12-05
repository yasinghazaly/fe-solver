"""Tests for the C++ set-up kernels in fesolver._kernels.

lower_triangle, incomplete_cholesky and transpose must give the same
arrays as the Python methods they replace (CSR.lower_triangle,
CSR.incomplete_cholesky, CSR.transpose). A hand-worked 4 x 4 matrix checks
the C++ code exactly, and a reduced cantilever checks it on a real finite
element pattern. The remaining tests check what crosses the Python-C++
boundary: inputs are left unchanged, every call returns new arrays of the
right dtype, strided inputs give the same answer as contiguous ones, and
arrays that do not fit together raise ValueError instead of reading past
the end of memory.
"""
import numpy as np
import pytest
from fesolver.mesh import structured_quad8
from fesolver.elements.quad8 import Quad8
from fesolver.materials import PlaneStressMaterial
from fesolver.assembly import assembly_stiffness
from fesolver.sparse import CSR
from fesolver import _kernels

STEEL = PlaneStressMaterial(209e9, 0.3)

K_4 = np.array([[4., 1., 1., 1.],
                [1., 4., 1., 0.],
                [1., 1., 4., 1.],
                [1., 0., 1., 4.]])


def dense_to_csr(A, symmetric_pattern=False):
    """CSR from a dense array, storing its non-zero entries.

    With symmetric_pattern=True, (i, j) is also stored when only A(j, i) is
    non-zero. Use it for assembled stiffness matrices: round-off can leave
    about 1e-7 at (i, j) and exactly zero at (j, i), and IC(0) takes its
    pattern from the lower triangle only.
    """
    A = np.asarray(A, dtype=float)
    mask = A != 0
    if symmetric_pattern:
        mask = mask | mask.T
    rows, cols = np.nonzero(mask)
    return CSR(rows, cols, A[rows, cols], A.shape[0])


def arrays(M):
    """The three CSR arrays of M, in the order the kernels take them."""
    return M.indptr, M.indices, M.data


def factor(K):
    """The C++ lower triangle and IC(0) values of K, as CSR arrays."""
    L_indptr, L_indices, L_data = _kernels.lower_triangle(*arrays(K))
    values = _kernels.incomplete_cholesky(L_indptr, L_indices, L_data)
    return L_indptr, L_indices, values

@pytest.fixture(scope="module")
def fe_matrix():
    """K_ff of an 8 x 2 Quad8 cantilever fixed at the left end, as a CSR."""
    mesh = structured_quad8(2.0, 0.5, 8, 2)
    K = assembly_stiffness(mesh, Quad8, STEEL, 0.01)
    fixed = [d for node, (x, _) in enumerate(mesh.nodes) if np.isclose(x, 0.0)
             for d in (2 * node, 2 * node + 1)]
    free = np.setdiff1d(np.arange(mesh.n_dofs), fixed)
    return dense_to_csr(K[np.ix_(free, free)], symmetric_pattern=True)

def test_lower_triangle_hand_example():
    L_indptr, L_indices, L_data = _kernels.lower_triangle(*arrays(dense_to_csr(K_4)))
    assert np.array_equal(L_indptr, [0, 1, 3, 6, 9])
    assert np.array_equal(L_indices, [0, 0, 1, 0, 1, 2, 0, 2, 3])
    assert np.array_equal(L_data, [4, 1, 4, 1, 1, 4, 1, 1, 4])


def test_incomplete_cholesky_hand_example():
    _, _, values = factor(dense_to_csr(K_4))
    expected = [2.0, 0.5, 1.9364916731037085, 0.5, 0.38729833462074165,
                1.8973665961010275, 0.5, 0.39528470752104744, 1.8957188610128877]
    assert np.allclose(values, expected, rtol=1e-12, atol=0)

def test_transpose_hand_example():
    L = dense_to_csr(np.tril(K_4))
    T_indptr, T_indices, T_data = _kernels.transpose(*arrays(L))
    assert np.array_equal(T_indptr, [0, 4, 6, 8, 9])
    assert np.array_equal(T_indices, [0, 1, 2, 3, 1, 2, 2, 3, 3])
    assert np.array_equal(T_data, [4, 1, 1, 1, 4, 1, 4, 1, 4])

def test_incomplete_cholesky_breakdown_gives_nan():
    """K = [[1, 2], [2, 1]] is symmetric but not positive definite."""
    L = dense_to_csr(np.tril([[1., 2.], [2., 1.]]))
    values = _kernels.incomplete_cholesky(*arrays(L))
    assert values[0] == 1.0 and values[1] == 2.0
    assert np.isnan(values[2])

def test_lower_triangle_matches_python(fe_matrix):
    L_py = fe_matrix.lower_triangle()
    L_indptr, L_indices, L_data = _kernels.lower_triangle(*arrays(fe_matrix))
    assert np.array_equal(L_indptr, L_py.indptr)
    assert np.array_equal(L_indices, L_py.indices)
    assert np.array_equal(L_data, L_py.data)

def test_incomplete_cholesky_matches_python(fe_matrix):
    L_py = fe_matrix.incomplete_cholesky()
    _, _, values = factor(fe_matrix)
    assert np.allclose(values, L_py.data, rtol=0, atol=1e-12 * np.abs(L_py.data).max())

def test_factor_reproduces_K_on_the_pattern(fe_matrix):
    """The defining property of IC(0): L L^T equals K wherever L stores an entry."""
    L_indptr, L_indices, values = factor(fe_matrix)
    n = fe_matrix.n
    L = np.zeros((n, n))
    for row in range(n):
        L[row, L_indices[L_indptr[row]:L_indptr[row + 1]]] = values[L_indptr[row]:L_indptr[row + 1]]
    K = fe_matrix.to_dense()
    mask = L != 0
    assert np.allclose((L @ L.T)[mask], K[mask], rtol=0, atol=1e-12 * np.abs(K).max())

def test_transpose_matches_python(fe_matrix):
    L = fe_matrix.incomplete_cholesky()
    LT_py = L.transpose()
    T_indptr, T_indices, T_data = _kernels.transpose(*arrays(L))
    assert np.array_equal(T_indptr, LT_py.indptr)
    assert np.array_equal(T_indices, LT_py.indices)
    assert np.array_equal(T_data, LT_py.data)

def test_transposing_twice_gives_the_original(fe_matrix):
    L = fe_matrix.incomplete_cholesky()
    T = _kernels.transpose(*arrays(L))
    B = _kernels.transpose(*T)
    for original, back in zip(arrays(L), B):
        assert np.array_equal(original, back)

def test_transpose_of_lower_triangle_has_the_diagonal_first(fe_matrix):
    """backward_solve relies on this: L^T is upper triangular with the diagonal first."""
    T_indptr, T_indices, _ = _kernels.transpose(*arrays(fe_matrix.incomplete_cholesky()))
    for row in range(fe_matrix.n):
        assert T_indices[T_indptr[row]] == row

def test_cpp_set_up_gives_the_same_preconditioner(fe_matrix):
    """Factor and transpose in C++, then the C++ triangular solves, against pure Python."""
    r = np.random.default_rng(0).standard_normal(fe_matrix.n)
    L_indptr, L_indices, values = factor(fe_matrix)
    T = _kernels.transpose(L_indptr, L_indices, values)
    y = _kernels.forward_solve(L_indptr, L_indices, values, r)
    z = _kernels.backward_solve(*T, y)
    L_py = fe_matrix.incomplete_cholesky()
    z_py = L_py.backward_solve(L_py.transpose(), L_py.forward_solve(L_py, r))
    assert np.allclose(z, z_py, rtol=0, atol=1e-10 * np.abs(z_py).max())

@pytest.mark.parametrize("kernel", [_kernels.lower_triangle,
                                    _kernels.incomplete_cholesky,
                                    _kernels.transpose])
def test_inputs_are_not_modified(fe_matrix, kernel):
    before = [a.copy() for a in arrays(fe_matrix)]
    kernel(*arrays(fe_matrix))
    for b, a in zip(before, arrays(fe_matrix)):
        assert np.array_equal(b, a)

def test_outputs_are_new_arrays_with_the_right_dtypes(fe_matrix):
    for kernel in (_kernels.lower_triangle, _kernels.transpose):
        out = kernel(*arrays(fe_matrix))
        assert out[0].dtype == np.int64 and out[1].dtype == np.int64
        assert out[2].dtype == np.float64
        for new, old in zip(out, arrays(fe_matrix)):
            assert not np.shares_memory(new, old)
    values = _kernels.incomplete_cholesky(*arrays(fe_matrix))
    assert values.dtype == np.float64
    assert not np.shares_memory(values, fe_matrix.data)

def test_strided_input_gives_the_same_answer(fe_matrix):
    """x[::2] is not contiguous. pybind11 must copy it first, not read it as if it were."""
    L = fe_matrix.lower_triangle()
    padded = np.zeros(2 * len(L.data))
    padded[::2] = L.data
    assert not padded[::2].flags["C_CONTIGUOUS"]
    assert np.array_equal(_kernels.incomplete_cholesky(L.indptr, L.indices, padded[::2]),
                          _kernels.incomplete_cholesky(*arrays(L)))

def test_other_dtypes_are_accepted(fe_matrix):
    expected = _kernels.transpose(*arrays(fe_matrix))
    got = _kernels.transpose(fe_matrix.indptr.astype(np.int32),
                             fe_matrix.indices.astype(np.int32),
                             fe_matrix.data)
    for e, g in zip(expected, got):
        assert np.array_equal(e, g)

def test_keyword_arguments_work(fe_matrix):
    a = _kernels.lower_triangle(indptr=fe_matrix.indptr, indices=fe_matrix.indices,
                                data=fe_matrix.data)
    b = _kernels.lower_triangle(*arrays(fe_matrix))
    for x, y in zip(a, b):
        assert np.array_equal(x, y)

SET_UP = [_kernels.lower_triangle, _kernels.incomplete_cholesky, _kernels.transpose]

@pytest.mark.parametrize("kernel", SET_UP)
def test_empty_indptr_raises(kernel):
    with pytest.raises(ValueError, match="indptr"):
        kernel(np.array([], dtype=np.int64), np.array([], dtype=np.int64), np.array([]))

@pytest.mark.parametrize("kernel", SET_UP)
def test_indices_and_data_of_different_length_raise(kernel):
    L = dense_to_csr(np.tril(K_4))
    with pytest.raises(ValueError, match="same length"):
        kernel(L.indptr, L.indices, L.data[:-1])

@pytest.mark.parametrize("kernel", SET_UP)
def test_last_indptr_entry_must_equal_the_number_of_entries(kernel):
    L = dense_to_csr(np.tril(K_4))
    with pytest.raises(ValueError, match="last entry"):
        kernel(L.indptr, L.indices[:-1], L.data[:-1])

@pytest.mark.parametrize("kernel", [_kernels.forward_solve,
                                    _kernels.backward_solve,
                                    _kernels.matvec])
@pytest.mark.parametrize("length", [2, 7])
def test_vector_of_the_wrong_length_raises(kernel, length):
    K = dense_to_csr(K_4)
    with pytest.raises(ValueError, match="number of rows"):
        kernel(*arrays(K), np.ones(length))