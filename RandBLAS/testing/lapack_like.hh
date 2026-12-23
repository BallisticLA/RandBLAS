// Copyright, 2024. See LICENSE for copyright holder information.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// (1) Redistributions of source code must retain the above copyright notice,
// this list of conditions and the following disclaimer.
//
// (2) Redistributions in binary form must reproduce the above copyright
// notice, this list of conditions and the following disclaimer in the
// documentation and/or other materials provided with the distribution.
//
// (3) Neither the name of the copyright holder nor the names of its
// contributors may be used to endorse or promote products derived from
// this software without specific prior written permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
// AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
// IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
// ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
// LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
// CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
// SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
// INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
// CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
// POSSIBILITY OF SUCH DAMAGE.
//

#pragma once

#include "RandBLAS/util.hh"
#include "RandBLAS/dense_skops.hh"

#include <blas.hh>
#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <utility>
#include <tuple>

namespace RandBLAS::testing {

using RandBLAS::RNGState;

template <typename T>
void apply_reflectors(int64_t m, int64_t n, int64_t k, const T* vecs, int64_t ldvecs, T* A, int64_t lda) {
    // A is m-by-n, vecs is m-by-k, both in column-major order.
    // Each column v in vecs must be nonzero; it induces
    // a Householder reflector H = I - 2 vv^T / (v^T v).
    // This function applies the k reflectors in sequence to A,
    // i.e. A <- H_k ... H_1 A.
    auto layout = blas::Layout::ColMajor;
    std::vector<T> w(n);
    for (int64_t i = 0; i < k; ++i) {
        const T* v = vecs + i * ldvecs;
        T tau = (T) 2.0 / blas::dot(m, v, 1, v, 1);
        blas::gemv(layout, blas::Op::Trans, m, n, (T) 1.0, A, lda, v, 1, (T) 0.0, w.data(), 1);
        blas::ger(layout, m, n, -tau, v, 1, w.data(), 1, A, lda);
    }
    return;
}

template <typename T>
int potrf_upper_sequential(int64_t n, T* A, int64_t lda) {
    int64_t j, i, k;
    for (j = 0; j < n; ++j) {
        T* A_j = A + j*lda;                   // column j: rows 0..n-1, unit stride
        for (i = 0; i < j; ++i) {
            const T* A_i = A + i*lda;         // column i: already finalized
            T s = A_j[i];
            for (int64_t k = 0; k < i; ++k) {
                s -= A_i[k] * A_j[k];         // dot of two column-prefixes — both stride 1
            }
            A_j[i] = s / A_i[i];              // divide by U(i,i), the diagonal of column i
        }
        T d = A_j[j];
        for (k = 0; k < j; ++k)
            d -= A_j[k] * A_j[k];             // walks down column j, stride 1
        if (d <= 0) {
            return j + 1;                     // leading minor of order j+1 not SPD
        }
        A_j[j] = std::sqrt(d);
    }
    return 0;
}

template <typename T>
int potrf_upper(int64_t n, T* A, int64_t lda, int64_t b = 64) {
    randblas_require(b > 0);
    auto layout = blas::Layout::ColMajor;
    auto uplo = blas::Uplo::Upper;
    int64_t curr_b = std::min(b, n);
    //  A = [A11, A12]
    //      [*  , A22]
    int code = potrf_upper_sequential(curr_b, A, lda);
    if (code != 0) {
        std::cout << "Matrix indefinite. Returning early from potrf_upper.";
        return code;
    }
    //  A = [R11, A12]
    //      [*  , A22]
    if (curr_b < n) {
        T* R11 = A;                // shape (curr_b,     curr_b    )
        T* A12 = R11 + curr_b*lda; // shape (curr_b,     n - curr_b)
        T* A22 = A12 + curr_b;     // shape (n - curr_b, n - curr_b)
        blas::trsm(
            layout, blas::Side::Left, uplo, blas::Op::Trans, blas::Diag::NonUnit,
            curr_b, n - curr_b, (T) 1.0, R11, lda, A12, lda
        );
        blas::syrk(layout, uplo, blas::Op::Trans,
            n - curr_b, curr_b, (T) -1.0, A12, lda, (T) 1.0, A22, lda
        );
        if (int info = potrf_upper(n-curr_b, A22, lda, b)) {
            return info + curr_b;
        }
    }
    return 0;
}

// If twice=true, then R will also be used as workspace, and must have length at least 2*n*n.
template <typename T>
void chol_qr(int64_t m, int64_t n, T* A, T* R, int64_t chol_block_size = 32, bool twice = false) {
    int64_t lda = m;
    auto layout = blas::Layout::ColMajor;
    auto uplo = blas::Uplo::Upper;
    std::fill(R, R + n*n, (T) 0.0);
    blas::syrk(layout, uplo, blas::Op::Trans, n, m, (T) 1.0, A, lda, (T) 0.0, R, n);
    potrf_upper(n, R, n, chol_block_size);
    blas::trsm(layout, blas::Side::Right, uplo, blas::Op::NoTrans, blas::Diag::NonUnit, m, n, (T) 1.0, R, n, A, lda);
    if (twice) {
        T* R2 = R + n*n;
        chol_qr(m, n, A, R2, chol_block_size, false);
        RandBLAS::overwrite_triangle(layout, blas::Uplo::Lower, n, 1, R,  n);
        // now overwrite R = R2 R with TRMM (saying R2 is the triangular matrix)
        blas::trmm(layout, blas::Side::Left, uplo, blas::Op::NoTrans, blas::Diag::NonUnit, n, n, (T) 1.0, R2, n, R, n);
    }
    return;
}


template <typename T>
bool extremal_eigvals_converged_gershgorin(int64_t n, T* G, T tol) {
    int64_t i_lb = 0;
    int64_t i_ub = 0;
    T upper = -std::numeric_limits<T>::infinity();
    T lower =  std::numeric_limits<T>::infinity();
    for (int64_t i = 0; i < n; ++i) {
        T radius = 0.0;
        T center = G[i + i*n];
        for (int64_t j = 0; j < n; ++j) {
            if (i != j) {
                radius += std::abs(G[i * n + j]);
            }
        }
        if (center + radius >= upper) {
            i_ub = i;
            upper = center + radius;
        }
        if (center - radius <= lower) {
            i_lb = i;
            lower = center - radius;
        }
    }
    T lower_center = G[i_lb + i_lb*n];
    T upper_center = G[i_ub + i_ub*n];
    T lower_radius = std::abs(lower - lower_center);
    T upper_radius = std::abs(upper - upper_center);
    bool lower_converged = lower_radius <= tol * lower_center;
    bool upper_converged = upper_radius <= tol * upper_center;
    bool converged = lower_converged && upper_converged;
    return converged;
}

/**
 * Use Cholesky iteration to compute all eigenvalues of a positive definite matrix A.
 * Run for at most "max_iters" iteration.
 *
 * Use the Gershgorin circle theorem as a stopping criteria.
 *
 */
template <typename T>
int64_t posdef_eig_chol_iteration(int64_t n, T* A, T* eigvals, T reltol, int64_t max_iters, int64_t b = 8) {
    b = std::min(b, n);
    std::vector<T> work(n*n);
    T* G = work.data();
    using blas::Op;
    using blas::Layout;
    using blas::Uplo;
    int64_t iter = 0;
    bool converged = false;
    RandBLAS::RNGState state(1234567);
    std::vector<int64_t> pivots(n, 0);
    for (; iter < max_iters; ++iter) {
        potrf_upper(n, A, n, b);
        RandBLAS::overwrite_triangle(Layout::ColMajor, Uplo::Lower, n, 1, A, n);
        blas::syrk(Layout::ColMajor, Uplo::Upper, Op::NoTrans, n, n, (T) 1.0, A, n, (T) 0.0, G, n);
        RandBLAS::symmetrize(Layout::ColMajor, Uplo::Upper, n, G, n);
        for (int64_t i = 0; i < n; ++i)
            eigvals[i] = G[i * n + i];
        converged = extremal_eigvals_converged_gershgorin(n, G, reltol);
        if (converged)
            break;
        blas::copy(n * n, G, 1, A, 1);
    }
    return (converged) ? iter : -iter;
}

template <typename T>
inline int64_t required_powermethod_iters(int64_t n, T p_fail, T tol) {
    T pi = 4*std::atan(1.0);
    int64_t expectation_bound = (int64_t) std::ceil(( 1.0 + std::log(std::sqrt(pi * (T)n)) )/ tol );

    T temp0 = 1 - tol;
    T temp1 = std::log(1 / temp0);
    T temp2 = tol * p_fail * p_fail;
    int64_t probability_bound_1 = (int64_t) std::log(std::exp(1.) +  (T)0.27 * temp0 * temp1 / temp2) / temp1;
    int64_t probability_bound_2 = (int64_t) std::log(std::sqrt(n) / p_fail) / temp1;
    int64_t probability_bound   = std::min(probability_bound_1, probability_bound_2);

    int64_t num_iters = std::max(expectation_bound, probability_bound);
    return num_iters;
}

// Power iteration from the start vector held in v; v is overwritten with the last iterate.
template <typename T, typename FUNC>
T power_iterations(int64_t n, FUNC &A, T* v, T tol, T failure_prob) {
    std::vector<T> work(n, 0.0);
    T* u = work.data();
    T norm = blas::nrm2(n, v, 1);
    blas::scal(n, (T)1.0/norm, v, 1);
    T lambda = 0.0;
    //
    int64_t num_iters = required_powermethod_iters(n, failure_prob, tol);
    for (int64_t iter = 0; iter < num_iters; ++iter) {
        A(v, u);
        lambda = blas::dot(n, v, 1, u, 1);
        blas::copy(n, u, 1, v, 1);
        norm = blas::nrm2(n, v, 1);
        blas::scal(n, (T)1.0/norm, v, 1);
    }
    return lambda;
}

// Fills v with n standard normal draws by the Box-Muller transform of uniform numbers built from the
// engine's raw output. A standard engine such as std::mt19937 produces the same bits on every platform
// (std::normal_distribution does not), so the draws are the same everywhere up to rounding in log, sqrt and
// cos. The engine must return 32 random bits per call, as std::mt19937 does.
template <typename T, std::uniform_random_bit_generator URBG>
void fill_standard_normal(int64_t n, T* v, URBG &engine) {
    static_assert(URBG::min() == 0 && URBG::max() == 0xFFFFFFFFu, "the engine must return 32 random bits per call");
    // A uniform number in (0, 1) with 53 random bits, never 0 or 1.
    auto uniform = [&engine]() {
        uint64_t hi = engine() >> 5, lo = engine() >> 6;
        return ((double) ((hi << 26) | lo) + 0.5) / 9007199254740992.0;
    };
    const double two_pi = 6.283185307179586;
    for (int64_t i = 0; i < n; i += 2) {
        double r = std::sqrt(-2.0 * std::log(uniform()));
        double theta = two_pi * uniform();
        v[i] = (T) (r * std::cos(theta));
        if (i + 1 < n)
            v[i + 1] = (T) (r * std::sin(theta));
    }
}

// Runs the power method from a standard normal start vector drawn with engine, so that statistical tests of
// RandBLAS' samplers do not rely on those samplers to check themselves. v is overwritten with the last iterate.
template <typename T, typename FUNC, std::uniform_random_bit_generator URBG>
T power_method(int64_t n, FUNC &A, T* v, T tol, T failure_prob, URBG &engine) {
    fill_standard_normal(n, v, engine);
    return power_iterations(n, A, v, tol, failure_prob);
}

// Extremal eigenvalues of the symmetric positive definite matrix A. The callable
// run_power_method(F, v) runs the power method on the operator F from a fresh start vector.
template <typename T, typename POWER_METHOD>
std::pair<T, T> exeigs_powermethod_impl(int64_t n, const T* A, T* eigvecs, std::vector<T> &work, POWER_METHOD &run_power_method) {
    auto layout = blas::Layout::ColMajor;
    RandBLAS::util::require_symmetric(layout, A, n, n, (T) 0.0);

    // Compute the dominant eigenpair. Nothing fancy here.
    auto A_func = [layout, A, n](const T* x, T* y) {
        blas::gemv(layout, blas::Op::NoTrans, n, n, (T) 1.0, A, n, x, 1, (T) 0.0, y, 1);
    };
    T lambda_max = run_power_method(A_func, eigvecs);

    // To compute the smallest eigenpair we'll explicitly invert A. This requires
    // 2n^2 workspace: n^2 workspace for Cholesky of A (since we don't want to destroy A)
    // and another n^2 workspace for TRSMs with the Cholesky factor to get invA.
    //
    // Note: we *could* use less workspace if we were willing to access invA as a linear
    // operator using two calls to TRSV when needed. But this ends up being much slower
    // than explicit inversion for the values of (n, tol) that we care about.
    //
    if ((int64_t) work.size() < 2*n*n)
        work.resize(2*n*n);
    T* chol = work.data();
    blas::copy(n*n, A, 1, chol, 1);
    potrf_upper(n, chol, n);
    T* invA = chol + n*n;
    std::fill(invA, invA + n*n, 0.0);
    for (int i = 0; i < n; ++i)
        invA[i + i*n] = 1.0;
    auto uplo   = blas::Uplo::Upper;
    auto diag   = blas::Diag::NonUnit;
    blas::trsm(layout, blas::Side::Left, uplo, blas::Op::Trans,   diag, n, n, (T) 1.0, chol, n, invA, n);
    blas::trsm(layout, blas::Side::Left, uplo, blas::Op::NoTrans, diag, n, n, (T) 1.0, chol, n, invA, n);

    // Now that we have invA explicitly, getting its dominant eigenpair is effortless.
    auto invA_func = [layout, invA, n](const T* x, T* y) {
        blas::gemv(layout, blas::Op::NoTrans, n, n, (T) 1.0, invA, n, x, 1, (T) 0.0, y, 1);
        return;
    };
    T lambda_min = run_power_method(invA_func, eigvecs + n);
    lambda_min = 1.0/lambda_min;

    return {lambda_max, lambda_min};
}

// Extremal eigenvalues of the symmetric positive definite matrix A by the power method, whose start vectors
// come from engine (see power_method).
template <typename T, std::uniform_random_bit_generator URBG>
std::pair<T, T> exeigs_powermethod(int64_t n, const T* A, T* eigvecs, T tol, T failure_prob, URBG &engine, std::vector<T> work) {
    auto run_power_method = [n, tol, failure_prob, &engine](auto &F, T* v) {
        return power_method<T>(n, F, v, tol, failure_prob, engine);
    };
    return exeigs_powermethod_impl<T>(n, A, eigvecs, work, run_power_method);
}

} // end namespace RandBLAS::testing
