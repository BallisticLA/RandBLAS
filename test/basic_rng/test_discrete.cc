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

#include "RandBLAS/config.h"
#include "RandBLAS/base.hh"
#include "RandBLAS/util.hh"
#include <RandBLAS/random_gen.hh>
#include <RandBLAS/exceptions.hh>
#include <RandBLAS/sparse_skops.hh>
using RandBLAS::RNGState;
using RandBLAS::weights_to_cdf;
using RandBLAS::sample_indices_iid;
using RandBLAS::sample_indices_iid_uniform;
using RandBLAS::repeated_fisher_yates;
#include "RandBLAS/testing/stats.hh"
#include "RandBLAS/testing/comparison.hh"

#if defined(RandBLAS_HAS_OpenMP)
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <iostream>
#include <iterator>
#include <random>
#include <set>
#include <vector>
#include <string>
#include <limits>
#include <cstdint>
#include <numeric>
#include <tuple>
#include <cassert>
#include <gtest/gtest.h>

using std::vector;


class TestSampleIndices : public ::testing::Test
{
    protected:
    
    virtual void SetUp(){};

    virtual void TearDown(){};

    //
    // MARK: With Replacement
    //

    static void test_iid_uniform_smoke(int64_t N, int64_t k, uint32_t seed) { 
        RNGState state(seed);
        vector<int64_t> samples(k, -1);
        sample_indices_iid_uniform(N, k, samples.data(), state);
        int64_t* data = samples.data();
        for (int64_t i = 0; i < k; ++i) {
            ASSERT_LT(data[i], N);
            ASSERT_GE(data[i], 0);
        }
        return;
    }

    static void index_set_kolmogorov_smirnov_tester(
        vector<int64_t> &samples, vector<float> &true_cdf, double critical_value
    ) {
        auto N = (int64_t) true_cdf.size();
        vector<float> sample_cdf(N, 0.0);
        for (int64_t s : samples)
            sample_cdf[s] += 1;
        weights_to_cdf(N, sample_cdf.data());

        for (int i = 0; i < N; ++i) {
            float F_empirical = sample_cdf[i];
            float F_true = true_cdf[i];
            auto diff = (double) std::abs(F_empirical - F_true);
            ASSERT_LT(diff, critical_value);
        }
        return;
    }

    static void test_iid_uniform_kolmogorov_smirnov(int64_t N, double significance, int64_t num_samples, uint32_t seed) {
        using RandBLAS::testing::KolmogorovSmirnovConstants::critical_value_rep_mutator;
        auto critical_value = critical_value_rep_mutator(num_samples, significance);

        vector<float> true_cdf(N, 1.0);
        weights_to_cdf(N, true_cdf.data());

        RNGState state(seed);
        vector<int64_t> samples(num_samples, -1);
        sample_indices_iid_uniform(N, num_samples, samples.data(), state);

        index_set_kolmogorov_smirnov_tester(samples, true_cdf, critical_value);
        return;
    }

    static void test_iid_kolmogorov_smirnov(int64_t N, float exponent, double significance, int64_t num_samples, uint32_t seed) {
        using RandBLAS::testing::KolmogorovSmirnovConstants::critical_value_rep_mutator;
        auto critical_value = critical_value_rep_mutator(num_samples, significance);

        // Make the true CDF 
        vector<float> true_cdf{};
        for (int i = 0; i < N; ++i)
            true_cdf.push_back(std::pow(1.0/((float)i + 1.0), exponent));
        weights_to_cdf(N, true_cdf.data());

        RNGState state(seed);
        vector<int64_t> samples(num_samples, -1);
        sample_indices_iid(N, true_cdf.data(), num_samples, samples.data(), state);

        index_set_kolmogorov_smirnov_tester(samples, true_cdf, critical_value);
        return;
    }

    static void test_iid_degenerate_distributions(uint32_t seed) {
        int64_t N = 100;
        int64_t num_samples = N*N;
        vector<int64_t> samples(num_samples, -1);
        RNGState state(seed);

        // Test case 1: distribution is nonuniform, with mass only on even elements != 10.
        vector<float> true_cdf(N, 0.0);
        for (int i = 0; i < N; i = i + 2)
            true_cdf[i] = 1.0f / ((float) i + 1.0f);
        true_cdf[10] = 0.0;
        weights_to_cdf(N, true_cdf.data());
        sample_indices_iid(N, true_cdf.data(), num_samples, samples.data(), state);
        for (auto s : samples) {
            ASSERT_FALSE(s == 10 || s % 2 == 1) << "s = " << s;
        }

        // Test case 2: distribution is trivial (a delta function),
        // and a negative weight needs to be clipped without error.
        std::fill(true_cdf.begin(), true_cdf.end(), 0.0);
        std::fill(samples.begin(), samples.end(), -1);
        true_cdf[17] = 99.0f;
        true_cdf[3]  = -std::numeric_limits<float>::epsilon()/10;
        randblas_require(true_cdf[3] < 0);
        weights_to_cdf(N, true_cdf.data());
        ASSERT_GE(true_cdf[17], 0.0f);
        sample_indices_iid(N, true_cdf.data(), num_samples, samples.data(), state);
        for (auto s : samples) {
            ASSERT_EQ(s, 17);
        }
        return;
    }

    static void test_updated_rngstates_iid_uniform() {
        RNGState seed;
        int offset = 3456;
        seed.counter.incr(offset);
        int n = 40;
        int k = 17;
        vector<int> unimportant(2*k);
        auto s1 = sample_indices_iid_uniform(n, k, unimportant.data(), seed);
        auto s2 = sample_indices_iid_uniform(n, k, unimportant.data(), s1);
        // check that counter increments are the same for the two samples of k indices.
        auto total_2call = s2.counter.v[0];
        EXPECT_EQ(total_2call-offset, 2*(s1.counter.v[0]-offset));

        // check that the counter increment for a single sample of size 2k is (a) no larger
        // than the total increment for two samples of size k, and (b) is at most one less
        // than the total increment for two samples of size k.
        auto t = sample_indices_iid_uniform(n, 2*k, unimportant.data(), seed);
        auto total_1call = t.counter.v[0];
        EXPECT_LE( total_1call, total_2call    );
        EXPECT_LE( total_2call, total_1call + 1);
    }

    static void test_updated_rngstates_iid() {
        RNGState seed;
        int offset = 8675309;
        seed.counter.incr(offset);
        int n = 29;
        int k = 13;
        vector<int> unimportant(2*k);
        vector<float> cdf(n, 1.0);
        weights_to_cdf(n, cdf.data());

        auto s1 = sample_indices_iid(n, cdf.data(), k, unimportant.data(), seed);
        auto s2 = sample_indices_iid(n, cdf.data(), k, unimportant.data(), s1);
        // check that counter increments are the same for the two samples of k indices.
        auto total_2call = s2.counter.v[0];
        EXPECT_EQ(total_2call-offset, 2*(s1.counter.v[0]-offset));

        // check that the counter increment for a single sample of size 2k is (a) no larger
        // than the total increment for two samples of size k, and (b) is at most one less
        // than the total increment for two samples of size k.
        auto t = sample_indices_iid(n, cdf.data(), 2*k, unimportant.data(), seed);
        auto total_1call = t.counter.v[0];
        EXPECT_LE( total_1call, total_2call    );
        EXPECT_LE( total_2call, total_1call + 1);
    }

    //
    // MARK: Without Replacement
    //

    static vector<float> fisher_yates_cdf(const vector<int64_t> &idxs_major, int64_t K, int64_t num_samples) {
        vector<float> empirical_cdf;

        // If K is 0, then there's nothing to count over and we should just return 1
        if (K == 0) {
            empirical_cdf.push_back(1.0);
        } else {
            // Count how many values in idxs_major are less than K across the samples
            vector<int64_t> counter(K + 1, 0);
            for (int64_t i = 0; i < K * num_samples; i += K) {
                int count = 0;
                for (int64_t j = 0; j < K; ++j) {
                    if (idxs_major[i + j] < K)
                        count += 1;
                }
                counter[count] += 1;
            }
            // Copy counter and normalize to get empirical_cdf
            empirical_cdf.resize(counter.size());
            std::copy(counter.begin(), counter.end(), empirical_cdf.begin());
            weights_to_cdf(empirical_cdf.size(), empirical_cdf.data());
        }

        return empirical_cdf;
    }

    static void fisher_yates_kolmogorov_smirnov_tester(
        const vector<int64_t> &idxs_major, vector<float> &true_cdf, double critical_value, int64_t N, int64_t K, int64_t num_samples
    ) {
        using RandBLAS::testing::ks_check_critval;
        // Calculate the empirical cdf and check critval
        vector<float> empirical_cdf = fisher_yates_cdf(idxs_major, K, num_samples);
        std::pair<int, double> result = ks_check_critval(true_cdf, empirical_cdf, critical_value);
        EXPECT_EQ(result.first, -1) 
            << "\nKS test failed at index " << result.first 
            << " with difference " << result.second << " and critical value " << critical_value
            << "\nTest parameters: " << "N=" << N << " " << "K=" << K << " " << "num_samples=" << num_samples << std::endl;
    }

    static void single_test_fisher_yates_kolmogorov_smirnov(int64_t N, int64_t K, double significance, int64_t num_samples, uint32_t seed) {
        using RandBLAS::testing::hypergeometric_pmf_arr;
        using RandBLAS::testing::KolmogorovSmirnovConstants::critical_value_rep_mutator;

        auto critical_value = critical_value_rep_mutator(num_samples, significance);

        // Initialize arguments for repeated_fisher_yates
        vector<int64_t> indices(K * num_samples);
        RNGState state(seed);

        // Generate repeated Fisher-Yates in idxs_major
        state = repeated_fisher_yates(K, N, num_samples, indices.data(), state);

        // Generate the true hypergeometric cdf (get the pdf first)
        vector<float> true_cdf = hypergeometric_pmf_arr<float>(N, K, K);
        weights_to_cdf(true_cdf.size(), true_cdf.data());

        // Compute the critval and check against it
        fisher_yates_kolmogorov_smirnov_tester(indices, true_cdf, critical_value, N, K, num_samples);

        return;
    }

    static void incr_with_phase_transitions(int64_t &K, int64_t unit_bound = 10, int64_t sqrt_bound = 100) {
        if (K < unit_bound) {
            K += 1;
        } else if (K < sqrt_bound) {
            // Step in square root scale up to sqrt_bound
            K += (int64_t) std::pow(std::sqrt(K) + 1, 2);
        } else {
            // Step in log-scale after sqrt_bound
            // Log base to give 5 steps for each order of magnitude
            K *= std::pow(10.0, 0.2);
        }
        return;
    }

    static void test_fisher_yates_kolmogorov_smirnov(int64_t N, double significance, int64_t num_samples, uint32_t seed) {
        int64_t K = 0;
        while (K <= N) {
            single_test_fisher_yates_kolmogorov_smirnov(N, K, significance, num_samples, seed);
            incr_with_phase_transitions(K);
        }
    }

    static void test_updated_rngstates_fisher_yates() {
        RNGState seed;
        int offset = 306;
        seed.counter.incr(offset);
        int n = 29;
        int k = 17;
        int r1 = 1;
        int r2 = 3;
        int r_total  = r1 + r2;
        vector<int> twocall(r_total*k);
        vector<int> onecall(r_total*k);

        auto s1 = repeated_fisher_yates(k, n, r1, twocall.data(), seed);
        auto s2 = repeated_fisher_yates(k, n, r2, twocall.data() + r1*k, s1);
        auto ctr_twocall = (int) s2.counter.v[0];
        auto expect_incr = (int) std::ceil(((float)r_total/r1)*(s1.counter.v[0]-offset));
        EXPECT_EQ(ctr_twocall - offset, expect_incr);

        auto t = repeated_fisher_yates(k, n, r_total, onecall.data(), seed);
        auto ctr_onecall = t.counter.v[0];
        EXPECT_EQ( ctr_onecall, ctr_twocall );

        auto msg = RandBLAS::testing::buffs_approx_equal(onecall.data(), twocall.data(), r_total*k, __RANDBLAS_PRETTY_FUNCTION__, __FILE__, __LINE__);
        if (msg.size() > 0) {
            FAIL() << msg;
        }
    }

};

TEST_F(TestSampleIndices, rngstate_updates_iid_uniform) {
    test_updated_rngstates_iid_uniform();
}

TEST_F(TestSampleIndices, rngstate_updates_iid) {
    test_updated_rngstates_iid();
}

TEST_F(TestSampleIndices, rngstate_updates_fisher_yates) {
    test_updated_rngstates_fisher_yates();
}

TEST_F(TestSampleIndices, fisher_yates_can_sort_major_axis_vectors) {
    // Sparse-operator construction needs each major-axis vector in ascending
    // coordinate order, while the public sampling function preserves the raw
    // Fisher--Yates order. Generate both forms from the same state, manually
    // sort each raw (coordinate, value) pair, and compare that reference with
    // the opt-in sorted result. This also checks that sorting leaves the minor
    // coordinate and returned RNG state unchanged.
    constexpr int64_t dim_major = 29;
    constexpr int64_t num_vectors = 8;
    constexpr int64_t vec_nnz = 7;
    constexpr int64_t nnz = num_vectors * vec_nnz;
    RandBLAS::RNGState<> seed(1729);
    seed.counter.incr(306);
    std::vector<int64_t> raw_major(nnz);
    std::vector<int64_t> raw_minor(nnz);
    std::vector<double> raw_vals(nnz);
    std::vector<int64_t> sorted_major(nnz);
    std::vector<int64_t> sorted_minor(nnz);
    std::vector<double> sorted_vals(nnz);

    auto raw_state = RandBLAS::sparse::repeated_fisher_yates(
        seed, vec_nnz, dim_major, num_vectors,
        raw_major.data(), raw_minor.data(), raw_vals.data(), false
    );
    auto sorted_state = RandBLAS::sparse::repeated_fisher_yates(
        seed, vec_nnz, dim_major, num_vectors,
        sorted_major.data(), sorted_minor.data(), sorted_vals.data(), true
    );

    EXPECT_EQ(sorted_state, raw_state);
    for (int64_t i = 0; i < num_vectors; ++i) {
        const int64_t offset = i * vec_nnz;
        std::vector<std::pair<int64_t, double>> expected(vec_nnz);
        for (int64_t j = 0; j < vec_nnz; ++j) {
            expected[j] = {raw_major[offset + j], raw_vals[offset + j]};
        }
        std::sort(expected.begin(), expected.end());
        for (int64_t j = 0; j < vec_nnz; ++j) {
            EXPECT_EQ(sorted_major[offset + j], expected[j].first);
            EXPECT_EQ(sorted_vals[offset + j], expected[j].second);
            EXPECT_EQ(sorted_minor[offset + j], i);
        }
    }
}


#if defined(RandBLAS_HAS_OpenMP)
TEST_F(TestSampleIndices, fisher_yates_is_thread_count_independent) {
    // Parallel sampling must reproduce the serial samples and the serial end
    // state exactly. Use one thread to define the reference result, then repeat
    // the same call with one, two, and four threads. The two vec_nnz values
    // exercise both the single-index fast path and the general Fisher-Yates
    // path, and the nonzero initial counter catches implementations that
    // accidentally treat the counter as though it always starts at zero.
    constexpr int64_t n = 29;
    constexpr int64_t num_vectors = 2048;
    constexpr std::array<int64_t, 2> vec_nnz_values{1, 7};
    constexpr std::array<int, 3> thread_counts{1, 2, 4};
    const int saved_dynamic = omp_get_dynamic();
    const int saved_max_threads = omp_get_max_threads();
    omp_set_dynamic(0);

    for (int64_t vec_nnz : vec_nnz_values) {
        RandBLAS::RNGState<> seed(1729);
        seed.counter.incr(306);
        std::vector<int64_t> expected(num_vectors * vec_nnz, -1);

        omp_set_num_threads(1);
        auto expected_state = RandBLAS::repeated_fisher_yates(
            vec_nnz, n, num_vectors, expected.data(), seed
        );

        for (int thread_count : thread_counts) {
            std::vector<int64_t> actual(num_vectors * vec_nnz, -1);
            omp_set_num_threads(thread_count);
            auto actual_state = RandBLAS::repeated_fisher_yates(
                vec_nnz, n, num_vectors, actual.data(), seed
            );
            EXPECT_EQ(actual, expected);
            EXPECT_EQ(actual_state, expected_state);
        }
    }

    omp_set_num_threads(saved_max_threads);
    omp_set_dynamic(saved_dynamic);
}

TEST_F(TestSampleIndices, fisher_yates_is_exact_at_parallel_policy_boundary) {
    // General Fisher-Yates enters the parallel path when num_vectors * vec_nnz
    // reaches 1024. With vec_nnz = 4, 255 vectors give 1020 units of useful
    // work and stay serial, while 256 vectors give 1024 and use the four
    // available threads. Compare both workloads against one-thread references
    // to check exactness on either side of that policy boundary.
    constexpr int64_t n = 29;
    constexpr int64_t vec_nnz = 4;
    constexpr std::array<int64_t, 2> num_vectors_values{255, 256};
    const int saved_dynamic = omp_get_dynamic();
    const int saved_max_threads = omp_get_max_threads();
    omp_set_dynamic(0);
    omp_set_num_threads(4);

    EXPECT_EQ(RandBLAS::sparse::sparse_sampling_thread_count(n, 255, vec_nnz, true), 1);
    EXPECT_EQ(RandBLAS::sparse::sparse_sampling_thread_count(n, 256, vec_nnz, true), 4);

    RandBLAS::RNGState<> seed(20260822);
    seed.counter.incr(173);
    for (int64_t num_vectors : num_vectors_values) {
        std::vector<int64_t> expected(num_vectors * vec_nnz, -1);
        std::vector<int64_t> actual(num_vectors * vec_nnz, -1);
        omp_set_num_threads(1);
        auto expected_state = RandBLAS::repeated_fisher_yates(
            vec_nnz, n, num_vectors, expected.data(), seed
        );
        omp_set_num_threads(4);
        auto actual_state = RandBLAS::repeated_fisher_yates(
            vec_nnz, n, num_vectors, actual.data(), seed
        );

        EXPECT_EQ(actual, expected);
        EXPECT_EQ(actual_state, expected_state);
    }

    omp_set_num_threads(saved_max_threads);
    omp_set_dynamic(saved_dynamic);
}

TEST_F(TestSampleIndices, sparse_sampling_thread_policy_uses_available_threads) {
    // The sampling policy should use the OpenMP threads available to a large
    // job without paying parallel overhead for a small job. Advertise four
    // threads, then check one problem above the policy's work threshold and
    // one below it.
    const int saved_dynamic = omp_get_dynamic();
    const int saved_max_threads = omp_get_max_threads();
    omp_set_dynamic(0);
    omp_set_num_threads(4);

    EXPECT_EQ(RandBLAS::sparse::sparse_sampling_thread_count(2000, 100000, 4, true), 4);
    EXPECT_EQ(RandBLAS::sparse::sparse_sampling_thread_count(2000, 100, 4, true), 1);

    omp_set_num_threads(saved_max_threads);
    omp_set_dynamic(saved_dynamic);
}
#endif


TEST_F(TestSampleIndices, smoke_3_x_10) {
    for (uint32_t i = 0; i < 10; ++i)
        test_iid_uniform_smoke(3, 10, i);
}

TEST_F(TestSampleIndices, smoke_10_x_3) {
    for (uint32_t i = 0; i < 10; ++i)
        test_iid_uniform_smoke(10, 3, i);
}

TEST_F(TestSampleIndices, smoke_med) {
    for (uint32_t i = 0; i < 10; ++i)
        test_iid_uniform_smoke((int) 1e6 , 6000, i);
}

TEST_F(TestSampleIndices, smoke_big) {
    int64_t huge_N = std::numeric_limits<int64_t>::max() / 2;
    for (uint32_t i = 0; i < 10; ++i)
        test_iid_uniform_smoke(huge_N, 1000, i);
}

TEST_F(TestSampleIndices, support_of_degenerate_distributions) {
    for (uint32_t i = 789; i < 799; ++i)
        test_iid_degenerate_distributions(i);
}

TEST_F(TestSampleIndices, iid_uniform_ks_generous) {
    double s = 1e-6;
    test_iid_uniform_kolmogorov_smirnov(100,     s, 100000, 0);
    test_iid_uniform_kolmogorov_smirnov(10000,   s, 1000,   0);
    test_iid_uniform_kolmogorov_smirnov(1000000, s, 1000,   0);
}

TEST_F(TestSampleIndices, iid_uniform_ks_moderate) {
    float s = 1e-4;
    test_iid_uniform_kolmogorov_smirnov(100,     s, 100000, 0);
    test_iid_uniform_kolmogorov_smirnov(10000,   s, 1000,   0);
    test_iid_uniform_kolmogorov_smirnov(1000000, s, 1000,   0);
}

TEST_F(TestSampleIndices, iid_uniform_ks_skeptical) {
    float s = 1e-2;
    test_iid_uniform_kolmogorov_smirnov(100,     s, 100000, 0);
    test_iid_uniform_kolmogorov_smirnov(10000,   s, 1000,   0);
    test_iid_uniform_kolmogorov_smirnov(1000000, s, 1000,   0);
}


TEST_F(TestSampleIndices, iid_ks_generous) {
    double s = 1e-6;
    test_iid_kolmogorov_smirnov(100,      1, s, 100000, 0);
    test_iid_kolmogorov_smirnov(10000,    1, s, 1000,   0);
    test_iid_kolmogorov_smirnov(1000000,  1, s, 1000,   0);
    test_iid_kolmogorov_smirnov(100,      3, s, 100000, 0);
    test_iid_kolmogorov_smirnov(10000,    3, s, 1000,   0);
    test_iid_kolmogorov_smirnov(1000000,  3, s, 1000,   0);
}

TEST_F(TestSampleIndices, iid_ks_moderate) {
    float s = 1e-4;
    test_iid_kolmogorov_smirnov(100,      1, s, 100000, 0);
    test_iid_kolmogorov_smirnov(10000,    1, s, 1000,   0);
    test_iid_kolmogorov_smirnov(1000000,  1, s, 1000,   0);
    test_iid_kolmogorov_smirnov(100,      3, s, 100000, 0);
    test_iid_kolmogorov_smirnov(10000,    3, s, 1000,   0);
    test_iid_kolmogorov_smirnov(1000000,  3, s, 1000,   0);
}

TEST_F(TestSampleIndices, iid_ks_skeptical) {
    float s = 1e-2;
    test_iid_kolmogorov_smirnov(100,      1, s, 100000, 0);
    test_iid_kolmogorov_smirnov(10000,    1, s, 1000,   0);
    test_iid_kolmogorov_smirnov(1000000,  1, s, 1000,   0);
    test_iid_kolmogorov_smirnov(100,      3, s, 100000, 0);
    test_iid_kolmogorov_smirnov(10000,    3, s, 1000,   0);
    test_iid_kolmogorov_smirnov(1000000,  3, s, 1000,   0);
}


TEST_F(TestSampleIndices, fisher_yates_ks_generous)
{
    double s = 1e-6;
    test_fisher_yates_kolmogorov_smirnov(10, s, 10000, 0);
    test_fisher_yates_kolmogorov_smirnov(100, s, 10000, 0);
    test_fisher_yates_kolmogorov_smirnov(1000, s, 1000, 0);
}

TEST_F(TestSampleIndices, fisher_yates_ks_moderate)
{
    double s = 1e-4;
    test_fisher_yates_kolmogorov_smirnov(10, s, 10000, 0);
    test_fisher_yates_kolmogorov_smirnov(100, s, 10000, 0);
    test_fisher_yates_kolmogorov_smirnov(1000, s, 1000, 0);
}

TEST_F(TestSampleIndices, fisher_yates_ks_skeptical)
{
    double s = 1e-2;
    test_fisher_yates_kolmogorov_smirnov(10, s, 10000, 0);
    test_fisher_yates_kolmogorov_smirnov(100, s, 10000, 0);
    test_fisher_yates_kolmogorov_smirnov(1000, s, 1000, 0);
}

namespace {

// Minimal deterministic CBRNG matching Random123's interface so tests can feed
// exact boundary integer outputs (0, 1, midpoints, UINT_MAX) into
// sample_indices_iid without relying on brute-force searches.
template <typename UInt>
struct ScriptedCBRNG {
    using base_rng = std::conditional_t<
        sizeof(UInt) == sizeof(uint32_t),
        r123::Philox4x32,
        r123::Philox4x64
    >;
    using ctr_type = typename base_rng::ctr_type;
    using key_type = typename base_rng::key_type;

    ctr_type operator()(ctr_type c, key_type) const {
        constexpr UInt max_u = std::numeric_limits<UInt>::max();
        constexpr UInt mid_u = max_u / 2;
        if (c.v[0] == 0) {
            return ctr_type{{UInt(0), UInt(1), mid_u, max_u}};
        }
        return ctr_type{{max_u, max_u - UInt(1), max_u - UInt(64), UInt(0)}};
    }
};

template <typename T>
void check_weights_to_cdf_exact_sums(const std::vector<int> &sums) {
    for (int total : sums) {
        std::vector<T> w = {T(1), T(total - 1)};
        weights_to_cdf(2, w.data());
        EXPECT_GE(w[0], T(0));
        EXPECT_LE(w[0], w[1]);
        EXPECT_EQ(w[1], T(1)) << "total = " << total;
        EXPECT_EQ(w[0], T(1) / T(total)) << "total = " << total;
    }
}

template <typename T, typename UInt>
void check_extreme_cdf_sampling(int total_weight) {
    using RNG = ScriptedCBRNG<UInt>;
    RNGState<RNG> state;

    // 2-element distribution whose sum makes sum * (1 / sum) < 1 in T.
    {
        std::vector<T> cdf = {T(1), T(total_weight - 1)};
        weights_to_cdf(2, cdf.data());
        ASSERT_EQ(cdf[1], T(1));

        std::vector<int64_t> samples(8, -1);
        sample_indices_iid(2, cdf.data(), 8, samples.data(), state);
        for (int64_t s : samples) {
            EXPECT_GE(s, 0);
            EXPECT_LT(s, 2);
        }
        // Raw output max_u (lane 3 of counter 0 and lane 0 of counter 1) must
        // map to the last positive-weight index, never out of bounds (2).
        EXPECT_EQ(samples[3], 1);
        EXPECT_EQ(samples[4], 1);
    }

    // Trailing zero weights must never be sampled, even when u01 hits 1.0.
    {
        std::vector<T> cdf = {T(1), T(total_weight - 1), T(0), T(0)};
        weights_to_cdf(4, cdf.data());
        ASSERT_EQ(cdf[1], T(1));
        ASSERT_EQ(cdf[2], T(1));
        ASSERT_EQ(cdf[3], T(1));

        std::vector<int64_t> samples(8, -1);
        sample_indices_iid(4, cdf.data(), 8, samples.data(), state);
        for (int64_t s : samples) {
            EXPECT_TRUE(s == 0 || s == 1) << "unexpected trailing-zero sample " << s;
        }
        EXPECT_EQ(samples[3], 1);
        EXPECT_EQ(samples[4], 1);
    }

    // Leading zero weights must never be sampled, even when raw output is 0.
    {
        std::vector<T> cdf = {T(0), T(0), T(1), T(total_weight - 1)};
        weights_to_cdf(4, cdf.data());
        ASSERT_EQ(cdf[0], T(0));
        ASSERT_EQ(cdf[1], T(0));
        ASSERT_EQ(cdf[3], T(1));

        std::vector<int64_t> samples(8, -1);
        sample_indices_iid(4, cdf.data(), 8, samples.data(), state);
        for (int64_t s : samples) {
            EXPECT_TRUE(s == 2 || s == 3) << "unexpected leading-zero sample " << s;
        }
        // Raw output 0 produces u01 = 2^-(W+1) > 0, which skips leading zeros.
        EXPECT_EQ(samples[0], 2);
        EXPECT_EQ(samples[3], 3);
    }

    // Interior zero weight must never be sampled.
    {
        std::vector<T> cdf = {T(1), T(0), T(total_weight - 1)};
        weights_to_cdf(3, cdf.data());
        ASSERT_EQ(cdf[0], cdf[1]);
        ASSERT_EQ(cdf[2], T(1));

        std::vector<int64_t> samples(8, -1);
        sample_indices_iid(3, cdf.data(), 8, samples.data(), state);
        for (int64_t s : samples) {
            EXPECT_TRUE(s == 0 || s == 2) << "unexpected interior-zero sample " << s;
        }
    }

    // Single-element distribution (n == 1) always returns 0.
    {
        T cdf[1] = {T(total_weight)};
        weights_to_cdf(1, cdf);
        ASSERT_EQ(cdf[0], T(1));

        std::vector<int64_t> samples(8, -1);
        sample_indices_iid(1, cdf, 8, samples.data(), state);
        for (int64_t s : samples) {
            EXPECT_EQ(s, 0);
        }
    }
}

template <typename RNG>
concept u01_generate_without_explicit_scalar = requires(
    RNG &g, typename RNG::ctr_type c, typename RNG::key_type k
) {
    r123ext::u01::generate(g, c, k);
};

} // namespace

TEST_F(TestSampleIndices, weights_to_cdf_exact_unit_endpoint) {
    // Smallest integer totals where total * (1 / total) < 1 in IEEE-754.
    check_weights_to_cdf_exact_sums<float>({41, 47, 55, 61, 82, 83, 94, 97});
    check_weights_to_cdf_exact_sums<double>({41, 49, 98});
}

TEST_F(TestSampleIndices, weights_to_cdf_recovers_small_increments) {
    auto check = []<typename T>() {
        // Adding half an ulp to one repeatedly leaves a naive sum at one.
        // Together these four increments change both the prefix and the total.
        const T eps = std::numeric_limits<T>::epsilon();
        const T h = eps / 2;
        T w[] = {1, h, h, 0, h, h, 1, 0};
        weights_to_cdf(8, w);
        const T total = 2 + 2 * eps;
        EXPECT_EQ(w[0], 1 / total);
        EXPECT_EQ(w[2], (1 + eps) / total);
        EXPECT_EQ(w[3], w[2]);
        EXPECT_EQ(w[5], (1 + 2 * eps) / total);
        EXPECT_EQ(w[6], 1);
        EXPECT_EQ(w[7], 1);
        EXPECT_TRUE(std::is_sorted(w, w + 8));
    };
    check.operator()<float>();
    check.operator()<double>();
}

TEST_F(TestSampleIndices, weights_to_cdf_validation_errors) {
    double w_ok[2] = {1.0, 40.0};
    EXPECT_THROW(weights_to_cdf(0, w_ok), RandBLAS::Error);
    EXPECT_THROW(weights_to_cdf(-1, w_ok), RandBLAS::Error);
    EXPECT_THROW(weights_to_cdf<double>(2, nullptr), RandBLAS::Error);

    // Downstream consumers (e.g., RandLAPACK RPCholesky) distinguish zero-sum
    // and negative-entry failures by the condition substring in Error::what().
    try {
        double w_zero[2] = {0.0, 0.0};
        weights_to_cdf(2, w_zero);
        FAIL() << "expected RandBLAS::Error for zero-sum weights";
    } catch (const RandBLAS::Error &e) {
        EXPECT_NE(std::string(e.what()).find("sum >="), std::string::npos);
    }

    try {
        double w_neg[2] = {1.0, -1.0};
        weights_to_cdf(2, w_neg);
        FAIL() << "expected RandBLAS::Error for negative weight";
    } catch (const RandBLAS::Error &e) {
        EXPECT_NE(std::string(e.what()).find("val >= error_if_below"), std::string::npos);
    }

    double w_nan[2] = {1.0, std::numeric_limits<double>::quiet_NaN()};
    EXPECT_THROW(weights_to_cdf(2, w_nan), RandBLAS::Error);

    double w_inf[2] = {1.0, std::numeric_limits<double>::infinity()};
    EXPECT_THROW(weights_to_cdf(2, w_inf), RandBLAS::Error);

    float w_overflow[2] = {
        std::numeric_limits<float>::max(),
        std::numeric_limits<float>::max()
    };
    EXPECT_THROW(weights_to_cdf(2, w_overflow), RandBLAS::Error);
}

TEST_F(TestSampleIndices, sample_indices_iid_extreme_outputs_and_zero_weights) {
    check_extreme_cdf_sampling<float, uint32_t>(41);
    check_extreme_cdf_sampling<double, uint32_t>(49);
    check_extreme_cdf_sampling<float, uint64_t>(41);
    check_extreme_cdf_sampling<double, uint64_t>(49);
}

TEST_F(TestSampleIndices, sample_indices_iid_preserves_direct_u01_precision) {
    // 1. Float CDF with 32-bit counter: raw 0 maps to 2^-33 via r123::u01<float>,
    //    which resolves a tiny positive leading probability (< 2^-24) that an
    //    intermediate [-1, 1] -> [0, 1] conversion collapsed near 0.
    {
        using RNG = ScriptedCBRNG<uint32_t>;
        RNGState<RNG> state;
        const float p0 = std::ldexp(1.0f, -30);
        float cdf[2] = {p0, 1.0f};
        int64_t samples[4] = {-1, -1, -1, -1};
        sample_indices_iid(2, cdf, 4, samples, state);
        EXPECT_EQ(samples[0], 0); // u01<float>(0) = 2^-33 <= 2^-30
        EXPECT_EQ(samples[1], 0); // u01<float>(1) = 3 * 2^-33 <= 2^-30
        EXPECT_EQ(samples[2], 1); // u01<float>(mid) ~ 0.5 > 2^-30
        EXPECT_EQ(samples[3], 1); // u01<float>(max) = 1.0 > 2^-30
    }

    // 2. Double CDF with 32-bit counter: converting directly to double preserves
    //    all 32 bits instead of truncating through 24-bit float. Here
    //    u01<double>(0) = 2^-33 < 2^-32 < 3 * 2^-33 = u01<double>(1).
    {
        using RNG = ScriptedCBRNG<uint32_t>;
        RNGState<RNG> state;
        const double threshold = std::ldexp(1.0, -32);
        double cdf[2] = {threshold, 1.0};
        int64_t samples[4] = {-1, -1, -1, -1};
        sample_indices_iid(2, cdf, 4, samples, state);
        EXPECT_EQ(samples[0], 0); // 2^-33 <= 2^-32
        EXPECT_EQ(samples[1], 1); // 3 * 2^-33 > 2^-32
        EXPECT_EQ(samples[2], 1);
        EXPECT_EQ(samples[3], 1);
    }

    // 3. Double CDF with 64-bit counter: resolves sub-2^-53 leading weights.
    {
        using RNG = ScriptedCBRNG<uint64_t>;
        RNGState<RNG> state;
        const double p0 = std::ldexp(1.0, -60);
        double cdf[2] = {p0, 1.0};
        int64_t samples[4] = {-1, -1, -1, -1};
        sample_indices_iid(2, cdf, 4, samples, state);
        EXPECT_EQ(samples[0], 0); // u01<double>(0) = 2^-65 <= 2^-60
        EXPECT_EQ(samples[1], 0); // u01<double>(1) = 3 * 2^-65 <= 2^-60
        EXPECT_EQ(samples[2], 1);
        EXPECT_EQ(samples[3], 1);
    }
}

TEST_F(TestSampleIndices, uniform_index_validation) {
    RNGState state(123);
    int32_t sample = -1;
    int32_t *none = nullptr;
    float *no_signs = nullptr;
    constexpr int64_t limit = int64_t{1} << 31;
    EXPECT_THROW(sample_indices_iid_uniform(0, 1, &sample, state), RandBLAS::Error);
    EXPECT_THROW(sample_indices_iid_uniform(-1, 1, &sample, state), RandBLAS::Error);
    EXPECT_THROW(sample_indices_iid_uniform(2, -1, &sample, state), RandBLAS::Error);
    EXPECT_THROW(sample_indices_iid_uniform(2, 1, none, state), RandBLAS::Error);
    EXPECT_THROW(sample_indices_iid_uniform(2, 1, &sample, no_signs, state), RandBLAS::Error);
    EXPECT_THROW(sample_indices_iid_uniform(limit + 1, 1, &sample, state), RandBLAS::Error);
    EXPECT_THROW(RandBLAS::repeated_fisher_yates(1, limit + 1, 1, &sample, state), RandBLAS::Error);
    EXPECT_EQ(sample_indices_iid_uniform(2, 0, none, state), state);
    EXPECT_EQ(sample_indices_iid_uniform(2, 0, none, no_signs, state), state);
    EXPECT_EQ(sample, -1);
    sample_indices_iid_uniform(limit, 1, &sample, state);
    EXPECT_GE(sample, 0);
}

TEST_F(TestSampleIndices, sparse_index_type_boundary) {
    RNGState state(123);
    int8_t rows[128], cols[128];
    double vals[128];
    int64_t nnz = 0;
    auto sample = [&](int64_t n) {
        RandBLAS::SparseDist dist(1, n, 1, RandBLAS::Axis::Long);
        RandBLAS::fill_sparse_unpacked(dist, 1, n, 0, 0, nnz, vals, rows, cols, state);
    };
    EXPECT_THROW(sample(129), RandBLAS::Error);
    sample(128);
    EXPECT_EQ(nnz, 1);
    EXPECT_GE(cols[0], 0);

    // The loop count can be one greater than the largest representable index.
    repeated_fisher_yates(128, 128, 1, rows, state);
    std::sort(rows, rows + 128);
    for (int i = 0; i < 128; ++i)
        EXPECT_EQ(rows[i], i);
}

TEST_F(TestSampleIndices, sample_indices_iid_validation_and_edge_cases) {
    RNGState state(123);
    float good_cdf[2] = {1.0f / 41.0f, 1.0f};
    int64_t samples[4] = {-1, -1, -1, -1};

    EXPECT_THROW(sample_indices_iid(0, good_cdf, 4, samples, state), RandBLAS::Error);
    EXPECT_THROW(sample_indices_iid(-2, good_cdf, 4, samples, state), RandBLAS::Error);
    EXPECT_THROW(sample_indices_iid<float>(2, nullptr, 4, samples, state), RandBLAS::Error);
    EXPECT_THROW(sample_indices_iid(2, good_cdf, -1, samples, state), RandBLAS::Error);
    EXPECT_THROW(sample_indices_iid<float>(2, good_cdf, 4, static_cast<int64_t*>(nullptr), state), RandBLAS::Error);

    // Reject a CDF whose last entry fell short of 1.0 due to rounding (such as
    // 41.0f * (1.0f / 41.0f)) or exceeded 1.0, or starts below 0.
    float short_cdf[2] = {1.0f / 41.0f, 41.0f * (1.0f / 41.0f)};
    ASSERT_LT(short_cdf[1], 1.0f);
    EXPECT_THROW(sample_indices_iid(2, short_cdf, 4, samples, state), RandBLAS::Error);

    float over_cdf[2] = {0.5f, 1.0f + std::numeric_limits<float>::epsilon()};
    EXPECT_THROW(sample_indices_iid(2, over_cdf, 4, samples, state), RandBLAS::Error);

    float neg_cdf[2] = {-0.01f, 1.0f};
    EXPECT_THROW(sample_indices_iid(2, neg_cdf, 4, samples, state), RandBLAS::Error);

    float nan_cdf[2] = {0.5f, std::numeric_limits<float>::quiet_NaN()};
    EXPECT_THROW(sample_indices_iid(2, nan_cdf, 4, samples, state), RandBLAS::Error);

    // k == 0 is a valid no-op that leaves RNGState untouched even with null samples.
    auto next_zero = sample_indices_iid<float>(2, good_cdf, 0, static_cast<int64_t*>(nullptr), state);
    EXPECT_EQ(next_zero, state);

    // Exact multiple of len_c advances counter by k / len_c, matching partial-block rounding up.
    auto next_exact = sample_indices_iid(2, good_cdf, 4, samples, state);
    EXPECT_EQ(next_exact.counter.v[0], state.counter.v[0] + 1);
    auto next_five_buf = std::vector<int32_t>(5, -1);
    auto next_five = sample_indices_iid(2, good_cdf, 5, next_five_buf.data(), state);
    EXPECT_EQ(next_five.counter.v[0], state.counter.v[0] + 2);
    for (int32_t s : next_five_buf) {
        EXPECT_GE(s, 0);
        EXPECT_LT(s, 2);
    }
}

TEST_F(TestSampleIndices, sample_indices_iid_two_weight_41_and_49_ks) {
    using RandBLAS::testing::KolmogorovSmirnovConstants::critical_value_rep_mutator;
    int64_t num_samples = 100000;
    double sig = 1e-4;
    const double crit = critical_value_rep_mutator(num_samples, sig);

    // Float {1, 40} with default Philox4x32.
    {
        std::vector<float> cdf = {1.0f, 40.0f};
        weights_to_cdf(2, cdf.data());
        std::vector<int64_t> samples(num_samples, -1);
        sample_indices_iid(2, cdf.data(), num_samples, samples.data(), RNGState(0));
        for (int64_t s : samples) {
            ASSERT_GE(s, 0);
            ASSERT_LT(s, 2);
        }
        index_set_kolmogorov_smirnov_tester(samples, cdf, crit);
    }

    // Double {1, 48} with default Philox4x32 and with Philox4x64.
    {
        std::vector<double> cdf = {1.0, 48.0};
        weights_to_cdf(2, cdf.data());
        for (bool use_64bit : {false, true}) {
            std::vector<int64_t> samples(num_samples, -1);
            if (use_64bit) {
                sample_indices_iid(2, cdf.data(), num_samples, samples.data(), RNGState<r123::Philox4x64>(0));
            } else {
                sample_indices_iid(2, cdf.data(), num_samples, samples.data(), RNGState<r123::Philox4x32>(0));
            }
            int64_t count0 = 0;
            for (int64_t s : samples) {
                ASSERT_GE(s, 0);
                ASSERT_LT(s, 2);
                if (s == 0) ++count0;
            }
            double empirical_p0 = static_cast<double>(count0) / static_cast<double>(num_samples);
            EXPECT_LT(std::abs(empirical_p0 - cdf[0]), crit);
        }
    }
}

TEST_F(TestSampleIndices, r123ext_u01_matches_r123_and_stays_in_unit_interval) {
    // u01::generate must require an explicit scalar type parameter (not infer it
    // from the CBRNG counter width).
    static_assert(!u01_generate_without_explicit_scalar<r123::Philox4x32>);
    static_assert(!u01_generate_without_explicit_scalar<r123::Philox4x64>);

    {
        r123::Philox4x32 gen;
        r123::Philox4x32::ctr_type ctr{{7, 0, 0, 0}};
        r123::Philox4x32::key_type key{{42, 0}};
        auto got_f = r123ext::u01::generate<float>(gen, ctr, key);
        auto ref_f = r123::u01all<float>(gen(ctr, key));
        EXPECT_EQ(got_f, ref_f);
        for (float v : got_f) {
            EXPECT_GT(v, 0.0f);
            EXPECT_LE(v, 1.0f);
        }
        auto got_d = r123ext::u01::generate<double>(gen, ctr, key);
        auto ref_d = r123::u01all<double>(gen(ctr, key));
        EXPECT_EQ(got_d, ref_d);
        for (double v : got_d) {
            EXPECT_GT(v, 0.0);
            EXPECT_LT(v, 1.0);
        }
    }
    {
        r123::Philox4x64 gen;
        r123::Philox4x64::ctr_type ctr{{7, 0, 0, 0}};
        r123::Philox4x64::key_type key{{42, 0}};
        auto got_f = r123ext::u01::generate<float>(gen, ctr, key);
        auto ref_f = r123::u01all<float>(gen(ctr, key));
        EXPECT_EQ(got_f, ref_f);
        for (float v : got_f) {
            EXPECT_GT(v, 0.0f);
            EXPECT_LE(v, 1.0f);
        }
        auto got_d = r123ext::u01::generate<double>(gen, ctr, key);
        auto ref_d = r123::u01all<double>(gen(ctr, key));
        EXPECT_EQ(got_d, ref_d);
        for (double v : got_d) {
            EXPECT_GT(v, 0.0);
            EXPECT_LE(v, 1.0);
        }
    }
}
