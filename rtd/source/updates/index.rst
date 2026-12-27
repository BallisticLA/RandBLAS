
  .. |ttt| mathmacro:: \texttt

Changes to RandBLAS
===================

This page reviews changes made to RandBLAS in reverse chronological order.
We have a tentative policy of providing bugfix support for any release of 
RandBLAS upon request, no matter how old. With any luck, this project will grow enough
that we'll have to change this policy.

RandBLAS follows `Semantic Versioning <https://semver.org>`_. Any function documented
on this website is part of the public API. There are many functions which are not
part of our public API, but could be added to it if there is user interest. 

RandBLAS 1.2
------------

**Sampling and reproducibility**

You can now sample a rectangular window of a sparse sketching operator without first materializing the whole operator. Given the same distribution and seed, the entries agree with the corresponding entries of the full sample. RandBLAS can also generate sparse operators in parallel. Changing the OpenMP thread count leaves the sample and returned RNG state unchanged.

To reproduce experiments, record the RandBLAS version along with the seed. Changes to sparse index generation and weighted sampling mean that a seed from 1.1 can give different results in 1.2.

* ``sample_indices_iid`` now draws directly from :math:`(0,1]`. A draw of one could previously return the out-of-bounds index 2 for single-precision weights of 1 and 40. ``weights_to_cdf`` now ends at exactly one. If you supply your own CDF, make sure it is nondecreasing, starts at a nonnegative value and ends at exactly one.
* ``weights_to_cdf`` uses compensated sums for the total and each prefix. With :math:`2^{25}` single-precision unit weights the midpoint is now 0.5. Individual increments can still disappear when the normalized CDF is rounded to single precision. Use double precision when you need to distinguish closely spaced thresholds.
* ``sample_indices_iid_uniform`` checks that the output type can represent every possible index. A signed 32-bit index suffices for :math:`2^{31}` choices, since the first index is zero.

**Matrix products**

When you store only one triangle of a symmetric matrix, pass ``blas::Uplo::Upper`` or ``blas::Uplo::Lower`` to ``sketch_symmetric``. The other triangle is never read. The overloads for fully stored matrices remain available. For symmetric sparse data, see ``spsymm``.

The new ``spgemm`` computes a dense result from two sparse operands. It requires Intel oneMKL, as does sketching sparse data with a sparse operator. You can still sketch sparse data with a dense operator without MKL.

**Installation**

The repository includes installers for Linux and macOS (``installers/install.sh``) and Windows (``installers/install.ps1``). They use the BallisticLA forks of BLAS++ and, where needed, LAPACK++. See `INSTALL.md <https://github.com/BallisticLA/RandBLAS/blob/main/INSTALL.md>`_ for backend choices and manual installation.

**Deprecation**

``fill_sparse_unpacked_nosub`` remains available through the 1.x series. To migrate a full-operator call, pass the dimensions of the distribution and two zero offsets to ``fill_sparse_unpacked``.

.. code-block:: cpp

    auto next = RandBLAS::fill_sparse_unpacked(
        D, D.n_rows, D.n_cols, 0, 0, nnz, vals, rows, cols, seed_state
    );

RandBLAS 1.1
------------
*Original release date: November 2, 2025. Release manager: Riley Murray.*

This is RandBLAS' first new feature release. Functionality for working with
sparse data matrices been significantly expanded.

Overview of changes
~~~~~~~~~~~~~~~~~~~

**Sparse matrix kernels**

The most important new addition is 
sparse triangular solves for CSC and CSR matrices. These kernels are dispatched from :cpp:any:`RandBLAS::sparse_data::trsm`.
Having sparse triangular solves in RandBLAS dramatically expands the algorithms that RandLAPACK can
implement using only LAPACK and RandBLAS as dependencies.

We resolved some inefficiencies in sparse matrix multplication kernels with
COOMatrix objects. Performance should be significantly improved when left-sketching
row-major data (or right-sketching column-major data) with a SparseSkOp.

**Instance methods for all SparseMatrix types**

We added several instance methods functions for manipulating sparse matrices.
Implementations of these methods are deferred to free functions in
RandBLAS/sparse_data/base.hh.

For an object :math:`\ttt{M}` whose type conforms to RandBLAS' :cpp:any:`SparseMatrix concept<RandBLAS::sparse_data::SparseMatrix>` ...

 * :math:`\ttt{M.reserve(nnz)}`
   allocates internal storage for :math:`\ttt{M}` to hold :math:`\ttt{nnz}` structural nonzeros.
 * :math:`\ttt{M.deepcopy()}`  
   returns a memory-owning deep copy of :math:`\ttt{M}.`
 * :math:`\ttt{M.transpose()}``  
   returns a const view of :math:`\ttt{M}`'s transpose, possibly 
   of a type different from that of :math:`\ttt{M}` (CSR↔CSC, COO↔COO).

RandBLAS' SparseMatrix objects DO NOT have C++ copy constructors, but they DO have
C++ move constructors. The lack of a copy constructor means they must be passed by
reference:

  .. code:: c++

    template <SparseMatrix SpMat>
    int64_t get_n_rows_broken(SpMat M) { return M.n_rows; } // compiler error!

    template <SparseMatrix SpMat>
    int64_t get_n_rows_works(SpMat &M) { return M.n_rows; } // works

The presence of a move constructor means you can return SparseMatrix objects
from functions. For example, here's a function that accepts a const matrix
(passed by reference) and returns a memory-owning version of that matrix
where all nonzeros have been replaced by 1:

  .. code:: c++

    template <SparseMatrix SpMat>
    SpMat with_nonzeros_as_ones(const SpMat &M) {
      auto M_out = M.deepcopy()
      std::fill(M_out.vals, M_out.vals + M_out.nnz, 1);
      return M_out;
    }


**Instance methods for specific SparseMatrix types**

:cpp:any:`COOMatrix::symperm_inplace <RandBLAS::sparse_data::COOMatrix::symperm_inplace>`
applies a permutation to the rows and columns of a square COOMatrix.
This is useful when writing programs that compute a reordering with a third-party library
(e.g., approximate minimum degree ordering from SuiteSparse) while using RandBLAS
datastructures and sparse matrix kernels for all other computations.

Sparse matrix types have instance methods to construct equivalent
matrices in different representations. Objects returned from
these functions own their attached memory.

  * Use :cpp:any:`COOMatrix::as_owning_csr<RandBLAS::sparse_data::COOMatrix::as_owning_csr>`
    or :cpp:any:`COOMatrix::as_owning_csc<RandBLAS::sparse_data::COOMatrix::as_owning_csc>`
    to get a compressed sparse matrix from a COOMatrix.
  
  * Use
    :cpp:any:`CSCMatrix::as_owning_coo <RandBLAS::sparse_data::CSCMatrix::as_owning_coo>`
    or :cpp:any:`CSRMatrix::as_owning_coo <RandBLAS::sparse_data::CSRMatrix::as_owning_coo>`
    to get a COOMatrix from a compressed sparse matrix.

One compressed format can be converted to another by chaining two conversion
calls. For example,

  .. code:: c++

    template <typename T, SignedInteger sint_t>
    auto csc_as_csr( const CSCMatrix<T,sint_t> &M_csc ) {
        return M_csc.as_owning_coo().as_owning_csr();
    }

constructs a memory-owning CSR representation of a CSCMatrix.


**Sampling from sketching distributions**

Sketching operators can be constructed with
:cpp:any:`DenseSkOp::sample <RandBLAS::DenseSkOp::sample>` and
:cpp:any:`SparseSkOp::sample <RandBLAS::SparsekOp::sample>`.
This makes it possible to sample from a templated
:cpp:any:`SketchingDistribution <RandBLAS::SketchingDistribution>` variable
:math:`\ttt{D}` with code like

  .. code:: c++
     
     RNGState seed_state(8675309);
     auto S = D.sample<double>(seed_state); 

In RandBLAS 1.0 it was necessary to construct a sketching operator by calling
a DenseSkOp or SparseSkOp constructor.



Contributors and Acknowledgements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Parth Nobel (`PR 126 <https://github.com/BallisticLA/RandBLAS/pull/126>`_) was supported in part by the NSF
Graduate Research Fellowship Program under Grant No. DGE-1656518.

Contributions by Tanya Tafolla (`PR 133 <https://github.com/BallisticLA/RandBLAS/pull/133>`_) were made at UCLA's Institute for
Pure and Applied Mathematics, with support from NSF Grant No. DMS-1925919.

Contributions from Riley Murray (PRs `124 <https://github.com/BallisticLA/RandBLAS/pull/124>`_,
`127 <https://github.com/BallisticLA/RandBLAS/pull/127>`_, and `137 <https://github.com/BallisticLA/RandBLAS/pull/137>`_) were made at 
Sandia National Laboratories, with support from the US Army Engineer
Research and Development Center.


RandBLAS 1.0
------------
*Original release date: September 12, 2024. Release manager: Riley Murray.*

Today marks RandBLAS' second-ever release, its first *stable* release,
and its first release featuring the contributions of someone who showed
up entirely out of the blue (shoutout to Rylie Weaver)!

Overview of changes
~~~~~~~~~~~~~~~~~~~

**New features for core functionality**

The semantics of :cpp:any:`RandBLAS::SparseDist::major_axis` have changed in RandBLAS 1.0.
As a result of this change, SparseSkOps can represent 
LESS-Uniform operators and operators for plain row or column sampling with replacement.
(This is in addition to hashing-style operators like CountSketch, which we've supported since version 0.2.)

We have four new functions for sampling from index sets.

  * :cpp:any:`RandBLAS::weights_to_cdf`
  * :cpp:any:`RandBLAS::sample_indices_iid`
  * :cpp:any:`RandBLAS::sample_indices_iid_uniform`
  * :cpp:any:`RandBLAS::repeated_fisher_yates`

We have two new functions for getting low-level data for a sketching operator's explicit representation:
:cpp:any:`RandBLAS::fill_dense_unpacked` and :cpp:any:`RandBLAS::fill_sparse_unpacked_nosub`. 
These are useful if you want to incorporate RandBLAS' sketching functionality into other frameworks,
like Kokkos, cuBLAS, or MKL.

Finally, there's :cpp:any:`RandBLAS::sketch_symmetric`, overloaded for sketching from the left or right.

**Quality-of-life improvements**

 * We've significantly expanded the tutorial part of our web docs. It now has details on updating sketches and 
   some advice on choosing parameters for sketching distributions.
 * :cpp:any:`RandBLAS::Error` is now in the public API.
 * :cpp:any:`RandBLAS::print_buff_to_stream` is for writing MATLAB-style or NumPy-style string representations of matrices to a provided stream, like std::cout.
 * We settled on a unified memory-management / memory-ownership policy. There's no difference between DenseSkOp, SparseSkOp, or any of the sparse matrix types. The abstract policy is described in our web documentation. The consequences of the policy for each of the aforementioned types is documented in source code and on our website. 
 * We added a few utility functions for working with dense matrices: symmetrize, overwrite_triangle, and transpose_square.

**Significantly revised APIs for sketching distributions and operators**

 * Added new :cpp:any:`RandBLAS::SketchingDistribution` and :cpp:any:`RandBLAS::SketchingOperator` C++20 concepts.
 * API revisions to DenseDist/DenseSkOp and SparseDist/SparseSkOp were mostly about taking quantities which we would compute from an object's const members with free-functions,
   and instead making those quantities const members themselves. Good examples of this are :cpp:any:`RandBLAS::DenseDist::isometry_scale`
   and :cpp:any:`RandBLAS::SparseDist::isometry_scale`, whose meanings are explained in the SketchingDistribution docs.
 * :cpp:any:`RandBLAS::DenseSkOp::next_state` and :cpp:any:`RandBLAS::SparseSkOp::next_state` are computed at construction time,
   without actually performing any random sampling. This means that one can define a sequence of independent sketching without
   changing an RNGState's "key" and without realizing any of them explicitly.	

**New statistical tests**

 * Kolmogorov–Smirnov tests for distributional correctness of sample_indices_iid, sample_indices_iid_uniform, repeated_fisher_yates, and the scalar distributions that can be used with DenseSkOp (standard-normal and uniform over [-1,1]).
 * Tests for subspace embedding properties of DenseSkOp. A forthcoming paper will describe how these tests cover a wide range of relevant parameter values at very mild computational cost.
 * We've incorporated select tests from Random123 into our testing framework.


Contributors
~~~~~~~~~~~~

I'd like to start by acknowledging the contributions of `Parth Nobel <https://ptnobel.github.io/>`_ to RandBLAS' development.
Parth and I have worked on-and-off on several projects involving RandNLA algorithms.
None of these projects has been published yet, but they've had a significant role in uncovering
bugs and setting development priorities for RandBLAS. (As a recent example in the latter category,
I probably wouldn't have added the "sample_indices_iid" function were it not for its relevance to
one of our projects.) This led me to be quite surprised when I noticed that Parth technically hasn't
made a commit to the RandBLAS repository! Let this statement set the record straight: Parth has
made very real contributions to RandBLAS, even if the commit history doesn't currently reflect that.

Rylie Weaver, the aforementioned out-of-the-blue contributor, helped write our Kolmogorov–Smirnov tests for repeated Fisher–Yates. 

I wrote a lot of code (as one might imagine).

Funding acknowledgements
~~~~~~~~~~~~~~~~~~~~~~~~

This work was wholly supported by LDRD funding from Sandia National Laboratories.

Sandia National Laboratories is a multi-mission laboratory managed and operated by
National Technology and Engineering Solutions of Sandia, LLC., a wholly owned subsidiary
of Honeywell International, Inc., for the U.S. Department of Energy’s National Nuclear
Security Administration under contract DE-NA-0003525.

.. _v10x_patches:

Patch releases in series 1.0.x
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Version 1.0.1 (September 29, 2024). This patches bugs in values of RNGStates
returned from functions for sampling from index sets. See GitHub for more details.


RandBLAS 0.2
------------

*Released June 5, 2024.*

Today marks the first formal release of RandBLAS. We've been working on it for over three years, so 
we couldn't possibly describe all of its capabilities in just this changelog. Instead, we'll repurpose some
text that's featured prominently in our documentation at the time of this release.

A quote from the README, describing the aims of this project:

    RandBLAS supports high-level randomized linear algebra algorithms (like randomized low-rank SVD) that might be implemented in other libraries.
    Our goal is for RandBLAS to become a standard like the BLAS, in that hardware vendors might release their own optimized implementations of algorithms which confirm to the RandBLAS API.

A quote from the website, describing our current capabilities:

    RandBLAS is efficient, flexible, and reliable.
    It uses CPU-based OpenMP acceleration to apply its sketching operators to dense or sparse data matrices stored in main memory.
    All sketches produced by RandBLAS are dense.
    As such, dense data matrices can be sketched with dense or sparse operators, while sparse data matrices can only be sketched with dense operators.
    RandBLAS can be used in distributed environments through its ability to (reproducibly) compute products with *submatrices* of sketching operators.

There's a *ton* of documentation besides those snippets. In fact, we have three separate categories of documentation!

 1. Traditional source code comments.
 2. Web documentation (i.e., this entire website)
 3. Developer notes; `one <https://github.com/BallisticLA/RandBLAS/blob/a66751ced6a0b44667e21bc4cb6fe59b5785c7fb/RandBLAS/DevNotes.md>`_ for RandBLAS as a whole,
    `another <https://github.com/BallisticLA/RandBLAS/blob/a66751ced6a0b44667e21bc4cb6fe59b5785c7fb/RandBLAS/sparse_data/DevNotes.md>`_ for our sparse matrix functionality,
    and `a third <https://github.com/BallisticLA/RandBLAS/blob/a66751ced6a0b44667e21bc4cb6fe59b5785c7fb/rtd/DevNotes.md>`_ for this website.

Contributors and Acknowledgements
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Since this is our first release, many acknowledgements in order.
We'll start with contributors to the RandBLAS codebase as indicated by the 
repository commit history.

    Riley Murray, Burlen Loring, Kaiwen He, Maksim Melnichenko, Tianyu Liang, and Vivek Bharadwaj.

In addition to code contributors, we had the benefit of supervision and input
from the following established principal investigators

    James Demmel, Michael Mahoney, Jack Dongarra, Piotr Luszczek, Mark Gates, and Julien Langou.

We would also like to thank Weslley da Silva Pereira, who gave valuable feedback at
the earliest stages of this project, and all of the individuals who gave feedback on 
our `RandNLA monograph <https://arxiv.org/abs/2302.11474>`_. 

The work that lead to this release of RandBLAS was funded by the
U.S. National Science Foundation and the U.S. Department of Energy, and was
conducted at the International Computer Science Institute,
the University of California at Berkeley, the University of Tennessee at Knoxville, 
Lawrence Berkeley National Laboratory, and Sandia National Laboratories. 

What happened to RandBLAS 0.1?
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
We tagged a commit on the RandBLAS repository with version 0.1.0 almost two years ago.
However, we hadn't maintained version numbers or a dedicated changelog since then. RandBLAS 0.2.0 is
our *first* formal release. We opted not to release under version 0.1.0 since that could
ambiguously refer to anything from the now-very-old 0.1.0 tag up to the present.
