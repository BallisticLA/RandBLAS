Procedures for making a new RandBLAS release
============================================

A RandBLAS release has a numeric version tag such as `1.2.0`. Users who download the source archive for that tag should get the same package version as users who check out the tag with Git.

# How CMake determines the package version

When you configure RandBLAS, [CMake/rb_version.cmake](CMake/rb_version.cmake) runs `git describe` to derive the version from the Git history. A source archive contains no Git history, and a shallow clone may have no reachable release tag. When Git cannot supply a version, CMake uses a version number written directly into that file. This is the **fallback version**.

The [downstream-consumer workflow](.github/workflows/downstream-consumer.yml) in GitHub Actions tests whether a separate CMake project can use an installed copy of RandBLAS. Its Linux job, `linux-gcc-find-package`, builds and installs RandBLAS from a source archive. It then configures [a small example project](test/downstream/CMakeLists.txt) that asks `find_package` for the exact version specified by `EXPECT_RANDBLAS_VERSION` in the workflow. If the archive reports a different version, the job fails.

# Defining a new release

For a release numbered `X.Y.Z`, replace `X.Y.Z` below with the three numbers of the new version.

1. In [CMake/rb_version.cmake](CMake/rb_version.cmake), update the `set(tmp "X.Y.Z")` line inside `if(NOT tmp)`.
2. In [.github/workflows/downstream-consumer.yml](.github/workflows/downstream-consumer.yml), update `-DEXPECT_RANDBLAS_VERSION=X.Y.Z` in the Linux job.
3. Commit both changes together. Check that `linux-gcc-find-package` passes on the commit you plan to release.
4. Tag that commit `X.Y.Z`. Use the numeric tag without a leading `v`.

# Writing release notes

This is self-explanatory.

# Updating web docs

## Updating web doc sources

Appropriately adapt the release notes. Maybe just link to the GitHub releases for now.

## ReadTheDocs deployment

Change the default version of the web docs that people see.
Maybe have to hard-code the version for a given branch.

# Creating a new release on GitHub

This is self-explanatory.
