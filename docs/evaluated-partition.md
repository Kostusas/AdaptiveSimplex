# Read-only evaluated partition

## Goal and concepts

Let downstream applications reuse retained vertex evaluations, including
adaptive previews, without changing integration state or doing more evaluation.
The active mesh controls refinement. The refinement tree also retains preview
children, which need not be active or evaluated. The vertex cache records which
vertices have values. These are three distinct concepts.

`core::evaluated_partition(geometry, cache)` returns the finest covering in the
existing descendant trees of the active simplices for which every cell vertex
has a cached value. Each result contains a simplex ID and its active ancestor
ID. IDs refer to the supplied geometry and remain stable as it grows. Values,
coordinates, and volumes stay in their existing owners; this operation only
selects cells. Exporters must enumerate the complete cache separately, including
points not used by the selected partition.

## Algorithm and assumptions

Assume the active simplices cover the domain exactly once and stored children
are the two bisection children constructed by Geometry. For each active simplex,
recursively select complete child coverings. If either branch is unavailable,
discard its tentative descendants and select the parent if all its vertices are
cached. If no evaluated covering exists, throw rather than evaluate or return a
partial domain. This includes exporting a newly constructed, unevaluated mesh.

Bisection preserves all parent vertices across the children. Thus a missing
parent vertex also rules out a complete descendant covering and permits an early
return. Complete siblings may have different depths. Replacing a cell with its
complete children preserves coverage and volume; emitting only the selected
frontier prevents parent/child overlap. The algorithm uses no dimension-specific
cases, runs in linear time in visited tree nodes times vertices per cell, and
uses a result vector plus recursion stack. It reads only const geometry and
cache access, never calls `preview_active`, and never requests values.

## Verification

Tests cover dimensions 1 through 4, preview depth zero and multiple levels,
mixed depths, incomplete children with retained extra cache points, and absent
coverings. Tree-frontier checks establish coverage and non-overlap independently
of volume sums. The unit hypercube has exact volume one; the numerical check
uses absolute tolerance 1e-12 to allow summation rounding in these small tests.
Repeated selection must leave geometry, cache, and subsequent refinement intact.

FermiSimplex owns spectral array export and Python snapshot lifetime. Its tests
also check zero Hamiltonian calls, eigensystem reuse, and downstream deduplication.
Temporary charge-error workspaces are outside this contract.

The recorded worst unit-volume error over dimensions 1 through 4 is 1.45e-15,
well below the 1e-12 test tolerance.
