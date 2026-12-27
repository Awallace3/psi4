// SPDX-License-Identifier: LGPL-3.0-only
#pragma once

#ifdef USING_cuEST
#include <cstddef>
#include <vector>

namespace psi {
class BasisSet;

namespace cuest_split {

/// Symmetric nshell x nshell mask of the orbital shell pairs that contribute
using ShellMask = std::vector<char>;

/// Storage order of a three-index tensor B[Q, mu, nu] that leaves out insignificant orbital pairs.
///
/// Neighbouring shells of similar extent form groups of consecutive rows. All rows of a group share one list of
/// partner functions, so a group is a dense block [rows, columns] for every Q. Rows and partners are numbered in the
/// sorted order. ``ao`` returns the original function. The groups of one region of space follow each other.
///
/// Only the first ``lower`` columns are stored. They hold the partners that do not come after the group. The other
/// columns repeat elements of later groups and exist only while a few rows of Q are expanded for a contraction.
struct ScreenedLayout {
    struct Group {
        int region;
        int first, rows;       ///< range of sorted functions
        int columns;           ///< number of partners, in ascending order
        int lower;             ///< number of partners below first + rows
        size_t partners;       ///< where the partners start in the list of all groups
        size_t stored;         ///< stored doubles per Q that precede this group
        size_t expanded;       ///< doubles per Q that precede this group with all columns
    };
    int nbf = 0, regions = 0;
    std::vector<int> ao;
    std::vector<int> shell;    ///< original shell of each sorted function
    std::vector<int> region;   ///< region of each sorted function
    std::vector<int> partners;
    std::vector<Group> groups;
    /// Doubles per Q in total, stored and with all columns
    size_t stored = 0, expanded = 0;
};

/// Divide the atoms into compact regions that hold the given fractions of the basis functions.
std::vector<int> divide_atoms(const BasisSet& basis, const std::vector<double>& fractions);

/// Group the shells of a basis. Merging shells may add up to the fraction ``padding`` of elements that the mask does
/// not need.
ScreenedLayout make_screened_layout(const BasisSet& basis, const ShellMask& significant,
                                    const std::vector<int>& atom_region, double padding);

/// Part of the stored tensor that one integral plan can deliver. The plan needs only some of the shells.
struct IntegralTask {
    /// Rows of one group and a range of their partners
    struct Block {
        int group, first_row, rows, first_column, columns;
    };
    int region;                ///< last region with groups in this task
    std::vector<int> shells;
    std::vector<Block> blocks;
    size_t pairs;              ///< significant ordered pairs of functions among the shells
};

/// Divide the stored tensor into tasks, ordered by region. A task holds one region with either all
/// earlier regions or a single one of them.
std::vector<IntegralTask> make_integral_tasks(const BasisSet& basis, const ShellMask& significant,
                                              const ScreenedLayout& layout, bool single);

}  // namespace cuest_split
}  // namespace psi
#endif
