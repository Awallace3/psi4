// SPDX-License-Identifier: LGPL-3.0-only
#ifdef USING_cuEST
#include "cuESTDFLayout.h"

#include "psi4/libmints/basisset.h"
#include "psi4/libmints/molecule.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <tuple>

namespace psi::cuest_split {

/// Position along a curve that keeps neighbouring cells of space close to each other
static uint64_t morton_code(const Vector3& r, const Vector3& origin) {
    constexpr double CELL = 6.0;  // bohr
    constexpr int BITS = 21;
    uint64_t code = 0;
    for (int d = 0; d < 3; ++d) {
        const auto cell = std::min<uint64_t>((r[d] - origin[d]) / CELL, (1ULL << BITS) - 1);
        for (int bit = 0; bit < BITS; ++bit) code |= ((cell >> bit) & 1ULL) << (3 * bit + d);
    }
    return code;
}

std::vector<int> divide_atoms(const BasisSet& basis, const std::vector<double>& fractions) {
    const auto molecule = basis.molecule();
    const int natom = molecule->natom();
    std::vector<double> functions(natom);
    for (int p = 0; p < basis.nshell(); ++p) functions[basis.shell(p).ncenter()] += basis.shell(p).nfunction();
    std::vector<int> region(natom), atoms(natom);
    std::iota(atoms.begin(), atoms.end(), 0);

    // Cut the longest side of each part until every part is one region.
    struct Part {
        int first_atom, last_atom, first_region, last_region;
    };
    std::vector<Part> parts{{0, natom, 0, int(fractions.size())}};
    while (!parts.empty()) {
        const auto part = parts.back();
        parts.pop_back();
        const auto begin = atoms.begin() + part.first_atom, end = atoms.begin() + part.last_atom;
        if (part.last_region - part.first_region == 1) {
            for (auto a = begin; a != end; ++a) region[*a] = part.first_region;
            continue;
        }
        int axis = 0;
        double longest = -1.0, total = 0.0;
        for (int d = 0; d < 3 && begin != end; ++d) {
            const auto [low, high] = std::minmax_element(
                begin, end, [&](int a, int b) { return molecule->xyz(a)[d] < molecule->xyz(b)[d]; });
            const double length = molecule->xyz(*high)[d] - molecule->xyz(*low)[d];
            // Rounding must not decide between equal sides.
            if (length > longest + 1.0e-6) {
                longest = length;
                axis = d;
            }
        }
        std::stable_sort(begin, end, [&](int a, int b) { return molecule->xyz(a)[axis] < molecule->xyz(b)[axis]; });
        for (auto a = begin; a != end; ++a) total += functions[*a];
        const int middle = (part.first_region + part.last_region + 1) / 2;
        const auto sum = [&](int from, int to) {
            return std::accumulate(fractions.begin() + from, fractions.begin() + to, 0.0);
        };
        const double share = total * sum(part.first_region, middle) / sum(part.first_region, part.last_region);
        int cut = part.first_atom;
        for (double held = 0.0; cut < part.last_atom && held + 0.5 * functions[atoms[cut]] < share; ++cut)
            held += functions[atoms[cut]];
        parts.push_back({part.first_atom, cut, part.first_region, middle});
        parts.push_back({cut, part.last_atom, middle, part.last_region});
    }
    return region;
}

ScreenedLayout make_screened_layout(const BasisSet& basis, const ShellMask& significant,
                                    const std::vector<int>& atom_region, double padding) {
    constexpr int MAX_ROWS = 96;
    const int nshell = basis.nshell();
    const auto molecule = basis.molecule();
    Vector3 origin = molecule->xyz(0);
    for (int a = 1; a < molecule->natom(); ++a)
        for (int d = 0; d < 3; ++d) origin[d] = std::min(origin[d], molecule->xyz(a)[d]);

    // Shells share partners if they have a similar extent and are close in space.
    std::vector<std::tuple<int, int, uint64_t, int>> key(nshell);
    for (int p = 0; p < nshell; ++p) {
        const auto& shell = basis.shell(p);
        double diffuse = shell.exp(0);
        for (int i = 1; i < shell.nprimitive(); ++i) diffuse = std::min(diffuse, shell.exp(i));
        key[p] = {atom_region[shell.ncenter()], int(std::lround(std::log2(diffuse))),
                  morton_code(molecule->xyz(shell.ncenter()), origin), p};
    }
    std::vector<int> order(nshell);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int p, int q) { return key[p] < key[q]; });

    ScreenedLayout layout;
    layout.nbf = basis.nbf();
    layout.regions = *std::max_element(atom_region.begin(), atom_region.end()) + 1;
    std::vector<int> width(nshell), start(nshell);
    for (int i = 0; i < nshell; ++i) {
        const auto& shell = basis.shell(order[i]);
        width[i] = shell.nfunction();
        start[i] = layout.ao.size();
        for (int f = 0; f < width[i]; ++f) {
            layout.ao.push_back(shell.function_index() + f);
            layout.shell.push_back(order[i]);
            layout.region.push_back(atom_region[shell.ncenter()]);
        }
    }
    const auto keeps = [&](int i, int j) { return significant[size_t(order[i]) * nshell + order[j]] != 0; };

    std::vector<char> shared(nshell), merged(nshell);
    const auto merge = [&](int i, size_t& exact) {
        int columns = 0, own = 0;
        for (int j = 0; j < nshell; ++j) {
            const bool keep = keeps(i, j);
            merged[j] = shared[j] || keep;
            columns += merged[j] ? width[j] : 0;
            own += keep ? width[j] : 0;
        }
        exact += size_t(own) * width[i];
        return columns;
    };
    for (int i = 0; i < nshell;) {
        std::fill(shared.begin(), shared.end(), 0);
        size_t exact = 0;
        int columns = merge(i, exact), rows = width[i], next = i + 1;
        shared.swap(merged);
        for (; next < nshell && rows + width[next] <= MAX_ROWS; ++next) {
            if (layout.region[start[next]] != layout.region[start[i]]) break;
            size_t needed = exact;
            const int wider = merge(next, needed);
            if (double(wider) * (rows + width[next]) > (1.0 + padding) * needed) break;
            shared.swap(merged);
            exact = needed;
            columns = wider;
            rows += width[next];
        }
        ScreenedLayout::Group group{layout.region[start[i]], start[i], rows, columns, 0, layout.partners.size(),
                                    layout.stored, layout.expanded};
        for (int j = 0; j < nshell; ++j) {
            if (!shared[j]) continue;
            for (int f = 0; f < width[j]; ++f) layout.partners.push_back(start[j] + f);
            if (j < next) group.lower += width[j];
        }
        layout.groups.push_back(group);
        layout.stored += size_t(group.rows) * group.lower;
        layout.expanded += size_t(group.rows) * group.columns;
        i = next;
    }
    return layout;
}

std::vector<IntegralTask> make_integral_tasks(const BasisSet& basis, const ShellMask& significant,
                                              const ScreenedLayout& layout, bool single) {
    // The partners are sorted, so those in one region follow each other.
    struct Cut {
        int region, other;
        IntegralTask::Block block;
    };
    std::vector<Cut> cuts;
    for (size_t g = 0; g < layout.groups.size(); ++g) {
        const auto& group = layout.groups[g];
        for (int c = 0, end; c < group.lower; c = end) {
            const auto region = [&](int column) { return layout.region[layout.partners[group.partners + column]]; };
            for (end = c + 1; end < group.lower && region(end) == region(c); ++end);
            cuts.push_back({group.region, region(c), {int(g), 0, group.rows, c, end - c}});
        }
    }
    std::map<std::pair<int, int>, std::vector<IntegralTask::Block>> members;
    std::vector<std::pair<int, int>> home(layout.regions, {-1, -1});
    for (const auto& cut : cuts) {
        if (cut.region == cut.other) continue;
        const std::pair<int, int> key{cut.region, single ? cut.other : 0};
        members[key].push_back(cut.block);
        for (int r : {cut.region, cut.other})
            if (home[r].first < 0 || key < home[r]) home[r] = key;
    }
    // Pairs within a region join a task that needs most of its shells anyway.
    for (const auto& cut : cuts) {
        if (cut.region != cut.other) continue;
        auto& key = home[cut.region];
        if (!single || key.first < 0) key = {cut.region, 0};
        members[key].push_back(cut.block);
    }
    std::vector<IntegralTask> tasks;
    for (auto& [key, blocks] : members) {
        auto& task = tasks.emplace_back();
        task.region = key.first;
        // Join the ranges of partners of a group that follow each other.
        std::sort(blocks.begin(), blocks.end(), [](const auto& a, const auto& b) {
            return std::tie(a.group, a.first_column) < std::tie(b.group, b.first_column);
        });
        for (const auto& block : blocks) {
            if (!task.blocks.empty()) {
                auto& last = task.blocks.back();
                if (last.group == block.group && last.first_column + last.columns == block.first_column) {
                    last.columns += block.columns;
                    continue;
                }
            }
            task.blocks.push_back(block);
        }
        std::vector<char> needed(basis.nshell());
        for (const auto& block : task.blocks) {
            const auto& group = layout.groups[block.group];
            for (int r = 0; r < group.rows; ++r) needed[layout.shell[group.first + r]] = 1;
            for (int c = 0; c < block.columns; ++c)
                needed[layout.shell[layout.partners[group.partners + block.first_column + c]]] = 1;
        }
        for (int p = 0; p < basis.nshell(); ++p)
            if (needed[p]) task.shells.push_back(p);
        size_t pairs = 0;
#pragma omp parallel for reduction(+ : pairs)
        for (size_t i = 0; i < task.shells.size(); ++i) {
            const char* row = &significant[size_t(task.shells[i]) * basis.nshell()];
            size_t columns = 0;
            for (int q : task.shells) columns += row[q] ? basis.shell(q).nfunction() : 0;
            pairs += columns * basis.shell(task.shells[i]).nfunction();
        }
        task.pairs = pairs;
    }
    return tasks;
}

size_t count_functions(const BasisSet& basis, const IntegralTask& task) {
    size_t functions = 0;
    for (int p : task.shells) functions += basis.shell(p).nfunction();
    return functions;
}

std::vector<CoefficientPair> make_coefficient_pairs(const BasisSet& basis, const ScreenedLayout& layout,
                                                    const IntegralTask& task, size_t limit) {
    // cuEST expands all integrals of the plan once for every pair. That takes as long as this many left vectors.
    constexpr double PAIR_COST = 100.0;
    const double functions = count_functions(basis, task);
    struct Row {
        const IntegralTask::Block* block;
        int row;
    };
    /// Rows from neighbouring atoms and the sorted functions that they need and touch
    struct Stack {
        std::vector<Row> rows;
        std::vector<int> requested, significant;
    };
    struct Set {
        std::vector<const Stack*> stacks;
        std::vector<char> requested, significant;
        size_t rows = 0, columns = 0;
    };
    const auto cover = [&](int height, std::vector<Stack>& stacks) {
        const int parts = (layout.nbf + height - 1) / height;
        const auto part = divide_atoms(basis, std::vector<double>(parts, 1.0));
        std::vector<std::vector<Row>> rows(parts);
        for (const auto& block : task.blocks)
            for (int r = 0; r < block.rows; ++r)
                rows[part[basis.shell(layout.shell[layout.groups[block.group].first + block.first_row + r]).ncenter()]]
                    .push_back({&block, r});
        std::vector<char> requested(layout.nbf), significant(layout.nbf);
        for (const auto& all : rows) {
            for (size_t first = 0, last = 0; first < all.size(); first = last) {
                std::fill(requested.begin(), requested.end(), 0);
                std::fill(significant.begin(), significant.end(), 0);
                size_t columns = 0;
                for (; last < all.size(); ++last) {
                    const auto& block = *all[last].block;
                    const auto& group = layout.groups[block.group];
                    const int* partners = &layout.partners[group.partners];
                    if (last == first || all[last - 1].block != all[last].block) {
                        size_t wider = columns;
                        for (int c = 0; c < block.columns; ++c) wider += !requested[partners[block.first_column + c]];
                        if (last > first && (last + 1 - first) * wider > limit) break;
                        for (int c = 0; c < block.columns; ++c) requested[partners[block.first_column + c]] = 1;
                        for (int c = 0; c < group.columns; ++c) significant[partners[c]] = 1;
                        columns = wider;
                    } else if ((last + 1 - first) * columns > limit) {
                        break;
                    }
                }
                Stack stack{{all.begin() + first, all.begin() + last}, {}, {}};
                for (int f = 0; f < layout.nbf; ++f) {
                    if (requested[f]) stack.requested.push_back(f);
                    if (significant[f]) stack.significant.push_back(f);
                }
                stacks.push_back(std::move(stack));
            }
        }
        // A set is as tall as its tallest stack, so stacks of similar height belong together.
        std::stable_sort(stacks.begin(), stacks.end(),
                         [](const auto& a, const auto& b) { return a.rows.size() > b.rows.size(); });
        std::vector<Set> sets;
        for (const auto& stack : stacks) {
            auto set = std::find_if(sets.begin(), sets.end(), [&](const Set& s) {
                const auto free = [](const std::vector<int>& list, const std::vector<char>& taken) {
                    return std::none_of(list.begin(), list.end(), [&](int f) { return taken[f]; });
                };
                return s.rows * (s.columns + stack.requested.size()) <= limit &&
                       free(stack.requested, s.significant) && free(stack.significant, s.requested);
            });
            if (set == sets.end()) {
                set = sets.insert(set, Set{{}, std::vector<char>(layout.nbf), std::vector<char>(layout.nbf)});
                set->rows = stack.rows.size();
            }
            set->stacks.push_back(&stack);
            set->columns += stack.requested.size();
            for (int f : stack.requested) set->requested[f] = 1;
            for (int f : stack.significant) set->significant[f] = 1;
        }
        return sets;
    };
    double best = std::numeric_limits<double>::infinity();
    std::vector<Stack> stacks;
    std::vector<Set> sets;
    for (const int height : {24, 48, 96, 192, 384}) {
        std::vector<Stack> trial;
        auto covered = cover(height, trial);
        double cost = PAIR_COST * covered.size();
        for (const auto& set : covered) cost += set.rows * (1.0 + set.columns / functions);
        if (cost < best) {
            best = cost;
            stacks = std::move(trial);
            sets = std::move(covered);
        }
    }

    std::vector<CoefficientPair> pairs;
    std::vector<int> position(layout.nbf);
    for (const auto& set : sets) {
        auto& pair = pairs.emplace_back();
        pair.rows = set.rows;
        for (const auto* stack : set.stacks) {
            for (int f : stack->requested) {
                position[f] = pair.right.size();
                pair.right.push_back(f);
            }
        }
        for (const auto* stack : set.stacks) {
            for (size_t r = 0; r < stack->rows.size(); ++r) {
                const auto& block = *stack->rows[r].block;
                const auto& group = layout.groups[block.group];
                const int row = block.first_row + stack->rows[r].row;
                pair.left.emplace_back(r, group.first + row);
                const size_t stored = group.stored + size_t(row) * group.lower + block.first_column;
                if (!pair.runs.empty() && pair.runs.back().stored + pair.runs.back().count == stored)
                    pair.runs.back().count += block.columns;
                else
                    pair.runs.push_back({stored, pair.source.size(), size_t(block.columns)});
                const int* partners = &layout.partners[group.partners + block.first_column];
                for (int c = 0; c < block.columns; ++c)
                    pair.source.push_back(r * set.columns + position[partners[c]]);
            }
        }
    }
    return pairs;
}

}  // namespace psi::cuest_split
#endif
