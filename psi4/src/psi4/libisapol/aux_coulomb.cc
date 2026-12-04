/* Psi4: Copyright (c) 2007-2026 The Psi4 Developers.
 * SPDX-License-Identifier: LGPL-3.0-only
 */
#include "aux_coulomb.h"
#include "harmonic_transform.h"
#include "parallel_work.h"
#include <exception>
#include "psi4/libmints/basisset.h"
#include "psi4/libmints/eri.h"
#include "psi4/libmints/gshell.h"
#include "psi4/libmints/integral.h"
#include "psi4/libmints/matrix.h"
#include "psi4/libmints/molecule.h"
#include "psi4/libmints/potential.h"
#include <libint2/cgshell_ordering.h>
#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
namespace psi { namespace isapol {
namespace {
void aux_int_require(bool ok, const char* message) {
    if (!ok) throw std::invalid_argument(message);
}
double aux_df(int n) { double v=1.; for (;n>0;n-=2) v*=n; return v; }
double aux_factor(int l, const std::array<int,3>& p) {
    return std::sqrt(aux_df(2*l-1)/(aux_df(2*p[0]-1)*aux_df(2*p[1]-1)*aux_df(2*p[2]-1)));
}
}
IsaAuxCoulomb::NativeBasis IsaAuxCoulomb::native_basis(const IsaExplicitBasis& explicit_basis) {
    const int ncentre=explicit_basis.ncentre();
    auto molecule=std::make_shared<Molecule>();
    molecule->set_units(Molecule::Bohr);
    // add_atom refuses centres closer than 0.05 bohr, but distinct explicit
    // centres may coincide: add them apart, then assign the bohr coordinates.
    Matrix geometry(ncentre,3);
    for (int c=0;c<ncentre;++c) {
        molecule->add_atom(0.,10.*c,0.,0.,"GH",0.,0.,"GH"+std::to_string(c+1));
        for (int axis=0;axis<3;++axis) geometry.set(c,axis,explicit_basis.centres_[c][axis]);
    }
    molecule->set_geometry(geometry);
    molecule->set_basis_all_atoms("ISAPOL-EXPLICIT","ISAPOL");
    std::map<std::string,std::map<std::string,std::vector<ShellInfo>>> shells,ecp;
    auto& by_centre=shells["ISAPOL-EXPLICIT"];
    for (int c=0;c<ncentre;++c) by_centre["GH"+std::to_string(c+1)];
    std::vector<std::vector<int>> members(ncentre);
    for (size_t s=0;s<explicit_basis.shells_.size();++s) {
        const auto& shell=explicit_basis.shells_[s];
        members[shell.centre].push_back(static_cast<int>(s));
        // Unnormalized only populates every construction array; its normalized
        // copies are replaced by the stored coefficients below.
        by_centre["GH"+std::to_string(shell.centre+1)].emplace_back(
            shell.l,shell.coefficients,shell.exponents,Cartesian,Unnormalized);
    }
    NativeBasis result{std::make_shared<BasisSet>("ISAPOL",molecule,shells,ecp),
                       std::vector<int>(explicit_basis.shells_.size())};
    result.basis->use_original_coefficients_as_effective();
    int next=0;
    for (const auto& centre:members) for (int s:centre) result.shells[s]=next++;
    return result;
}
IsaAuxCoulomb::IsaAuxCoulomb(const IsaExplicitBasis& auxiliary) : basis_(auxiliary) {
    aux_int_require(basis_.role_==IsaBasisRole::MolecularAux,"Coulomb provider requires molecular AUX role");
    aux_int_require(basis_.representation_==IsaBasisRepresentation::Cartesian ||
                    basis_.representation_==IsaBasisRepresentation::Spherical,
                    "Coulomb provider requires a Cartesian GAMINT or spherical DALTON AUX");
}
std::vector<double> IsaAuxCoulomb::charges() const {
    const bool pure=basis_.representation_==IsaBasisRepresentation::Spherical;
    std::vector<double> q;
    const double pi=std::acos(-1.);
    for (const auto& shell:basis_.shells_) {
        const auto& powers=IsaExplicitBasis::cartesian_powers(shell.l);
        // Raw monomial integrals first, in Libint standard indexing, so a spherical
        // row is the same combination the grid evaluation uses. A harmonic row of
        // l>0 cancels to roundoff rather than to an imposed zero; that residue is
        // the integral this basis actually has and is never clipped.
        std::vector<double> raw(pure ? powers.size() : 0,0.);
        for (size_t k=0;k<powers.size();++k) {
            const auto& power=powers[k];
            double value=0.;
            if (!(power[0]%2 || power[1]%2 || power[2]%2)) {
                for (size_t p=0;p<shell.exponents.size();++p) {
                    const double a=shell.exponents[p];
                    double moment=std::pow(pi/a,1.5);
                    for (int axis=0;axis<3;++axis)
                        moment*=aux_df(power[axis]-1)/std::pow(2*a,power[axis]/2);
                    value+=shell.coefficients[p]*moment;
                }
                if (!pure) value*=aux_factor(shell.l,power);
            }
            aux_int_require(std::isfinite(value),"Nonfinite AUX charge integral");
            if (pure) raw[libint2::INT_CARTINDEX(shell.l,power[0],power[1])]=value;
            else q.push_back(value);
        }
        if (!pure) continue;
        for (const auto& row:isa_dalton_transform(shell.l)) {
            double value=0.;
            for (const auto& e:row) value+=e.second*raw[e.first];
            aux_int_require(std::isfinite(value),"Nonfinite AUX charge integral");
            q.push_back(value);
        }
    }
    return q;
}
const IsaAuxCoulomb::NativeBasis& IsaAuxCoulomb::aux_native() const {
    if (!cached_aux_.basis) cached_aux_ = native_basis(basis_);
    return cached_aux_;
}
const IsaAuxCoulomb::NativeBasis& IsaAuxCoulomb::orbital_native(const IsaExplicitBasis& orbital) const {
    if (!cached_orbital_.basis || cached_orbital_id_ != orbital.id()) {
        cached_orbital_ = native_basis(orbital);
        cached_orbital_id_ = orbital.id();
        cached_orb_factory_.reset();
        cached_orb_eris_.clear();
    }
    return cached_orbital_;
}
IntegralFactory& IsaAuxCoulomb::aux_factory() const {
    if (!cached_aux_factory_) {
        const auto& aux = aux_native();
        const auto zero = BasisSet::zero_ao_basis_set();
        cached_aux_factory_ = std::make_shared<IntegralFactory>(aux.basis, zero, aux.basis, zero);
    }
    return *cached_aux_factory_;
}
const std::vector<std::shared_ptr<OneBodyAOInt>>& IsaAuxCoulomb::aux_potentials(int threads) const {
    auto& factory = aux_factory();
    while (static_cast<int>(cached_potentials_.size()) < threads) {
        cached_potentials_.push_back(factory.ao_potential());
    }
    return cached_potentials_;
}
const std::vector<std::shared_ptr<Libint2ERI>>& IsaAuxCoulomb::orbital_eris(const IsaExplicitBasis& orbital,
                                                                            int threads) const {
    const auto& aux = aux_native();
    const auto& main = orbital_native(orbital);
    if (!cached_orb_factory_) {
        cached_orb_factory_ = std::make_shared<IntegralFactory>(aux.basis, BasisSet::zero_ao_basis_set(),
                                                                main.basis, main.basis);
    }
    while (static_cast<int>(cached_orb_eris_.size()) < threads) {
        cached_orb_eris_.push_back(std::make_shared<Libint2ERI>(cached_orb_factory_.get(), 0., 0, false, false, false));
    }
    return cached_orb_eris_;
}
std::shared_ptr<Matrix> IsaAuxCoulomb::metric() const {
    const bool pure=basis_.representation_==IsaBasisRepresentation::Spherical;
    std::vector<int> offsets;
    std::array<IsaHarmonicTransform, 5> l_transforms;
    std::array<std::vector<std::pair<int,double>>, 5> l_cart;
    for (int l=0;l<=4;++l) {
        if (pure) l_transforms[l] = isa_dalton_transform(l);
        else {
            const auto& p = IsaExplicitBasis::cartesian_powers(l);
            for (const auto& pw : p)
                l_cart[l].emplace_back(libint2::INT_CARTINDEX(l,pw[0],pw[1]), aux_factor(l,pw));
        }
    }
    int offset=0;
    for (const auto& s:basis_.shells_) {
        offsets.push_back(offset);
        offset+=IsaExplicitBasis::shell_size(s.l,basis_.representation_);
    }
    // Direct unscreened Libint2ERI, independent of INTEGRAL_PACKAGE and SCREENING:
    // compute_shell runs the zero-precision engine with no precomputed shell pairs
    // and no sieve. Standard Cartesian components.
    const auto& aux=aux_native();
    auto& factory=aux_factory();
    const size_t ns=basis_.shells_.size();
    std::vector<std::pair<size_t,size_t>> pairs;
    pairs.reserve(ns*(ns+1)/2);
    for (size_t a=0;a<ns;++a) for (size_t b=0;b<=a;++b) pairs.emplace_back(a,b);
    auto result=std::make_shared<Matrix>("Native explicit AUX Coulomb metric",offset,offset);
    double** out=result->pointer();
    int threads=1;
#ifdef _OPENMP
    if (pairs.size()>=16 && !omp_in_parallel())
        threads=static_cast<int>(std::min(pairs.size(),static_cast<size_t>(std::max(1, Process::environment.get_n_threads()))));
#endif
    std::vector<std::unique_ptr<Libint2ERI>> eris;
    eris.reserve(threads);
    for (int t=0;t<threads;++t) eris.push_back(std::make_unique<Libint2ERI>(&factory,0.,0,false,false,false));
    std::vector<std::exception_ptr> errors(threads);
    std::vector<size_t> failed(threads, pairs.size());
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) if (threads > 1)
#endif
    {
        int tid=0;
#ifdef _OPENMP
        tid=omp_get_thread_num();
#endif
        Libint2ERI& eri=*eris[tid];
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 16)
#endif
        for (size_t idx=0;idx<pairs.size();++idx) {
            try {
                const size_t a=pairs[idx].first, b=pairs[idx].second;
                if (!eri.compute_shell(aux.shells[a],0,aux.shells[b],0)) continue;
                const double* block=eri.buffer();
                const int la=basis_.shells_[a].l, lb=basis_.shells_[b].l;
                const size_t nb_cart=(lb+1)*(lb+2)/2;
                if (pure) {
                    const auto& ta=l_transforms[la];
                    const auto& tb=l_transforms[lb];
                    for (size_t i=0;i<ta.size();++i) for (size_t j=0;j<tb.size();++j) {
                        if (a==b && j>i) continue;
                        double value=0.;
                        for (const auto& x:ta[i]) for (const auto& y:tb[j])
                            value+=x.second*y.second*block[x.first*nb_cart+y.first];
                        aux_int_require(std::isfinite(value),"Nonfinite AUX Coulomb integral");
                        out[offsets[a]+i][offsets[b]+j]=value;
                        out[offsets[b]+j][offsets[a]+i]=value;
                    }
                } else {
                    const auto& ca=l_cart[la];
                    const auto& cb=l_cart[lb];
                    for (size_t i=0;i<ca.size();++i) for (size_t j=0;j<cb.size();++j) {
                        if (a==b && j>i) continue;
                        const double value=block[ca[i].first*nb_cart+cb[j].first]*ca[i].second*cb[j].second;
                        aux_int_require(std::isfinite(value),"Nonfinite AUX Coulomb integral");
                        out[offsets[a]+i][offsets[b]+j]=value;
                        out[offsets[b]+j][offsets[a]+i]=value;
                    }
                }
            } catch (...) {
                if (idx < failed[tid]) { failed[tid]=idx; errors[tid]=std::current_exception(); }
            }
        }
    }
    const auto first=std::min_element(failed.begin(),failed.end());
    if (*first != pairs.size()) std::rethrow_exception(errors[first-failed.begin()]);
    return result;
}
std::shared_ptr<Matrix> IsaAuxCoulomb::point_potentials(const Matrix& points, size_t max_bytes) const {
    aux_int_require(points.nirrep()==1 && points.ncol()==3 && points.nrow()>0,
                    "AUX point potentials require nonempty npoint x 3 coordinates");
    const int npoint=points.nrow(), naux=basis_.nfunction();
    aux_int_require(npoint<=512, "AUX point potential resource limit (maximum 512 points)");
    aux_int_require(max_bytes>0 && static_cast<size_t>(naux)<=max_bytes/sizeof(double)/npoint,
                    "AUX point potential matrix byte resource limit");
    for (int p=0;p<npoint;++p) for (int axis=0;axis<3;++axis)
        aux_int_require(std::isfinite(points.get(p,axis)), "Nonfinite AUX potential point");
    const bool pure=basis_.representation_==IsaBasisRepresentation::Spherical;
    // A true unit shell makes a two-function nuclear integral a one-function
    // AUX potential. The nuclear operator includes a minus sign: use a negative
    // unit source to obtain the declared positive Coulomb kernel. Libint2 one-body
    // integrals ignore engine precision, so the native default adds no screening.
    const auto& aux=aux_native();
    std::array<IsaHarmonicTransform, 5> l_transforms;
    std::array<std::vector<std::pair<int,double>>, 5> l_cart;
    for (int l=0;l<=4;++l) {
        if (pure) l_transforms[l] = isa_dalton_transform(l);
        else {
            const auto& pw = IsaExplicitBasis::cartesian_powers(l);
            for (const auto& power : pw)
                l_cart[l].emplace_back(libint2::INT_CARTINDEX(l,power[0],power[1]), aux_factor(l,power));
        }
    }
    std::vector<int> offsets;
    offsets.reserve(basis_.shells_.size());
    int off=0;
    for (const auto& s : basis_.shells_) {
        offsets.push_back(off);
        off+=IsaExplicitBasis::shell_size(s.l,basis_.representation_);
    }
    int threads=1;
#ifdef _OPENMP
    if (npoint>=2 && !omp_in_parallel())
        threads=static_cast<int>(std::min(static_cast<size_t>(npoint),static_cast<size_t>(std::max(1, Process::environment.get_n_threads()))));
#endif
    const auto& integrals=aux_potentials(threads);
    std::vector<PotentialInt*> potentials(threads);
    for (int t=0;t<threads;++t) {
        potentials[t]=dynamic_cast<PotentialInt*>(integrals[t].get());
        aux_int_require(potentials[t]!=nullptr,"Native AUX point potential requires PotentialInt");
    }
    auto result=std::make_shared<Matrix>("Explicit AUX positive point potentials",naux,npoint);
    double** out=result->pointer();
    std::vector<std::exception_ptr> errors(threads);
    std::vector<int> failed(threads, npoint);
#ifdef _OPENMP
#pragma omp parallel num_threads(threads) if (threads > 1)
#endif
    {
        int tid=0;
#ifdef _OPENMP
        tid=omp_get_thread_num();
#endif
        PotentialInt* potential=potentials[tid];
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int p=0;p<npoint;++p) {
            try {
                potential->set_charge_field({{-1.,{points.get(p,0),points.get(p,1),points.get(p,2)}}});
                for (size_t s=0;s<basis_.shells_.size();++s) {
                    potential->compute_shell(aux.shells[s],0);
                    const auto* block=potential->buffers()[0];
                    const int l=basis_.shells_[s].l;
                    const int offset=offsets[s];
                    if (block) {
                        if (pure) {
                            const auto& transform=l_transforms[l];
                            for (size_t i=0;i<transform.size();++i) {
                                double value=0.;
                                for (const auto& term:transform[i]) value+=term.second*block[term.first];
                                aux_int_require(std::isfinite(value),"Nonfinite AUX point potential integral");
                                out[offset+i][p]=value;
                            }
                        } else {
                            const auto& cart=l_cart[l];
                            for (size_t i=0;i<cart.size();++i) {
                                const double value=block[cart[i].first]*cart[i].second;
                                aux_int_require(std::isfinite(value),"Nonfinite AUX point potential integral");
                                out[offset+i][p]=value;
                            }
                        }
                    }
                }
            } catch (...) {
                if (p < failed[tid]) { failed[tid]=p; errors[tid]=std::current_exception(); }
            }
        }
    }
    const auto first=std::min_element(failed.begin(),failed.end());
    if (*first != npoint) std::rethrow_exception(errors[first-failed.begin()]);
    return result;
}
std::pair<std::shared_ptr<BasisSet>, std::shared_ptr<Matrix>> IsaAuxCoulomb::native_auxiliary() const {
    const bool pure=basis_.representation_==IsaBasisRepresentation::Spherical;
    auto aux=native_basis(basis_);
    auto map=std::make_shared<Matrix>("Declared AUX map T (declared x raw)",basis_.nfunction_,aux.basis->nbf());
    int offset=0;
    for (size_t s=0;s<basis_.shells_.size();++s) {
        const int l=basis_.shells_[s].l;
        const int first=aux.basis->shell_to_basis_function(aux.shells[s]);
        if (pure) {
            const auto rows=isa_dalton_transform(l);
            for (size_t i=0;i<rows.size();++i)
                for (const auto& e:rows[i]) map->set(offset+static_cast<int>(i),first+e.first,e.second);
            offset+=static_cast<int>(rows.size());
        } else {
            const auto& powers=IsaExplicitBasis::cartesian_powers(l);
            for (size_t i=0;i<powers.size();++i)
                map->set(offset+static_cast<int>(i),first+libint2::INT_CARTINDEX(l,powers[i][0],powers[i][1]),
                         aux_factor(l,powers[i]));
            offset+=static_cast<int>(powers.size());
        }
    }
    aux_int_require(offset==basis_.nfunction_,"Declared AUX map does not cover the basis");
    return {aux.basis,map};
}
} }
