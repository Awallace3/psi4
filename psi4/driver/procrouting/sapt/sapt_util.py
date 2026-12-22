#
# @BEGIN LICENSE
#
# Psi4: an open-source quantum chemistry software package
#
# Copyright (c) 2007-2026 The Psi4 Developers.
#
# The copyrights for code used from other parties are included in
# the corresponding files.
#
# This file is part of Psi4.
#
# Psi4 is free software; you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, version 3.
#
# Psi4 is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Lesser General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License along
# with Psi4; if not, write to the Free Software Foundation, Inc.,
# 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
#
# @END LICENSE
#

from functools import wraps

from psi4 import core

from ...constants import constants


def _without_vv10_response(solve):
    """Disable the unsupported VV10 response kernel, restoring state on every exit."""
    @wraps(solve)
    def wrapped(cache, *args, **kwargs):
        # Snapshot both states before changing either: the functionals may alias.
        functionals = [cache[f"wfn_{monomer}"].functional() for monomer in ("A", "B")]
        states = [functional.needs_vv10() for functional in functionals]
        try:
            for functional, enabled in zip(functionals, states):
                if enabled:
                    functional.set_do_vv10(False)
            return solve(cache, *args, **kwargs)
        finally:
            for functional, enabled in zip(functionals, states):
                functional.set_do_vv10(enabled)

    return wrapped


def solve_device_sapt_response(wavefunctions, right_hand_sides, maxiter, conv):
    """Solve independent monomer equations without the Python host-CG callbacks."""
    if not core.get_global_option("CUEST_DEVICE_CG"):
        raise RuntimeError("The SAPT device response bridge requires CUEST_DEVICE_CG true.")
    solutions = []
    for label, wfn, rhs in zip(("A", "B"), wavefunctions, right_hand_sides):
        core.print_out(f"\n   SAPT monomer {label}: device-resident CG\n")
        matrix = rhs if isinstance(rhs, core.Matrix) else core.Matrix.from_array(rhs)
        result = wfn.cphf_solve([matrix], conv, maxiter, 1)
        if not wfn.cphf_converged():
            raise RuntimeError(f"SAPT monomer {label} device CG did not converge in {maxiter} iterations.")
        solutions.append(result[0])
    return solutions


def print_sapt_var(name, value, short=False, start_spacer="    "):
    """
    Converts the incoming value as hartree to a correctly formatted Psi print format.
    """

    vals = (name, value * 1000, value * constants.hartree2kcalmol, value * constants.hartree2kJmol)
    if short:
        return start_spacer + "%-28s % 15.8f [mEh]" % vals[:2]
    else:
        return start_spacer + "%-28s % 15.8f [mEh] % 15.8f [kcal/mol] % 15.8f [kJ/mol]" % vals


# Totals of an HF segment that are not SAPT(HF) interaction terms.
_SAPT_HF_NON_TERMS = ("HF DIMER", "HF MONOMER A", "HF MONOMER B", "extern_extern_IE")


def sapt_hf_segment_variables(hf_data):
    """SAPT(HF) terms of the HF segment of a SAPT(DFT) run, as named variables.

    The SAPT(DFT) segment reports its own terms under the same names (Elst10,r,
    Exch10, ...), so the HF-level values of a delta-HF or SAPT0-induction segment
    are kept under a ``SAPT(HF) `` prefix, together with the HF component totals.
    ``SAPT(HF) IND ENERGY`` is Ind20,r + Exch-Ind20,r without the delta-HF term.
    """
    out = {f"SAPT(HF) {key}": value for key, value in hf_data.items()
           if key not in _SAPT_HF_NON_TERMS and isinstance(value, (int, float))}
    out["SAPT(HF) ELST ENERGY"] = hf_data["Elst10,r"]
    out["SAPT(HF) EXCH ENERGY"] = hf_data["Exch10"]
    if "Ind20,r" in hf_data:
        out["SAPT(HF) IND ENERGY"] = hf_data["Ind20,r"] + hf_data["Exch-Ind20,r"]
    return out


def print_sapt_hf_induction_summary(data, name):

    ind = data["Ind20,r"] + data["Exch-Ind20,r"]
    ind_ab = data["Ind20,r (A<-B)"] + data["Exch-Ind20,r (A<-B)"]
    ind_ba = data["Ind20,r (A->B)"] + data["Exch-Ind20,r (A->B)"]

    ret = "   Partial %s Results, SAPT0 induction only (no dHF)\n" % name
    ret += "  " + "-" * 105 + "\n"
    ret += print_sapt_var("Induction (no dHF)", ind) + "\n"
    ret += print_sapt_var("  Ind20,r", data["Ind20,r"]) + "\n"
    ret += print_sapt_var("  Exch-Ind20,r", data["Exch-Ind20,r"]) + "\n"
    ret += print_sapt_var("  Induction (A<-B) (no dHF)", ind_ab) + "\n"
    ret += print_sapt_var("  Induction (A->B) (no dHF)", ind_ba) + "\n"
    ret += "  " + "-" * 105 + "\n"
    return ret


def print_sapt_hf_summary(data, name, dimer_wfn, short=False, delta_hf=False):

    ret = "   Partial %s Results, to compute Delta HF (dHF)\n" % name
    ret += "  " + "-" * 105 + "\n"

    # Elst
    ret += print_sapt_var("Electrostatics", data["Elst10,r"]) + "\n"
    ret += print_sapt_var("  Elst10,r", data["Elst10,r"]) + "\n"
    ret += "\n"
    if not delta_hf:  # with delta HF the DFT segment reports the totals
        core.set_variable("SAPT ELST ENERGY", data["Elst10,r"])

    # Exchange
    ret += print_sapt_var("Exchange", data["Exch10"]) + "\n"
    ret += print_sapt_var("  Exch10", data["Exch10"]) + "\n"
    ret += print_sapt_var("  Exch10(S^2)", data["Exch10(S^2)"]) + "\n"
    ret += "\n"
    if not delta_hf:  # with delta HF the DFT segment reports the totals
        core.set_variable("SAPT EXCH ENERGY", data["Exch10"])

    # Induction (no dHF)
    ind = data["Ind20,r"] + data["Exch-Ind20,r"]
    ind_ab = data["Ind20,r (A<-B)"] + data["Exch-Ind20,r (A<-B)"]
    ind_ba = data["Ind20,r (A->B)"] + data["Exch-Ind20,r (A->B)"]

    ret += print_sapt_var("Induction (no dHF)", ind) + "\n"
    ret += print_sapt_var("  Ind20,r", data["Ind20,r"]) + "\n"
    ret += print_sapt_var("  Exch-Ind20,r", data["Exch-Ind20,r"]) + "\n"
    ret += print_sapt_var("  Induction (A<-B) (no dHF)", ind_ab) + "\n"
    ret += print_sapt_var("  Induction (A->B) (no dHF)", ind_ba) + "\n"
    ret += "\n"
    if not delta_hf:  # with delta HF the DFT segment reports the totals
        core.set_variable("SAPT IND ENERGY", ind)

    if delta_hf:
        total_sapt = (data["Elst10,r"] + data["Exch10"] + ind)
        sapt_hf_delta = delta_hf - total_sapt

        core.set_variable("SAPT(DFT) Delta HF", sapt_hf_delta)

        ret += print_sapt_var("Subtotal SAPT(HF)", total_sapt, start_spacer="    ") + "\n"
        ret += print_sapt_var("Total HF", delta_hf, start_spacer="    ") + "\n"
        ret += print_sapt_var("Delta HF", sapt_hf_delta, start_spacer="    ") + "\n"

        ret += "  " + "-" * 105 + "\n"

        # Induction with dHF and scaling
        Sdelta = (ind + sapt_hf_delta) / ind

        ret += "   Partial %s Results, alternate SAPT0-like display\n" % name
        ret += "  " + "-" * 105 + "\n"

        ret += print_sapt_var("Induction", ind + sapt_hf_delta) + "\n"
        ret += print_sapt_var("  Ind20,r", data["Ind20,r"]) + "\n"
        ret += print_sapt_var("  Exch-Ind20,r", data["Exch-Ind20,r"]) + "\n"
        ret += print_sapt_var("  delta HF,r (2)", sapt_hf_delta) + "\n"
        ret += print_sapt_var("  Induction (A<-B)", ind_ab * Sdelta) + "\n"
        ret += print_sapt_var("  Induction (A->B)", ind_ba * Sdelta) + "\n"

        ret += "  " + "-" * 105 + "\n"
        return ret

    else:
        # Dispersion
        disp = data["Disp20"] + data["Exch-Disp20,u"]
        ret += print_sapt_var("Dispersion", disp) + "\n"
        ret += print_sapt_var("  Disp20", data["Disp20,u"]) + "\n"
        ret += print_sapt_var("  Exch-Disp20", data["Exch-Disp20,u"]) + "\n"
        ret += "\n"
        core.set_variable("SAPT DISP ENERGY", disp)
        dimer_wfn.set_variable("SAPT DISP ENERGY", disp)

        # Total energy
        total = data["Elst10,r"] + data["Exch10"] + ind + disp
        ret += print_sapt_var("Total %-15s" % name, total, start_spacer="   ") + "\n"
        core.set_variable("SAPT0 TOTAL ENERGY", total)
        core.set_variable("SAPT TOTAL ENERGY", total)
        core.set_variable("CURRENT ENERGY", total)
        dimer_wfn.set_variable("SAPT0 TOTAL ENERGY", total)
        dimer_wfn.set_variable("SAPT TOTAL ENERGY", total)
        dimer_wfn.set_variable("CURRENT ENERGY", total)

        ret += "  " + "-" * 105 + "\n"
        return ret


def print_sapt_dft_summary(
    data,
    name,
    dimer_wfn,
    do_dft=True,
    short=False,
    do_disp=True,
    do_delta_dft=False,
    induction_type="CPKS",
):
    ret = "   %s Results\n" % name
    ret += "  " + "-" * 105 + "\n"

    # Elst
    extern_extern_IE = data.get('extern_extern_IE', 0)
    ret += print_sapt_var("Electrostatics", data["Elst10,r"] + extern_extern_IE) + "\n"
    ret += print_sapt_var("  Elst1,r", data["Elst10,r"]) + "\n"
    if extern_extern_IE != 0:
        ret += print_sapt_var("  Elst (extern-extern)", data["extern_extern_IE"]) + "\n"
    ret += "\n"
    elst = data["Elst10,r"] + extern_extern_IE
    core.set_variable("SAPT ELST ENERGY", elst)
    dimer_wfn.set_variable("SAPT ELST ENERGY", elst)

    # Exchange
    ret += print_sapt_var("Exchange", data["Exch10"]) + "\n"
    ret += print_sapt_var("  Exch1", data["Exch10"]) + "\n"
    ret += print_sapt_var("  Exch1(S^2)", data["Exch10(S^2)"]) + "\n"
    ret += "\n"
    core.set_variable("SAPT EXCH ENERGY", data["Exch10"])
    dimer_wfn.set_variable("SAPT EXCH ENERGY", data["Exch10"])

    # Induction
    if induction_type == "NONE":
        has_delta_hf = "Delta HF Correction" in data
        ind = data["Delta HF Correction"] if has_delta_hf else 0.0
        label = "Induction (delta HF)" if has_delta_hf else "Induction (omitted)"
        ret += print_sapt_var(label, ind) + "\n"
        ret += "      No second-order induction breakdown is available.\n"
    else:
        ind = data["Ind20,r"] + data["Exch-Ind20,r"]
        ind_ab = data["Ind20,r (A<-B)"] + data["Exch-Ind20,r (A<-B)"]
        ind_ba = data["Ind20,r (A->B)"] + data["Exch-Ind20,r (A->B)"]
        if "Delta HF Correction" in data:
            ind += data["Delta HF Correction"]

        source = " (SAPT0)" if induction_type == "CPHF" and do_dft else ""
        ret += print_sapt_var("Induction" + source, ind) + "\n"
        ret += print_sapt_var("  Ind2,r" + source, data["Ind20,r"]) + "\n"
        ret += print_sapt_var("  Exch-Ind2,r" + source, data["Exch-Ind20,r"]) + "\n"
        ret += print_sapt_var("  Induction (A<-B)" + source, ind_ab) + "\n"
        ret += print_sapt_var("  Induction (A->B)" + source, ind_ba) + "\n"
        if "Delta HF Correction" in data:
            ret += print_sapt_var("  delta HF,r (2)", data["Delta HF Correction"]) + "\n"

    ret += "\n"
    core.set_variable("SAPT IND ENERGY", ind)
    dimer_wfn.set_variable("SAPT IND ENERGY", ind)

    # Dispersion
    disp = 0.0
    if do_disp:
        if do_dft:
            disp = data["Disp20"] + data["Exch-Disp20,r"]
            ret += print_sapt_var("Dispersion", disp) + "\n"
            ret += print_sapt_var("  Disp2,r", data["Disp20"]) + "\n"
            ret += print_sapt_var("  Disp2,u", data["Disp20,u"]) + "\n"
            if core.get_option("SAPT", "SAPT_DFT_EXCH_DISP_SCALE_SCHEME") != "NONE":
                ret += print_sapt_var("  Est. Exch-Disp2,r", data["Exch-Disp20,r"]) + "\n"
            ret += print_sapt_var("  Exch-Disp2,u", data["Exch-Disp20,u"]) + "\n"
        else:
            disp = data["Disp20,u"] + data["Exch-Disp20,u"]
            ret += print_sapt_var("Dispersion", disp) + "\n"
            ret += print_sapt_var("  Disp20", data["Disp20,u"]) + "\n"
            ret += print_sapt_var("  Exch-Disp20", data["Exch-Disp20,u"]) + "\n"

    empirical_disp_key = None
    if "D4 IE" in data:
        empirical_disp_key = "D4 IE"
    elif "D3 IE" in data:
        empirical_disp_key = "D3 IE"
    elif "VV10 IE" in data:
        empirical_disp_key = "VV10 IE"

    empirical_disp_label = empirical_disp_key
    if empirical_disp_key in {"D3 IE", "D4 IE"}:
        empirical_disp_label = f"G{empirical_disp_key}"

    if empirical_disp_key and not do_disp and do_delta_dft:
        subtract_delta_hf_for_total_dispersion = -data.get("Delta HF Correction", 0.0)

        if empirical_disp_key == "VV10 IE":
            # For VV10-native functionals, Delta DFT already reconstructs the
            # full CP-corrected supermolecular interaction energy, which
            # includes VV10. Keep the VV10 interaction energy visible in the
            # dispersion breakdown, but subtract it from the displayed delta-DFT
            # contribution so the total is not double counted.
            delta_dft_no_vv10 = data["Delta DFT Correction"] - data[empirical_disp_key]
            disp = data["Delta DFT Correction"] - data.get("Delta HF Correction", 0.0)
            ret += print_sapt_var("Dispersion", disp) + "\n"
            ret += print_sapt_var("  delta DFT,r (2) excl. VV10", delta_dft_no_vv10) + "\n"
            ret += print_sapt_var("  -delta HF,r (2)", subtract_delta_hf_for_total_dispersion) + "\n"
            ret += print_sapt_var(f"  {empirical_disp_label}", data[empirical_disp_key]) + "\n"
        else:
            disp = (
                data[empirical_disp_key]
                + data["Delta DFT Correction"]
                - data.get("Delta HF Correction", 0.0)
            )
            ret += print_sapt_var("Dispersion", disp) + "\n"
            ret += print_sapt_var("  delta DFT,r (2)", data["Delta DFT Correction"]) + "\n"
            ret += print_sapt_var("  -delta HF,r (2)", subtract_delta_hf_for_total_dispersion) + "\n"
            ret += print_sapt_var(f"  {empirical_disp_label}", data[empirical_disp_key]) + "\n"
    elif empirical_disp_key and not do_disp:
        disp = data[empirical_disp_key]
        ret += print_sapt_var("Dispersion", disp) + "\n"
        ret += print_sapt_var(f"  G{empirical_disp_key}", data[empirical_disp_key]) + "\n"
    if "Delta DFT Correction" in list(data):
        ret += "      ---------------" + "\n"
        ret += print_sapt_var("  delta DFT,r (2)", data["Delta DFT Correction"]) + "\n"

    if empirical_disp_key and do_disp:
        ret += "      ---------------" + "\n"
        ret += print_sapt_var(f"  {empirical_disp_key}", data[empirical_disp_key]) + "\n"


    if empirical_disp_key is not None:
        core.set_variable(empirical_disp_key, data[empirical_disp_key])
        dimer_wfn.set_variable(empirical_disp_key, data[empirical_disp_key])

    ret += "\n"
    core.set_variable("SAPT DISP ENERGY", disp)
    dimer_wfn.set_variable("SAPT DISP ENERGY", disp)

    # Total energy
    total = data["Elst10,r"] + extern_extern_IE + data["Exch10"] + ind + disp
    ret += print_sapt_var("Total %-17s" % name, total, start_spacer="    ") + "\n"
    core.set_variable("SAPT(DFT) TOTAL ENERGY", total)
    core.set_variable("SAPT TOTAL ENERGY", total)
    core.set_variable("CURRENT ENERGY", total)
    dimer_wfn.set_variable("SAPT(DFT) TOTAL ENERGY", total)
    dimer_wfn.set_variable("SAPT TOTAL ENERGY", total)
    dimer_wfn.set_variable("CURRENT ENERGY", total)

    ret += "  " + "-" * 105 + "\n"
    return ret
