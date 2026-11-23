"""Estimate device use for one CDK2 methoxy-cutout F-SAPT-D4(I) call.

Supply the cached cuEST J+K workspace (persistent plus temporary in GiB)
queried for the actual dimer geometry, orbital basis, and JKFIT basis.
Coefficients come from Phoenix H200 whole-call telemetry with scalar-plan
reuse, mixed precision, and the rescaled fragment induction partition.
"""

import argparse
import math


# GiB overhead = intercept + slope * (number of orbital functions / 1000)^2
OVERHEAD = {"HF": (0.78834145, 0.20357766), "PBE0": (1.85519535, 0.21217245)}
H200_CAPACITY_GIB = 139.844
PLANNING_ALLOWANCE_GIB = 2.0


def estimated_peak_gib(method, plan_gib, nbf):
    if not math.isfinite(plan_gib) or plan_gib <= 0 or nbf <= 0:
        raise ValueError("Workspace and orbital basis size must be positive.")
    intercept, slope = OVERHEAD[method]
    return plan_gib + intercept + slope * (nbf / 1000) ** 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=OVERHEAD)
    parser.add_argument("plan_gib", type=float)
    parser.add_argument("nbf", type=int)
    args = parser.parse_args()
    peak = estimated_peak_gib(args.method, args.plan_gib, args.nbf)
    guarded = peak + PLANNING_ALLOWANCE_GIB
    print(f"Estimated peak {peak:.2f} GiB")
    print(f"Planning peak {guarded:.2f} GiB including {PLANNING_ALLOWANCE_GIB:.1f} GiB allowance")
    print(f"Remaining H200 headroom {H200_CAPACITY_GIB - guarded:.2f} GiB")


if __name__ == "__main__":
    main()
