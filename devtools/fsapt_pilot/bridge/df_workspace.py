"""Read SCF's pair threshold without changing any numerical options."""


def cached_plan(core, orbital, auxiliary):
    # The unqualified SDK query reads the last active module. check_cached()
    # inspected FISAPT, whose INTS_TOLERANCE is zero, *not* the SCF default.
    screening = core.get_option("SCF", "SCREENING")
    threshold = 0.0 if screening == "NONE" else core.get_option("SCF", "INTS_TOLERANCE")
    if threshold != 1.0e-12:
        raise ValueError(f"Unexpected JACS pilot SCF pair threshold: {threshold}")
    plan = core.cuest_estimate_df_plan_memory(orbital, auxiliary, False, threshold)
    return dict(plan, scf_screening=screening, scf_pq_threshold=threshold)
