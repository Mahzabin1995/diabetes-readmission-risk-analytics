"""Hypothetical resource-planning arithmetic, never a prevention claim."""
import math


def illustration(flagged,observed_positives_among_flagged,cost_per_followup=100,
                 cost_per_event=5000,assumed_preventable_fraction=.10):
    if type(flagged) is not int or type(observed_positives_among_flagged) is not int or not 0<=observed_positives_among_flagged<=flagged:
        raise ValueError("invalid counts")
    vals=[cost_per_followup,cost_per_event,assumed_preventable_fraction]
    if any(not isinstance(v,(int,float)) or not math.isfinite(v) or v<0 for v in vals) or assumed_preventable_fraction>1:
        raise ValueError("invalid hypothetical assumptions")
    avoided=observed_positives_among_flagged*assumed_preventable_fraction
    return {"status":"hypothetical_no_observed_intervention_effect","flagged":flagged,
            "retrospective_true_positives":observed_positives_among_flagged,
            "assumed_preventable_fraction":assumed_preventable_fraction,
            "assumed_followup_cost":cost_per_followup,"assumed_event_cost":cost_per_event,
            "hypothetical_avoided_event_expectation":avoided,
            "hypothetical_net":avoided*cost_per_event-flagged*cost_per_followup}
