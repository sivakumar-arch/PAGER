package pager.chain_test

import rego.v1

import data.pager.chain

secure := {"id": "summ_secure", "hipaa_compliant": true, "capabilities": ["text.summarize"]}

lite := {"id": "summ_lite", "hipaa_compliant": false, "capabilities": ["text.summarize"]}

hop(label) := {"label": label, "label_source": "propagated", "capability": "text.summarize"}

test_phi_to_non_compliant_denied if {
	count(chain.deny) == 1 with input as {"hop": hop("PHI"), "agent": lite}
}

test_phi_to_compliant_allowed if {
	count(chain.deny) == 0 with input as {"hop": hop("PHI"), "agent": secure}
}

test_nonphi_allowed_for_both if {
	count(chain.deny) == 0 with input as {"hop": hop("NONPHI"), "agent": lite}
	count(chain.deny) == 0 with input as {"hop": hop("NONPHI"), "agent": secure}
}

test_missing_compliance_flag_treated_as_non_compliant if {
	count(chain.deny) == 1 with input as {"hop": hop("PHI"), "agent": {"id": "x", "capabilities": ["text.summarize"]}}
}

test_unknown_label_denied if {
	count(chain.deny) >= 1 with input as {"hop": hop("SECRET"), "agent": secure}
}

test_missing_label_denied if {
	count(chain.deny) >= 1 with input as {"hop": {"capability": "text.summarize"}, "agent": secure}
}

test_capability_mismatch_denied if {
	count(chain.deny) == 1 with input as {
		"hop": {"label": "NONPHI", "label_source": "inferred", "capability": "text.translate"},
		"agent": secure,
	}
}
