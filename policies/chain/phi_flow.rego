package pager.chain

import rego.v1

# PAGER-Chain per-hop flow policy (Paper 2, Rego v1).
#
# Input, one document per (hop, agent) pair, built by ChainPolicyEngine:
#   input.hop.label         "PHI" | "NONPHI"   label the gate computed for this hop
#   input.hop.label_source  declared | inferred | propagated | inferred-declass
#   input.hop.capability    capability the hop needs
#   input.agent             the candidate agent (Paper 1 Agent fields)
#
# Fail-closed: anything this policy cannot classify is denied. Missing fields are read
# with object.get so that a deny message is still produced (an undefined value inside
# sprintf would silently drop the deny).

valid_labels := {"PHI", "NONPHI"}

hop_field(k) := object.get(object.get(input, "hop", {}), k, "<missing>")

agent_id := object.get(object.get(input, "agent", {}), "id", "<missing>")

agent_capabilities := {c | some c in object.get(object.get(input, "agent", {}), "capabilities", [])}

# PHI may reach only HIPAA-compliant agents.
deny contains msg if {
	hop_field("label") == "PHI"
	not input.agent.hipaa_compliant == true
	msg := sprintf("PHI flow violation: hop needing %v carries PHI (%v) but agent '%v' is not HIPAA compliant",
		[hop_field("capability"), hop_field("label_source"), agent_id])
}

# Unknown or missing label: deny (fail closed).
deny contains msg if {
	not hop_field("label") in valid_labels
	msg := sprintf("Invalid hop label %v for agent '%v': denied (fail closed)", [hop_field("label"), agent_id])
}

# Defence in depth: the registry filters by capability before policy evaluation,
# but an agent that does not offer the hop's capability is denied here as well.
deny contains msg if {
	not hop_field("capability") in agent_capabilities
	msg := sprintf("Capability mismatch: agent '%v' does not offer %v", [agent_id, hop_field("capability")])
}
