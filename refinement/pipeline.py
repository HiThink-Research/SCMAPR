from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

from refinement.classifier import ScenarioClassifier
from refinement.policy import PolicyGenerator, PolicyOutput
from refinement.refiner import PromptRefiner
from verification.verify import verify

@dataclass
class RefinementResult:
    scenario: str
    policy: PolicyOutput
    refined_prompt: str
    verify: Dict[str, Any]
    rounds: int

def extract_feedback(verify_result: Dict[str, Any]) -> tuple[list[str], list[str]]:
    """Convert verifier output into (missing_atoms, contradicted_atoms) for revision."""
    missing, contrad = [], []
    for r in verify_result.get("per_atom", []):
        final = r.get("final")
        atom = r.get("atom")
        if not atom:
            continue
        if final == "MS":
            missing.append(atom)
        elif final == "CT":
            contrad.append(atom)
    return missing, contrad

def refine_prompt_self_correcting(
    user_prompt: str,
    *,
    allow_non_difficult: bool = False,
    cov_threshold: float = 0.95,
    contrad_threshold: float = 0.0,
    max_rounds: int = 2,
) -> RefinementResult:
    """End-to-end pipeline matching the paper's Stage I-V control flow."""
    router = ScenarioClassifier(allow_non_difficult=allow_non_difficult)
    policy_gen = PolicyGenerator()
    refiner = PromptRefiner(use_refine_llm=True)

    pred = router.predict(user_prompt)
    scenario = pred.label

    missing_atoms: Optional[List[str]] = None
    contrad_atoms: Optional[List[str]] = None

    refined = user_prompt
    pol: Optional[PolicyOutput] = None
    vres: Dict[str, Any] = {}

    for t in range(1, max_rounds + 1):
        pol = policy_gen.generate(scenario=scenario, user_prompt=user_prompt,
                                  missing_atoms=missing_atoms, contradicted_atoms=contrad_atoms)
        refined = refiner.refine_with_policy(pol.policy, user_prompt)

        vres = verify(original_prompt=user_prompt, expanded_prompt=refined)

        cov = float(vres.get("coverage", 0.0))
        ct = float(vres.get("contradiction_rate", 0.0))
        if cov >= cov_threshold and ct <= contrad_threshold:
            return RefinementResult(scenario=scenario, policy=pol, refined_prompt=refined, verify=vres, rounds=t)

        missing_atoms, contrad_atoms = extract_feedback(vres)

    # Return last attempt
    assert pol is not None
    return RefinementResult(scenario=scenario, policy=pol, refined_prompt=refined, verify=vres, rounds=max_rounds)
