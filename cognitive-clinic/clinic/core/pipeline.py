"""The prompt-processing algorithm (orchestrator).

 1. Normalise + anonymise message AND structured payload (shared vault, local only)
 2. Red-flag scan (child-safety escalation text is prepended, never skipped)
 3. Persona detection (declared/verified > heuristic > default)
 4. Module routing (explicit > intent router)
 5. module.prepare()   -> deterministic analysis / retrieval / catalog lookup
 6. Prompt assembly    -> BASE + PERSONA + MODULE + CONTEXT
 7. Egress guard       -> abort if any identifier survived anonymisation
 8. LLM call
 9. Verify-and-repair  -> module.validate(); at most N regeneration rounds
10. module.finalize()  -> exact tables / verified references appended by code, not by the LLM
11. DiagnosisGuard     -> definitive diagnoses rewritten into hedged pattern language
12. Re-hydrate placeholders locally, append disclaimer, write PII-free audit log

Steps 1-7 are exposed on their own as `preview()` so a UI can show exactly what WOULD be sent to the LLM.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass

from ..config import Settings
from ..modules.base import BaseModule, ModuleContext
from .llm import LLMClient
from .persona import PersonaDecision, PersonaDetector
from .prompt_builder import PromptBundle, build_prompt
from .router import route_intent
from .safety.anonymizer import Anonymizer, Vault
from .safety.guardrails import DISCLAIMER, DiagnosisGuard, crisis_message, detect_red_flags
from .types import ClinicRequest, ClinicResponse, ModuleName

log = logging.getLogger("clinic.audit")


@dataclass
class Prepared:
    """Everything computed before the LLM is called (steps 1-7)."""
    request_id: str
    started: float
    flags: list[str]
    vault: Vault
    red_flags: list[str]
    decision: PersonaDecision
    module_name: ModuleName
    module: BaseModule
    ctx: ModuleContext
    prompt: PromptBundle


class ClinicPipeline:
    def __init__(self, llm: LLMClient, modules: dict[ModuleName, BaseModule], settings: Settings):
        self.llm, self.modules, self.settings = llm, modules, settings
        self.anonymizer, self.guard = Anonymizer(), DiagnosisGuard()
        self.detector = PersonaDetector(settings)

    async def preview(self, req: ClinicRequest) -> Prepared:
        """Steps 1-7 only. Never calls the LLM."""
        return await self._prepare(req)

    async def _prepare(self, req: ClinicRequest) -> Prepared:
        t0, rid, flags = time.perf_counter(), uuid.uuid4().hex[:12], []

        # 1) anonymise message + payload
        anon_msg, vault = self.anonymizer.anonymize(req.message, req.child_names)
        anon_payload = self.anonymizer.anonymize_payload(req.payload, req.child_names, vault)
        if len(vault):
            flags.append("pii_masked")

        # 2) red flags (scan the normalised original text; result never leaves the server as text)
        red = detect_red_flags(req.message)
        flags += [f"red_flag:{r}" for r in red]

        # 3) persona
        decision = self.detector.detect(req.message, req.declared_role, req.role_verified)
        flags += list(decision.flags)

        # 4) module
        module_name = req.module or route_intent(req.message)
        module = self.modules[module_name]

        # 5) deterministic stage
        ctx = await module.prepare(req, anon_msg, anon_payload, decision.profile)
        flags += ctx.flags

        # 6) prompt
        prompt = build_prompt(decision.profile, ctx.instructions, ctx.blocks, anon_msg)

        # 7) egress guard (defence in depth)
        self.anonymizer.assert_clean(prompt.system + "\n" + prompt.user, req.child_names)
        return Prepared(rid, t0, flags, vault, red, decision, module_name, module, ctx, prompt)

    async def run(self, req: ClinicRequest) -> ClinicResponse:
        prep = await self._prepare(req)
        flags, ctx, module, prompt, vault = prep.flags, prep.ctx, prep.module, prep.prompt, prep.vault
        persona = prep.decision.profile

        # 8) LLM
        answer = await self.llm.complete(prompt.system, prompt.user)

        # 9) verify-and-repair
        for attempt in range(self.settings.max_repair_attempts + 1):
            problems = module.validate(answer, ctx)
            if not problems:
                break
            if attempt == self.settings.max_repair_attempts:
                flags.append("validation_failed:" + "|".join(problems)[:200])
                break
            fix = "پاسخ قبلی شما این ایرادها را داشت؛ آن را اصلاح و دوباره بنویس:\n- " + "\n- ".join(problems)
            answer = await self.llm.complete(prompt.system, prompt.user + "\n\n" + fix)
            flags.append("repaired")

        # 10) deterministic finalisation
        answer, citations = module.finalize(answer, ctx)
        flags += [f for f in ctx.flags if f not in flags]      # flags raised during finalize()

        # 11) diagnosis guard
        guarded = self.guard.apply(answer)
        answer = guarded.text
        if guarded.rewritten:
            flags.append(f"diagnosis_rewritten:{guarded.rewritten}")

        # 12) rehydrate locally, add safety text
        answer = vault.rehydrate(answer)
        if prep.red_flags:
            answer = crisis_message(self.settings.crisis_emergency_number, self.settings.crisis_social_number) \
                     + "\n\n---\n\n" + answer
        answer += f"\n\n---\n*{DISCLAIMER}*"

        log.info("req=%s module=%s persona=%s src=%s flags=%s ms=%d", prep.request_id, prep.module_name.value,
                 persona.role.value, prep.decision.source, flags, (time.perf_counter() - prep.started) * 1000)  # no PII
        return ClinicResponse(prep.request_id, answer, persona.role, prep.decision.source, prep.module_name,
                              citations, flags)
