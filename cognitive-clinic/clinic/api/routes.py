from __future__ import annotations

from dataclasses import asdict
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request

from ..core.pipeline import ClinicPipeline
from ..core.safety.anonymizer import PrivacyViolation
from ..core.types import ClinicRequest, ModuleName, Role
from . import schemas as s

router = APIRouter(prefix="/v1")


def get_pipeline(request: Request) -> ClinicPipeline:
    return request.app.state.pipeline


def get_verified_role(request: Request) -> Optional[Role]:
    """Server-side role verification hook.

    Replace with real auth (JWT claim / licence-registry lookup / SSO group). The client can *declare*
    a role, but the clinician persona is granted only when it matches what the server verified.
    """
    value = getattr(request.state, "verified_role", None)
    return Role(value) if value else None


async def _run(pipeline: ClinicPipeline, core_req: ClinicRequest) -> s.ChatOut:
    try:
        res = await pipeline.run(core_req)
    except PrivacyViolation:
        raise HTTPException(422, "درخواست به‌دلیل وجود اطلاعات هویتی ناشناس‌نشده مسدود شد.")
    return s.ChatOut(request_id=res.request_id, answer=res.answer, persona=res.persona, persona_source=res.persona_source,
                     module=res.module, citations=[s.CitationOut(**asdict(c)) for c in res.citations], flags=res.flags)


@router.post("/chat", response_model=s.ChatOut, summary="Auto-routed chat (persona + intent detection)")
async def chat(body: s.ChatIn, p: ClinicPipeline = Depends(get_pipeline), vr: Optional[Role] = Depends(get_verified_role)):
    return await _run(p, s.to_core(body, body.module, body.payload, vr))


@router.post("/error-analysis", response_model=s.ChatOut)
async def error_analysis(body: s.ErrorAnalysisIn, p: ClinicPipeline = Depends(get_pipeline), vr=Depends(get_verified_role)):
    payload = {"samples": [x.model_dump() for x in body.samples]}
    return await _run(p, s.to_core(body, ModuleName.ERROR_ANALYSIS, payload, vr))


@router.post("/content", response_model=s.ChatOut)
async def content(body: s.ContentIn, p: ClinicPipeline = Depends(get_pipeline), vr=Depends(get_verified_role)):
    payload = {**body.model_dump(include={"interests", "content_type", "target_groups", "n_words"}),
               "samples": [x.model_dump() for x in body.samples]}
    return await _run(p, s.to_core(body, ModuleName.CONTENT, payload, vr))


@router.post("/game-lab", response_model=s.ChatOut)
async def game_lab(body: s.GameLabIn, p: ClinicPipeline = Depends(get_pipeline), vr=Depends(get_verified_role)):
    payload = body.model_dump(include={"game", "game_image_b64", "challenges"}, exclude_none=True)
    return await _run(p, s.to_core(body, ModuleName.GAME_LAB, payload, vr))


@router.post("/knowledge", response_model=s.ChatOut)
async def knowledge(body: s.KnowledgeIn, p: ClinicPipeline = Depends(get_pipeline), vr=Depends(get_verified_role)):
    return await _run(p, s.to_core(body, ModuleName.KNOWLEDGE, {"topic": body.topic or ""}, vr))
