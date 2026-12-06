"""Composition root: wires modules, LLM client and HTTP adapters together."""
from __future__ import annotations

from .config import Settings
from .core.llm import LLMClient, OpenAICompatibleClient
from .core.pipeline import ClinicPipeline
from .core.types import ModuleName
from .modules.game_lab.module import GameLabModule
from .modules.knowledge.http import HttpxFetcher
from .modules.knowledge.module import KnowledgeModule
from .modules.persian_errors.module import ContentFactoryModule, ErrorAnalysisModule


def build_pipeline(settings: Settings | None = None, llm: LLMClient | None = None, fetcher=None) -> ClinicPipeline:
    settings = settings or Settings()
    llm = llm or OpenAICompatibleClient(settings)
    fetcher = fetcher or HttpxFetcher()
    modules = {
        ModuleName.ERROR_ANALYSIS: ErrorAnalysisModule(),
        ModuleName.CONTENT: ContentFactoryModule(),
        ModuleName.GAME_LAB: GameLabModule(),
        ModuleName.KNOWLEDGE: KnowledgeModule.default(fetcher, settings),
    }
    return ClinicPipeline(llm, modules, settings)
