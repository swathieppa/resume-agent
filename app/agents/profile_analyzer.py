"""Agent 1: reads the raw profile and classifies the candidate."""
from app.agents.base import BaseAgent, untrusted_block
from app.agents.context import PipelineContext
from app.schemas.agents import ProfileAnalysis


class ProfileAnalyzerAgent(BaseAgent):
    name = "profile_analyzer"
    output_schema = ProfileAnalysis

    def build_user_prompt(self, ctx: PipelineContext) -> str:
        return (
            f"Today's date: {ctx.today.isoformat()}\n\n"
            "Analyze the candidate described below.\n\n"
            f"{untrusted_block('candidate_data', ctx.profile)}"
        )
