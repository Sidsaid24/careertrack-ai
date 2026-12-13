import re
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


NonEmptyText = Annotated[str, Field(min_length=1)]
PositiveMinutes = Annotated[int, Field(gt=0)]
TextList = Annotated[list[NonEmptyText], Field(min_length=1)]


class StructuredResponse(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", str_strip_whitespace=True, frozen=True
    )


class PlanStage(StructuredResponse):
    title: NonEmptyText
    minutes: PositiveMinutes
    actions: NonEmptyText


class StudyPlan(StructuredResponse):
    title: NonEmptyText
    goal: NonEmptyText
    total_minutes: PositiveMinutes
    stages: Annotated[tuple[PlanStage, ...], Field(min_length=1)]
    expected_result: NonEmptyText

    @model_validator(mode="after")
    def check_stage_minutes(self) -> Self:
        if sum(stage.minutes for stage in self.stages) != self.total_minutes:
            raise ValueError("Сумма минут этапов должна совпадать с общей.")
        return self


class LearningAnalysis(StructuredResponse):
    summary: NonEmptyText
    observations: TextList


class PriorityTopic(StructuredResponse):
    topic: NonEmptyText
    reason: NonEmptyText
    next_action: NonEmptyText


class TopicPriorities(StructuredResponse):
    topics: Annotated[list[PriorityTopic], Field(min_length=1)]


Response = StudyPlan | LearningAnalysis | TopicPriorities
RESPONSE_MODELS = {
    "Комплексный анализ": LearningAnalysis,
    "План следующего занятия": StudyPlan,
    "Приоритетные темы": TopicPriorities,
}


def validate_response(text: str, kind: str, minutes: int) -> Response:
    fenced = re.fullmatch(
        r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n[ \t]*```",
        text.strip(), flags=re.IGNORECASE | re.DOTALL,
    )
    if fenced:
        text = fenced[1]
    schema = RESPONSE_MODELS.get(kind)
    if schema is None:
        raise ValueError("Неизвестный тип рекомендации.")
    result = schema.model_validate_json(text)
    if isinstance(result, StudyPlan) and result.total_minutes != minutes:
        raise ValueError("План должен соответствовать выбранной длительности.")
    return result
