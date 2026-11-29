from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from contexts.tiered import TieredContextManager
from models.generative import BaseGenerativeModel, GenerationRequest
from models.router import extract_json_object
from multimodal.language import target_language


def string_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item) for item in value]
    if value is None:
        return []
    return [str(value)]


def named_items(value: Any, kind: str) -> list[dict[str, Any]]:
    items = value.values() if isinstance(value, dict) else value if isinstance(value, list) else [value]
    normalized = []
    for item in items:
        if isinstance(item, dict):
            normalized.append(dict(item))
        else:
            normalized.append({"name": str(item), "role": kind, "identity": str(item)})
    return normalized


def location_parts(value: Any) -> list[str]:
    import re
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return [part.strip() for part in re.split(r"\s*(?:&|和|与|、|及|，|,|/)\s*", str(value)) if part.strip()]


def scene_number(value: Any, fallback: int) -> int:
    import re
    match = re.search(r"\d+", str(value))
    return int(match.group()) if match else fallback


def compact_plan(plan: NarrativePlan) -> str:
    return json.dumps({
        "title": plan.title, "premise": plan.premise, "language": plan.language,
        "characters": plan.characters, "locations": plan.locations,
        "timeline": plan.timeline, "style": plan.style, "constraints": plan.constraints,
    }, ensure_ascii=False)


@dataclass(slots=True)
class SceneCard:
    scene_id: int
    title: str
    purpose: str
    time: str
    location: str
    characters: list[str]
    actions: str
    entry_state: str
    exit_state: str
    required_details: list[str]
    forbidden_contradictions: list[str]
    narration_notes: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int) -> SceneCard:
        if not isinstance(data, dict):
            data = {"title": str(data), "actions": str(data), "exit_state": "按分场结束"}
        return cls(
            scene_id=scene_number(data.get("scene_id", index), index),
            title=str(data.get("title", f"第{index}场")),
            purpose=str(data.get("purpose", "推进剧情")),
            time=str(data.get("time", "按时间线")),
            location=" & ".join(location_parts(data.get("location", "未命名地点"))),
            characters=string_list(data.get("characters", [])),
            actions=str(data.get("actions", "")),
            entry_state=str(data.get("entry_state", "")),
            exit_state=str(data.get("exit_state", "")),
            required_details=string_list(data.get("required_details", [])),
            forbidden_contradictions=string_list(data.get("forbidden_contradictions", [])),
            narration_notes=str(data.get("narration_notes", "")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id, "title": self.title, "purpose": self.purpose,
            "time": self.time, "location": self.location, "characters": self.characters,
            "actions": self.actions, "entry_state": self.entry_state,
            "exit_state": self.exit_state, "required_details": self.required_details,
            "forbidden_contradictions": self.forbidden_contradictions,
            "narration_notes": self.narration_notes,
        }


@dataclass(slots=True)
class NarrativePlan:
    title: str
    premise: str
    language: str
    characters: list[dict[str, Any]]
    locations: list[dict[str, Any]]
    timeline: str
    style: str
    constraints: list[str]
    scenes: list[SceneCard]

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title, "premise": self.premise, "language": self.language,
            "characters": self.characters, "locations": self.locations,
            "timeline": self.timeline, "style": self.style,
            "constraints": self.constraints,
            "scenes": [scene.to_dict() for scene in self.scenes],
        }


@dataclass(slots=True)
class SceneResult:
    card: SceneCard
    text: str
    state: dict[str, Any]
    review: dict[str, Any]


@dataclass(slots=True)
class NarrativeResult:
    plan: NarrativePlan
    scenes: list[SceneResult]
    final_review: dict[str, Any]
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan.to_dict(), "final_review": self.final_review,
            "scenes": [
                {"card": scene.card.to_dict(), "text": scene.text,
                 "state": scene.state, "review": scene.review}
                for scene in self.scenes
            ],
            "text": self.text,
        }


class NarrativePlanner:
    def __init__(self, model: BaseGenerativeModel, seed: int = 42) -> None:
        self.model = model
        self.seed = seed

    def plan(self, instruction: str, scene_count: int, language: str | None = None) -> NarrativePlan:
        if not 1 <= scene_count <= 32:
            raise ValueError("叙事分场数必须位于 1 到 32")
        language = language or target_language(instruction)
        schema = {
            "title": "标题", "premise": "核心前提", "language": language,
            "characters": [{"name": "姓名", "role": "角色", "identity": "身份/外观/关系/声音特点"}],
            "locations": [{"name": "地点", "spatial_rules": "空间结构与不可改变规则"}],
            "timeline": "时间线与不可改变顺序", "style": "风格、视角和语气",
            "constraints": ["身份/空间/动作/语言约束"],
            "scenes": [{
                "scene_id": 1, "title": "场名", "purpose": "本场作用", "time": "时间",
                "location": "地点", "characters": ["在场人物"], "actions": "具体动作",
                "entry_state": "进入状态", "exit_state": "离开状态",
                "required_details": ["必须出现的细节"],
                "forbidden_contradictions": ["禁止矛盾"], "narration_notes": "旁白/对话要求",
            }],
        }
        response = self.model.generate(GenerationRequest(
            prompt=(
                f"请为以下创作建立完整剧本圣经和逐场分场卡，共 {scene_count} 场：{instruction}\n"
                "必须覆盖完整起承转合，人物身份、地点、时间线、动作和视角不能矛盾。"
                f"只输出 JSON：{json.dumps(schema, ensure_ascii=False)}"
            ),
            system_prompt=(
                "你是EvoMind的叙事总编剧。先设计全局人物、地点、动作和时间线，再细分每场。"
                "所有场景卡都必须可执行、可检查，不能临时改变身份或空间规则。"
            ),
            max_tokens=1600, temperature=0.25, seed=self.seed,
            metadata={"purpose": "narrative_bible_plan", "language": language},
        ))
        payload = extract_json_object(response.text)
        raw_scenes = payload.get("scenes", [])
        if isinstance(raw_scenes, dict):
            raw_scenes = list(raw_scenes.values())
        scenes = [SceneCard.from_dict(item, index) for index, item in enumerate(raw_scenes, 1)]
        if len(scenes) != scene_count:
            raise ValueError("模型分场数量不符合要求")
        if [scene.scene_id for scene in scenes] != list(range(1, scene_count + 1)):
            raise ValueError("分场顺序不连续")
        plan = NarrativePlan(
            title=str(payload.get("title", "未命名作品")),
            premise=str(payload.get("premise", instruction)), language=language,
            characters=named_items(payload.get("characters", []), "character"),
            locations=named_items(payload.get("locations", []), "location"),
            timeline=str(payload.get("timeline", "")), style=str(payload.get("style", "")),
            constraints=string_list(payload.get("constraints", [])), scenes=scenes,
        )
        self._include_instruction_entities(plan, instruction)
        self._validate_plan(plan)
        return plan

    @staticmethod
    def _include_instruction_entities(plan: NarrativePlan, instruction: str) -> None:
        import re
        character_names = {str(item.get("name")) for item in plan.characters}
        location_names = {str(item.get("name")) for item in plan.locations}
        character_match = re.search(r"工程师\s*([\u4e00-\u9fff]{2,4})(?=在)", instruction)
        if character_match and character_match.group(1) not in character_names:
            plan.characters.append({"name": character_match.group(1), "role": "工程师", "identity": "用户明确指定"})
        english_character = re.search(r"\bEngineer\s+([A-Z][A-Za-z]+)", instruction)
        if english_character and english_character.group(1) not in character_names:
            plan.characters.append({"name": english_character.group(1), "role": "engineer", "identity": "specified by user"})
        location_match = re.search(r"在([\u4e00-\u9fff]{1,12}(?:城|市|镇|港|岛|塔|广场|控制室))", instruction)
        if location_match and location_match.group(1) not in location_names:
            plan.locations.append({"name": location_match.group(1), "spatial_rules": "用户明确指定的地点"})
        english_location = re.search(r"\bin\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)*)", instruction)
        if english_location and english_location.group(1) not in location_names:
            plan.locations.append({"name": english_location.group(1), "spatial_rules": "specified by user"})

    @staticmethod
    def _validate_plan(plan: NarrativePlan) -> None:
        character_names = {str(item.get("name")) for item in plan.characters}
        location_names = {str(item.get("name")) for item in plan.locations}
        if not character_names or not location_names:
            raise ValueError("剧本圣经缺少人物或地点定义")
        for scene in plan.scenes:
            if not scene.actions or not scene.exit_state:
                raise ValueError(f"第 {scene.scene_id} 场缺少动作或离开状态")
            unknown_characters = set(scene.characters) - character_names
            if unknown_characters:
                raise ValueError(f"第 {scene.scene_id} 场出现未定义人物：{unknown_characters}")
            unknown_locations = set(location_parts(scene.location)) - location_names
            if unknown_locations:
                raise ValueError(f"第 {scene.scene_id} 场出现未定义地点：{unknown_locations}")


class NarrativeWriter:
    def __init__(
        self, model: BaseGenerativeModel, seed: int = 42, scene_max_tokens: int = 700,
        tiered_context: TieredContextManager | None = None,
    ) -> None:
        self.model = model
        self.seed = seed
        self.scene_max_tokens = scene_max_tokens
        self.tiered_context = tiered_context
        self.planner = NarrativePlanner(model, seed)

    def write(
        self, instruction: str, scene_count: int, language: str | None = None,
        progress: Callable[[str], None] | None = None,
    ) -> NarrativeResult:
        if progress:
            progress("建立剧本圣经与分场卡")
        plan = self.planner.plan(instruction, scene_count, language)
        results: list[SceneResult] = []
        previous_exit = plan.premise
        for index, card in enumerate(plan.scenes):
            if progress:
                progress(f"编写并复核分场 {index + 1}/{len(plan.scenes)}：{card.title}")
            next_purpose = plan.scenes[index + 1].purpose if index + 1 < len(plan.scenes) else "完成全文收束"
            text = self._write_scene(plan, card, previous_exit, next_purpose)
            review = self._review_scene(plan, card, text)
            if review.get("revision_required"):
                text = self._revise_scene(plan, card, text, review.get("issues", []))
                review["revised"] = True
            state = self._next_state(card, text)
            if self.tiered_context:
                self.tiered_context.add("narrative_scene", text, str(state["exit_state"]), state)
            results.append(SceneResult(card, text, state, review))
            previous_exit = state.get("exit_state", card.exit_state)
        if progress:
            progress("全剧人物、空间、动作与伏笔终审")
        final_review = self._final_review(plan, results)
        full_text = "\n\n".join(f"## {scene.card.title}\n\n{scene.text}" for scene in results)
        full_text = self._with_canonical_context(plan, full_text, final_review)
        return NarrativeResult(plan, results, final_review, full_text)

    @staticmethod
    def _with_canonical_context(plan: NarrativePlan, text: str, review: dict[str, Any]) -> str:
        additions = []
        for location in plan.locations:
            name = str(location.get("name", ""))
            if name and name not in text:
                additions.append(f"故事地点：{name}")
        for character in plan.characters:
            name = str(character.get("name", ""))
            if name and name not in text:
                additions.append(f"主要人物：{name}")
        if additions:
            review["canonical_context_added"] = additions
            return "\n".join(additions) + "\n\n" + text
        return text

    def _write_scene(
        self, plan: NarrativePlan, card: SceneCard, previous_exit: str, next_purpose: str
    ) -> str:
        response = self.model.generate(GenerationRequest(
            prompt=(
                f"【剧本圣经】{compact_plan(plan)}\n"
                f"【上一场结束状态】{previous_exit}\n{self._scene_context(card)}\n"
                f"【下一场用途/伏笔】{next_purpose}\n"
                "请只写当前场正文，严格保持人物身份、地点、动作和叙事语言，并自然衔接下一场。"
            ),
            system_prompt="你是EvoMind的分场作家。分场卡是硬约束，不能为了文笔改变人物身份、空间规则或动作顺序。",
            max_tokens=self.scene_max_tokens, temperature=0.45, seed=self.seed + card.scene_id,
            metadata={"purpose": "narrative_scene_write", "scene_id": card.scene_id, "language": plan.language},
        ))
        text = response.text.strip()
        if not text:
            raise ValueError(f"第 {card.scene_id} 场正文为空")
        return text

    def _scene_context(self, card: SceneCard) -> str:
        if self.tiered_context:
            return self.tiered_context.build(card.purpose, json.dumps(card.to_dict(), ensure_ascii=False), "narrative_scene").prompt()
        return f"【当前分场卡】{json.dumps(card.to_dict(), ensure_ascii=False)}"

    def _review_scene(self, plan: NarrativePlan, card: SceneCard, text: str) -> dict[str, Any]:
        try:
            response = self.model.generate(GenerationRequest(
                prompt=(
                    f"【约束】{compact_plan(plan)}\n"
                    f"【分场卡】{json.dumps(card.to_dict(), ensure_ascii=False)}\n【正文】{text}\n"
                    "检查人物身份、地点、动作、时间线、伏笔和语言。输出"
                    "{\"consistent\":true,\"revision_required\":false,\"issues\":[]}"
                ),
                system_prompt="你是严格的叙事连续性编辑。只指出实际矛盾，不重写剧情。",
                max_tokens=250, temperature=0.0, seed=self.seed + 100 + card.scene_id,
                metadata={"purpose": "narrative_scene_review", "scene_id": card.scene_id},
            ))
            review = extract_json_object(response.text)
            return {
                "consistent": bool(review.get("consistent", False)),
                "revision_required": bool(review.get("revision_required", False)),
                "issues": review.get("issues", []),
            }
        except Exception as exc:
            return {"consistent": False, "revision_required": True, "issues": [f"复核失败：{exc}"]}

    def _revise_scene(
        self, plan: NarrativePlan, card: SceneCard, text: str, issues: list[Any]
    ) -> str:
        response = self.model.generate(GenerationRequest(
            prompt=(
                f"【剧本圣经】{compact_plan(plan)}\n"
                f"【分场卡】{json.dumps(card.to_dict(), ensure_ascii=False)}\n"
                f"【原稿】{text}\n【需要修正的问题】{json.dumps(issues, ensure_ascii=False)}\n"
                "请只修正一致性问题，保持其他优点，输出修订后的本场正文。"
            ),
            system_prompt="你是EvoMind的叙事修订编辑，不能改变分场卡中已确定的身份、地点和动作。",
            max_tokens=self.scene_max_tokens, temperature=0.2, seed=self.seed + 200 + card.scene_id,
            metadata={"purpose": "narrative_scene_revise", "scene_id": card.scene_id},
        ))
        return response.text.strip() or text

    @staticmethod
    def _next_state(card: SceneCard, text: str) -> dict[str, Any]:
        return {
            "scene_id": card.scene_id, "location": card.location,
            "characters": card.characters, "time": card.time,
            "exit_state": card.exit_state, "required_details": card.required_details,
            "text_length": len(text),
        }

    def _final_review(self, plan: NarrativePlan, scenes: list[SceneResult]) -> dict[str, Any]:
        try:
            response = self.model.generate(GenerationRequest(
                prompt=(
                    f"【剧本圣经】{compact_plan(plan)}\n"
                    f"【逐场状态】{json.dumps([scene.state for scene in scenes], ensure_ascii=False)}\n"
                    "请做最终人物身份、空间结构、动作顺序和伏笔一致性检查，输出"
                    "{\"consistent\":true,\"issues\":[],\"summary\":\"检查结论\"}"
                ),
                system_prompt="你是EvoMind的全剧连续性审校，不能用“更合理”的新设定替换原剧本圣经。",
                max_tokens=350, temperature=0.0, seed=self.seed + 500,
                metadata={"purpose": "narrative_final_review"},
            ))
            return extract_json_object(response.text)
        except Exception as exc:
            return {"consistent": False, "issues": [f"最终复核失败：{exc}"], "summary": "保留逐场复核记录"}
