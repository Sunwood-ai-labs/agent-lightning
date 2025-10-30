"""Japanese-localized prompts for the room selector sample.

This module mirrors :mod:`examples.apo.room_selector` but localizes the
system and user prompts into Japanese so that the underlying reasoning can be
explored in that language while keeping the same tool and dataset logic.
"""

from __future__ import annotations

import asyncio
import json
import traceback
from typing import List, Optional

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageFunctionToolCallParam,
    ChatCompletionMessageParam,
    ChatCompletionToolMessageParam,
)
from rich.console import Console

from agentlightning.adapter import TraceToMessages
from agentlightning.litagent import rollout
from agentlightning.reward import find_final_reward
from agentlightning.runner import LitAgentRunner
from agentlightning.store import InMemoryLightningStore
from agentlightning.tracer.agentops import AgentOpsTracer
from agentlightning.types import PromptTemplate

from room_selector import (  # type: ignore[import-not-found]
    JudgeResponse,
    RoomSelectionTask,
    TOOL_DEFINITIONS,
    get_rooms_and_availability,
    load_room_tasks,
)

console = Console()

__all__ = [
    "RoomSelectionTask",
    "prompt_template_baseline_ja",
    "room_selection_grader_ja",
    "room_selector_ja",
    "debug_room_selector_ja",
    "load_room_tasks",
]


def prompt_template_baseline_ja() -> PromptTemplate:
    """Baseline Japanese prompt template used as the starting resource."""

    return PromptTemplate(
        template=(
            "{date} の {time} から {duration_min} 分、参加者 {attendees} 名の会議を開きます。"
            "必要設備: {needs}。バリアフリー必須: {accessible_required}"
        ),
        engine="f-string",
    )


def room_selection_grader_ja(
    client: OpenAI, final_message: Optional[str], expected_choice: str
) -> float:
    judge_prompt = (
        "あなたは会議室選択結果の厳格な採点者です。"
        f"\nエージェントの出力:\n{final_message}\n\n"
        f"期待される部屋ID:\n{expected_choice}\n\n"
        "0〜1 のスコアで一致度を評価してください。厳しく採点し、部分点も許容します。"
    )
    judge = client.chat.completions.parse(
        model="gpt-4.1-mini",
        messages=[
            {"role": "user", "content": judge_prompt},
        ],
        response_format=JudgeResponse,
        temperature=0.0,
    )

    judge_result = judge.choices[0].message.content
    console.print("[bold yellow]=== 採点結果 ===[/bold yellow]")
    console.print(judge_result)

    judge_result_parsed = JudgeResponse.model_validate_json(judge_result)  # type: ignore[arg-type]

    console.print("[bold yellow]=== 採点スコア ===[/bold yellow]")
    console.print(judge_result_parsed.score)
    return judge_result_parsed.score


@rollout
def room_selector_ja(task: RoomSelectionTask, prompt_template: PromptTemplate) -> float:
    """日本語プロンプト版の会議室選択エージェント。"""

    client = OpenAI()
    model = "gpt-4.1-nano"

    user_message = prompt_template.format(**task["task_input"])

    messages: List[ChatCompletionMessageParam] = [
        {"role": "system", "content": "あなたは会議室のスケジューリングアシスタントです。"},
        {
            "role": "user",
            "content": user_message,
        },
    ]

    console.print("[bold yellow]=== ユーザーメッセージ ===[/bold yellow]")
    console.print(user_message)

    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=TOOL_DEFINITIONS,
        tool_choice="auto",
        temperature=0.0,
    )

    console.print("[bold yellow]=== アシスタント応答 ===[/bold yellow]")
    console.print(resp.choices[0].message)

    tool_calls = resp.choices[0].message.tool_calls
    if tool_calls:
        tool_call_params: List[ChatCompletionMessageFunctionToolCallParam] = []
        tool_results: List[ChatCompletionToolMessageParam] = []
        for tc in tool_calls:
            if tc.type != "function":
                raise ValueError(f"ツール呼び出しが関数ではありません: {tc}")
            if tc.function.name != "get_rooms_and_availability":
                raise ValueError(f"未知のツール呼び出しです: {tc}")
            tool_call_params.append(
                ChatCompletionMessageFunctionToolCallParam(
                    id=tc.id,
                    type="function",
                    function={"name": tc.function.name, "arguments": tc.function.arguments},
                )
            )
            args = json.loads(tc.function.arguments)
            try:
                tool_output = get_rooms_and_availability(args["date"], args["time"], args["duration_min"])
            except Exception as exc:
                tool_output = {
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            console.print("[bold yellow]=== ツールレスポンス ===[/bold yellow]")
            console.print(tool_output)
            tool_results.append(
                ChatCompletionToolMessageParam(
                    role="tool",
                    tool_call_id=tc.id,
                    content=json.dumps(tool_output, ensure_ascii=False),
                )
            )

        messages.append(
            ChatCompletionAssistantMessageParam(
                role="assistant",
                content=resp.choices[0].message.content,
                tool_calls=tool_call_params,
            )
        )
        messages.extend(tool_results)

        next_resp = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0,
        )
        console.print("[bold yellow]=== 最終応答 ===[/bold yellow]")
        console.print(next_resp.choices[0].message.content)
        final_message = next_resp.choices[0].message.content
    else:
        final_message = resp.choices[0].message.content

    return room_selection_grader_ja(client, final_message, task["expected_choice"])


async def debug_room_selector_ja(limit: int = 1):
    runner = LitAgentRunner[RoomSelectionTask](AgentOpsTracer())
    store = InMemoryLightningStore()
    prompt_template = prompt_template_baseline_ja()
    tasks = load_room_tasks()
    with runner.run_context(agent=room_selector_ja, store=store):
        for idx, task in enumerate(tasks[:limit]):
            console.print("[bold green]=== タスク ===[/bold green]", task, sep="\n")
            rollout_result = await runner.step(task, resources={"main_prompt": prompt_template})
            spans = await store.query_spans(rollout_result.rollout_id)
            adapter = TraceToMessages()
            messages = adapter.adapt(spans)
            for message_idx, message in enumerate(messages):
                console.print(f"[bold purple]=== 振り返りメッセージ #{message_idx} ===[/bold purple]")
                console.print(json.dumps(message, ensure_ascii=False))
            reward = find_final_reward(spans)
            console.print("[bold purple]=== 振り返り報酬 ===[/bold purple]", reward, sep="\n")


if __name__ == "__main__":
    asyncio.run(debug_room_selector_ja())
