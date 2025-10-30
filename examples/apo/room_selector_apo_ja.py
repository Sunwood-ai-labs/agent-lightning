"""APO training script that uses the Japanese localized room selector prompts."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Tuple, cast

from openai import AsyncOpenAI
from room_selector_ja import (  # type: ignore[import-not-found]
    RoomSelectionTask,
    load_room_tasks,
    prompt_template_baseline_ja,
    room_selector_ja,
)

from dotenv import load_dotenv

from agentlightning import Trainer, configure_logger
from agentlightning.adapter import TraceToMessages
from agentlightning.algorithm.apo import APO
from agentlightning.types import Dataset

from agentlightning import AgentOpsTracer

import os
import agentops

load_dotenv()

AGENTOPS_API_KEY = os.getenv("AGENTOPS_API_KEY")
agentops.init(
    api_key=AGENTOPS_API_KEY,
    default_tags=["custom integration"],
)

tracer = AgentOpsTracer()


def load_train_val_dataset() -> Tuple[Dataset[RoomSelectionTask], Dataset[RoomSelectionTask]]:
    dataset_full = load_room_tasks()
    train_split = len(dataset_full) // 2
    dataset_train = [dataset_full[i] for i in range(train_split)]
    dataset_val = [dataset_full[i] for i in range(train_split, len(dataset_full))]
    return cast(Dataset[RoomSelectionTask], dataset_train), cast(
        Dataset[RoomSelectionTask], dataset_val
    )


def setup_apo_logger(file_path: str = "apo_ja.log") -> None:
    """Dump APO logs for the Japanese prompt training run."""

    file_handler = logging.FileHandler(file_path)
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] (Process-%(process)d %(name)s)   %(message)s"
    )
    file_handler.setFormatter(formatter)
    logging.getLogger("agentlightning.algorithm.apo").addHandler(file_handler)


def load_local_env() -> None:
    dotenv_path = Path(__file__).with_name(".env")
    if dotenv_path.exists():
        load_dotenv(dotenv_path=dotenv_path, override=False)


def main() -> None:
    configure_logger()
    setup_apo_logger()
    load_local_env()

    openai_client = AsyncOpenAI()

    algo = APO[RoomSelectionTask](
        openai_client,
        val_batch_size=10,
        gradient_batch_size=4,
        beam_width=2,
        branch_factor=2,
        beam_rounds=2,
        _poml_trace=True,
    )
    trainer = Trainer(
        algorithm=algo,
        n_runners=8,
        initial_resources={
            "prompt_template": prompt_template_baseline_ja(),
        },
        adapter=TraceToMessages(),
        tracer=tracer,
    )
    dataset_train, dataset_val = load_train_val_dataset()
    trainer.fit(agent=room_selector_ja, train_dataset=dataset_train, val_dataset=dataset_val)


if __name__ == "__main__":
    script_path = Path(__file__).resolve()
    print(f"Example script path: {script_path}")
    print("Waiting 10 seconds before starting training...\n--------------------------------")
    time.sleep(10)
    main()
