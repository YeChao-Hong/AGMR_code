import json
import logging
from typing import Any, Iterable, List, Optional, Tuple

logger = logging.getLogger("agent_frame")

from eval_agent.tasks.base import Task


class WebShopTask(Task):
    task_name = "webshop"

    def __init__(
        self,
        session_id: str,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.session_id = session_id
    
    @classmethod
    def load_tasks(
        cls,
        split: str,
        part_num: int,
        part_idx: int = -1,
        task_ids: Optional[List[Any]] = None,
    ) -> Tuple[Iterable[Task], int]:
        if split == 'train':
            idxs = json.load(open("eval_agent/data/webshop/train_indices.json"))
        else:
            idxs = json.load(open("eval_agent/data/webshop/test_indices.json"))

        if task_ids is not None:
            logger.info(f"Loading {len(task_ids)} specific WebShop tasks from task_ids list")

            available_ids = {int(idx) for idx in idxs}
            selected_ids = [int(task_id) for task_id in task_ids]
            missing_ids = [task_id for task_id in selected_ids if task_id not in available_ids]
            if missing_ids:
                preview = ", ".join(str(task_id) for task_id in missing_ids[:5])
                raise ValueError(
                    f"Unknown WebShop task ids: {preview}. "
                    f"Expected IDs from the selected split indices."
                )

            def generator():
                for idx in selected_ids:
                    yield cls(
                        task_id=idx,
                        session_id=idx,
                    )

            return generator(), len(selected_ids)

        if part_num == 1:
            idxs = idxs
        else:
            assert part_idx != -1
            part_len = len(idxs) // part_num + 1
            idxs = idxs[part_len * part_idx: part_len * (part_idx + 1)]
        N_TASKS = len(idxs)
        def generator():
            for idx in idxs:
                session_id = idx
                yield cls(
                    task_id=idx,
                    session_id=session_id,
                )

        return generator(), N_TASKS
    
