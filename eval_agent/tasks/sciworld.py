import json
import logging
from typing import Any, Iterable, List, Optional, Tuple

from eval_agent.tasks.base import Task

logger = logging.getLogger("agent_frame")


class SciWorldTask(Task):
    """ScienceWorld task instance."""
    
    task_name = "sciworld"
    
    def __init__(
        self,
        sub_task_name: str,
        variation_idx: int,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.sub_task_name = sub_task_name
        self.variation_idx = variation_idx
    
    @classmethod
    def load_tasks(
        cls,
        split: str,
        part_num: int,
        part_idx: int = -1,
        task_ids: Optional[List[Any]] = None,
    ):
        if split == 'train':
            task_idxs = json.load(open("eval_agent/data/sciworld/train_indices.json"))
        elif split == 'dev':
            task_idxs = json.load(open("eval_agent/data/sciworld/dev_indices.json"))
        elif split == 'test':
            task_idxs = json.load(open("eval_agent/data/sciworld/test_indices.json"))
        else:
            raise ValueError
        taskname2id = json.load(open("eval_agent/data/sciworld/taskname2id.json"))

        if task_ids is not None:
            logger.info(f"Loading {len(task_ids)} specific SciWorld tasks from task_ids list")

            # Build lookup from "<task_type_id>_<variation_idx>" -> (task_name, variation_idx)
            task_lookup = {}
            for task_name, variation_idx in task_idxs:
                sciworld_task_id = f"{taskname2id[task_name]}_{variation_idx}"
                task_lookup[sciworld_task_id] = (task_name, variation_idx)

            requested_ids = [str(task_id).strip() for task_id in task_ids]
            missing_ids = [task_id for task_id in requested_ids if task_id not in task_lookup]
            if missing_ids:
                preview = ", ".join(missing_ids[:5])
                raise ValueError(
                    f"Unknown SciWorld task ids: {preview}. "
                    f"Expected IDs in '<taskTypeId>_<variationIdx>' format."
                )

            selected_tasks = [(task_id, *task_lookup[task_id]) for task_id in requested_ids]

            def generator():
                for task_id, task_name, variation_idx in selected_tasks:
                    yield cls(
                        task_id=task_id,
                        sub_task_name=task_name,
                        variation_idx=variation_idx,
                    )

            return generator(), len(selected_tasks)

        if part_num == 1:
            task_idxs = task_idxs
        else:
            assert part_idx != -1
            part_len = len(task_idxs) // part_num + 1
            task_idxs = task_idxs[part_len * part_idx: part_len * (part_idx + 1)]
        N_TASKS = len(task_idxs)
        
        def generator():
            for item in task_idxs:
                task_name = item[0]
                variation_idx = item[1]
                yield cls(
                    task_id=f"{taskname2id[task_name]}_{variation_idx}",
                    sub_task_name=task_name,
                    variation_idx=variation_idx,
                )
                    
        return generator(), N_TASKS
    
