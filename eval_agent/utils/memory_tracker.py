"""
Memory tracker utility for collecting matched memory entries during evaluation.
"""
import json
import logging
from typing import List, Dict, Any, Set
from pathlib import Path

logger = logging.getLogger("agent_frame")


class MemoryTracker:
    """
    Singleton class to track which memory entries are matched during evaluation.
    """
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.matched_entries: List[Dict[str, Any]] = []
        self.matched_task_names: Set[str] = set()
        self.memory_data: List[Dict[str, Any]] = []

    def set_memory_data(self, memory_data: List[Dict[str, Any]]):
        """
        Set the full memory data for reference.

        Args:
            memory_data: List of all memory entries
        """
        self.memory_data = memory_data
        logger.info(f"MemoryTracker: Loaded {len(memory_data)} memory entries")

    def add_matched_entry(self, matched_task_name: str):
        """
        Add a matched memory entry to the tracker.

        Args:
            matched_task_name: The task name that was matched
        """
        if matched_task_name in self.matched_task_names:
            # Already tracked this entry
            return

        # Find the full entry from memory_data
        for entry in self.memory_data:
            if entry.get("task_name", "").lower() == matched_task_name.lower():
                self.matched_entries.append(entry)
                self.matched_task_names.add(matched_task_name)
                logger.info(f"MemoryTracker: Added matched entry for task '{matched_task_name}' "
                           f"(total: {len(self.matched_entries)})")
                break

    def save_subset(self, output_path: str):
        """
        Save the matched memory entries to a subset file.

        Args:
            output_path: Path to save the subset JSON file
        """
        if not self.matched_entries:
            logger.warning("MemoryTracker: No matched entries to save")
            return

        # Create parent directory if needed
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        # Save to JSON file
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.matched_entries, f, indent=2, ensure_ascii=False)

        logger.info(f"MemoryTracker: Saved {len(self.matched_entries)} matched entries to {output_path}")
        logger.info(f"MemoryTracker: Matched tasks: {sorted(self.matched_task_names)}")

    def reset(self):
        """Reset the tracker for a new evaluation run."""
        self.matched_entries = []
        self.matched_task_names = set()
        logger.info("MemoryTracker: Reset tracker")

    def get_stats(self) -> Dict[str, Any]:
        """
        Get statistics about matched entries.

        Returns:
            Dictionary with statistics
        """
        return {
            "total_memory_entries": len(self.memory_data),
            "matched_entries": len(self.matched_entries),
            "matched_task_names": sorted(self.matched_task_names),
            "coverage": len(self.matched_entries) / len(self.memory_data) if self.memory_data else 0.0
        }


def get_memory_tracker() -> MemoryTracker:
    """
    Get the singleton MemoryTracker instance.

    Returns:
        MemoryTracker instance
    """
    return MemoryTracker()
