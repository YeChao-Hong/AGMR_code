import json
import re
import logging
from typing import Optional, List, Dict, Any
from difflib import SequenceMatcher

logger = logging.getLogger("agent_frame")


def extract_task_name_from_observation(observation: str) -> Optional[str]:
    """
    Extract task name from the observation string.
    Example: "Your task is to: put a toiletpaper in toiletpaperhanger."
    Returns: "put a toiletpaper in toiletpaperhanger"
    """
    pattern = r"Your task is to:\s*(.+?)(?:\.|$)"
    match = re.search(pattern, observation, re.IGNORECASE)
    if match:
        return match.group(1).strip().lower()
    return None


def calculate_similarity(task1: str, task2: str) -> float:
    """
    Calculate similarity between two task strings using SequenceMatcher.
    Returns a value between 0 and 1, where 1 is identical.
    """
    return SequenceMatcher(None, task1.lower(), task2.lower()).ratio()


def normalize_task_name(task_name: str) -> str:
    """Normalize task name for robust exact matching."""
    return task_name.strip().lower().rstrip(".")


def find_trajectory_by_task_name(
    task_name: str,
    trajectory_data: List[Dict[str, Any]],
) -> tuple[Optional[str], Optional[str]]:
    """
    Find trajectory by exact task name match after normalization.
    Returns (cleaned_trajectory, matched_task_name).
    """
    normalized_target = normalize_task_name(task_name)

    for traj_entry in trajectory_data:
        candidate = normalize_task_name(traj_entry.get("task_name", ""))
        if candidate != normalized_target:
            continue

        trajectory = traj_entry.get("trajectory", "")
        cleaned_trajectory = remove_instruction_from_trajectory(trajectory)
        return cleaned_trajectory, candidate

    return None, None


def find_most_similar_trajectory(
    current_task: str,
    trajectory_data: List[Dict[str, Any]],
    threshold: float = 0.3,
    use_embedding: bool = False,
    embedding_model: str = "Qwen/Qwen3-Embedding-8B"
) -> tuple[Optional[str], Optional[str], Optional[float]]:
    """
    Find the most similar trajectory from the trajectory data based on task name.

    Args:
        current_task: The current task description (e.g., "put a toiletpaper in toiletpaperhanger")
        trajectory_data: List of trajectory dictionaries with 'task_name' and 'trajectory' keys
        threshold: Minimum similarity threshold (0-1) to consider a match
        use_embedding: Whether to use embedding-based similarity (default: False, uses SequenceMatcher)
        embedding_model: Model name for embeddings (only used if use_embedding=True)

    Returns:
        Tuple of (trajectory, matched_task_name, similarity) or (None, None, None) if no match found
    """
    if use_embedding:
        return _find_most_similar_trajectory_embedding(
            current_task, trajectory_data, threshold, embedding_model
        )
    else:
        return _find_most_similar_trajectory_sequence(
            current_task, trajectory_data, threshold
        )


def _find_most_similar_trajectory_sequence(
    current_task: str,
    trajectory_data: List[Dict[str, Any]],
    threshold: float = 0.3
) -> tuple[Optional[str], Optional[str], Optional[float]]:
    """
    Find the most similar trajectory using SequenceMatcher (string-based).
    Returns: (trajectory, matched_task_name, similarity)
    """
    best_match = None
    best_similarity = threshold
    best_task_name = None

    for traj_entry in trajectory_data:
        task_name = traj_entry.get("task_name", "").lower()
        similarity = calculate_similarity(current_task, task_name)

        if similarity > best_similarity:
            best_similarity = similarity
            best_match = traj_entry
            best_task_name = task_name

    if best_match is None:
        return None, None, None

    # Extract trajectory and remove the instruction prompt
    trajectory = best_match.get("trajectory", "")
    cleaned_trajectory = remove_instruction_from_trajectory(trajectory)
    return cleaned_trajectory, best_task_name, best_similarity


def _find_most_similar_trajectory_embedding(
    current_task: str,
    trajectory_data: List[Dict[str, Any]],
    threshold: float = 0.5,
    embedding_model: str = "Qwen/Qwen3-Embedding-8B"
) -> tuple[Optional[str], Optional[str], Optional[float]]:
    """
    Find the most similar trajectory using embedding-based similarity.
    Returns: (trajectory, matched_task_name, similarity)
    """
    try:
        from eval_agent.utils.embedding_matcher import get_embedding_matcher

        # Get or create embedding matcher
        matcher = get_embedding_matcher(model_name=embedding_model)

        # Extract all task names
        candidate_tasks = [traj.get("task_name", "") for traj in trajectory_data]

        # Find most similar
        best_idx, best_similarity = matcher.find_most_similar(
            current_task,
            candidate_tasks,
            threshold=threshold
        )

        if best_idx is None:
            return None, None, None

        matched_task_name = candidate_tasks[best_idx]
        logger.info(f"Matched '{current_task}' with '{matched_task_name}' (similarity: {best_similarity:.3f})")

        # Extract trajectory and remove the instruction prompt
        trajectory = trajectory_data[best_idx].get("trajectory", "")
        cleaned_trajectory = remove_instruction_from_trajectory(trajectory)
        return cleaned_trajectory, matched_task_name, best_similarity

    except Exception as e:
        logger.error(f"Error in embedding-based matching: {e}")
        logger.warning("Falling back to sequence-based matching")
        return _find_most_similar_trajectory_sequence(current_task, trajectory_data, threshold)


def remove_instruction_from_trajectory(trajectory: str) -> str:
    """
    Remove the instruction prompt from the trajectory.
    The instruction is typically at the beginning and ends with "[/INST] OK </s><s>[INST]"

    Args:
        trajectory: The full trajectory string including instruction

    Returns:
        The trajectory without the instruction prompt
    """
    # Find the end of the instruction prompt
    # Pattern: [/INST] OK </s><s>[INST] ... [/INST]
    # We want to keep everything after the first "[/INST] OK </s><s>[INST]"

    pattern = r"\[/INST\]\s*OK\s*</s><s>\[INST\]"
    match = re.search(pattern, trajectory)

    if match:
        # Get everything after the "OK" response
        start_idx = match.end()
        return trajectory[start_idx:].strip()

    return trajectory


def load_trajectory_data(trajectory_path: str) -> List[Dict[str, Any]]:
    """
    Load trajectory data from JSON file.

    Args:
        trajectory_path: Path to the trajectory JSON file

    Returns:
        List of trajectory dictionaries
    """
    with open(trajectory_path, 'r') as f:
        return json.load(f)


def format_memory_for_prompt(trajectory: str) -> str:
    """
    Format the trajectory as memory to be included in the prompt.

    Args:
        trajectory: The cleaned trajectory string

    Returns:
        Formatted memory string
    """
    return f"""Here is a relevant example from memory that may help you solve similar tasks:

{trajectory}

---

"""

# import json
# import re
# import logging
# from typing import Optional, List, Dict, Any
# from difflib import SequenceMatcher

# logger = logging.getLogger("agent_frame")


# def extract_task_name_from_observation(observation: str) -> Optional[str]:
#     """
#     Extract task name from the observation string.
#     Example: "Your task is to: put a toiletpaper in toiletpaperhanger."
#     Returns: "put a toiletpaper in toiletpaperhanger"
#     """
#     pattern = r"Your task is to:\s*(.+?)(?:\.|$)"
#     match = re.search(pattern, observation, re.IGNORECASE)
#     if match:
#         return match.group(1).strip().lower()
#     return None


# def calculate_similarity(task1: str, task2: str) -> float:
#     """
#     Calculate similarity between two task strings using SequenceMatcher.
#     Returns a value between 0 and 1, where 1 is identical.
#     """
#     return SequenceMatcher(None, task1.lower(), task2.lower()).ratio()


# def find_most_similar_trajectory(
#     current_task: str,
#     trajectory_data: List[Dict[str, Any]],
#     threshold: float = 0.3,
#     use_embedding: bool = False,
#     embedding_model: str = "Qwen/Qwen3-Embedding-8B",
#     current_observation: Optional[str] = None,
#     use_two_stage: bool = True,
#     top_k: int = 10
# ) -> tuple[Optional[str], Optional[str], Optional[float]]:
#     """
#     Find the most similar trajectory from the trajectory data.

#     Args:
#         current_task: The current task description (e.g., "put a toiletpaper in toiletpaperhanger")
#         trajectory_data: List of trajectory dictionaries with 'task_name', 'initial_observation', and 'trajectory' keys
#         threshold: Minimum similarity threshold (0-1) to consider a match
#         use_embedding: Whether to use embedding-based similarity (default: False, uses SequenceMatcher)
#         embedding_model: Model name for embeddings (only used if use_embedding=True)
#         current_observation: The current initial observation (for two-stage matching)
#         use_two_stage: Whether to use two-stage matching (task + observation)
#         top_k: Number of top candidates to select in stage 1 (for two-stage matching)

#     Returns:
#         Tuple of (trajectory, matched_task_name, similarity) or (None, None, None) if no match found
#     """
#     if use_two_stage and current_observation is not None:
#         return _find_most_similar_trajectory_two_stage(
#             current_task, current_observation, trajectory_data,
#             threshold, use_embedding, embedding_model, top_k
#         )
#     elif use_embedding:
#         return _find_most_similar_trajectory_embedding(
#             current_task, trajectory_data, threshold, embedding_model
#         )
#     else:
#         return _find_most_similar_trajectory_sequence(
#             current_task, trajectory_data, threshold
#         )


# def _find_most_similar_trajectory_sequence(
#     current_task: str,
#     trajectory_data: List[Dict[str, Any]],
#     threshold: float = 0.3
# ) -> tuple[Optional[str], Optional[str], Optional[float]]:
#     """
#     Find the most similar trajectory using SequenceMatcher (string-based).
#     Returns: (trajectory, matched_task_name, similarity)
#     """
#     best_match = None
#     best_similarity = threshold
#     best_task_name = None

#     for traj_entry in trajectory_data:
#         task_name = traj_entry.get("task_name", "").lower()
#         similarity = calculate_similarity(current_task, task_name)

#         if similarity > best_similarity:
#             best_similarity = similarity
#             best_match = traj_entry
#             best_task_name = task_name

#     if best_match is None:
#         return None, None, None

#     # Extract trajectory and remove the instruction prompt
#     trajectory = best_match.get("trajectory", "")
#     cleaned_trajectory = remove_instruction_from_trajectory(trajectory)
#     return cleaned_trajectory, best_task_name, best_similarity


# def _find_most_similar_trajectory_embedding(
#     current_task: str,
#     trajectory_data: List[Dict[str, Any]],
#     threshold: float = 0.5,
#     embedding_model: str = "Qwen/Qwen3-Embedding-8B"
# ) -> tuple[Optional[str], Optional[str], Optional[float]]:
#     """
#     Find the most similar trajectory using embedding-based similarity.
#     Returns: (trajectory, matched_task_name, similarity)
#     """
#     try:
#         from eval_agent.utils.embedding_matcher import get_embedding_matcher

#         # Get or create embedding matcher
#         matcher = get_embedding_matcher(model_name=embedding_model)

#         # Extract all task names
#         candidate_tasks = [traj.get("task_name", "") for traj in trajectory_data]

#         # Find most similar
#         best_idx, best_similarity = matcher.find_most_similar(
#             current_task,
#             candidate_tasks,
#             threshold=threshold
#         )

#         if best_idx is None:
#             return None, None, None

#         matched_task_name = candidate_tasks[best_idx]
#         logger.info(f"Matched '{current_task}' with '{matched_task_name}' (similarity: {best_similarity:.3f})")

#         # Extract trajectory and remove the instruction prompt
#         trajectory = trajectory_data[best_idx].get("trajectory", "")
#         cleaned_trajectory = remove_instruction_from_trajectory(trajectory)
#         return cleaned_trajectory, matched_task_name, best_similarity

#     except Exception as e:
#         logger.error(f"Error in embedding-based matching: {e}")
#         logger.warning("Falling back to sequence-based matching")
#         return _find_most_similar_trajectory_sequence(current_task, trajectory_data, threshold)


# def _find_most_similar_trajectory_two_stage(
#     current_task: str,
#     current_observation: str,
#     trajectory_data: List[Dict[str, Any]],
#     threshold: float = 0.3,
#     use_embedding: bool = False,
#     embedding_model: str = "Qwen/Qwen3-Embedding-8B",
#     top_k: int = 10
# ) -> tuple[Optional[str], Optional[str], Optional[float]]:
#     """
#     Two-stage matching: first select top-k by task name, then match by initial observation.

#     Stage 1: Select top-k trajectories with highest task name similarity
#     Stage 2: Among top-k, find the one with most similar initial observation

#     Args:
#         current_task: Current task description
#         current_observation: Current initial observation (full observation text)
#         trajectory_data: List of all trajectory dictionaries (must have 'initial_observation' field)
#         threshold: Minimum task similarity threshold for stage 1
#         use_embedding: Whether to use embedding-based similarity
#         embedding_model: Model name for embeddings
#         top_k: Number of top candidates to select in stage 1

#     Returns:
#         Tuple of (trajectory, matched_task_name, combined_similarity) or (None, None, None)
#     """
#     logger.info(f"Two-stage matching: threshold={threshold}, top_k={top_k}")

#     # Stage 1: Select top-k by task name similarity
#     if use_embedding:
#         candidates = _filter_by_task_embedding(
#             current_task, trajectory_data, threshold, embedding_model
#         )
#     else:
#         candidates = _filter_by_task_sequence(
#             current_task, trajectory_data, threshold
#         )

#     if not candidates:
#         logger.info(f"No candidates found with task similarity >= {threshold}")
#         return None, None, None

#     # Sort by task similarity and take top-k
#     candidates = sorted(candidates, key=lambda x: x[1], reverse=True)[:top_k]
#     logger.info(f"Stage 1: Selected top-{len(candidates)} candidates (task similarities: "
#                 f"{[f'{sim:.3f}' for _, sim in candidates[:3]]}...)")

#     # Stage 2: Match by initial observation similarity
#     best_match = None
#     best_obs_similarity = 0.0
#     best_task_similarity = 0.0
#     best_task_name = None

#     if use_embedding:
#         # Use embedding-based initial observation matching
#         try:
#             from eval_agent.utils.embedding_matcher import get_embedding_matcher
#             matcher = get_embedding_matcher(model_name=embedding_model)

#             # Extract initial observations from all candidates
#             candidate_obs = []
#             valid_candidates = []

#             for traj_entry, task_sim in candidates:
#                 initial_obs = traj_entry.get("initial_observation", "")
#                 if initial_obs:
#                     candidate_obs.append(initial_obs)
#                     valid_candidates.append((traj_entry, task_sim))

#             if not candidate_obs:
#                 logger.warning("No valid initial observations found in candidates")
#                 return None, None, None

#             # Find most similar initial observation
#             best_idx, obs_similarity = matcher.find_most_similar(
#                 current_observation,
#                 candidate_obs,
#                 threshold=0.0  # No threshold for stage 2, just find the best
#             )

#             if best_idx is not None:
#                 best_match, best_task_similarity = valid_candidates[best_idx]
#                 best_obs_similarity = obs_similarity
#                 best_task_name = best_match.get("task_name", "")

#         except Exception as e:
#             logger.error(f"Error in embedding-based observation matching: {e}")
#             # Fall back to sequence-based observation matching
#             use_embedding = False

#     if not use_embedding:
#         # Use sequence-based initial observation matching
#         for traj_entry, task_sim in candidates:
#             initial_obs = traj_entry.get("initial_observation", "")

#             if initial_obs:
#                 obs_similarity = calculate_similarity(current_observation, initial_obs)

#                 if obs_similarity > best_obs_similarity:
#                     best_obs_similarity = obs_similarity
#                     best_match = traj_entry
#                     best_task_similarity = task_sim
#                     best_task_name = traj_entry.get("task_name", "")

#     if best_match is None:
#         logger.info("No match found with valid initial observation")
#         return None, None, None

#     # Combined similarity (weighted average: 40% task, 60% observation)
#     combined_similarity = 0.4 * best_task_similarity + 0.6 * best_obs_similarity

#     logger.info(f"Stage 2: Best match - Task: '{best_task_name}' "
#                 f"(task_sim: {best_task_similarity:.3f}, obs_sim: {best_obs_similarity:.3f}, "
#                 f"combined: {combined_similarity:.3f})")

#     # Extract trajectory and remove the instruction prompt
#     trajectory = best_match.get("trajectory", "")
#     cleaned_trajectory = remove_instruction_from_trajectory(trajectory)
#     return cleaned_trajectory, best_task_name, combined_similarity


# def _filter_by_task_sequence(
#     current_task: str,
#     trajectory_data: List[Dict[str, Any]],
#     threshold: float
# ) -> List[tuple[Dict[str, Any], float]]:
#     """
#     Filter trajectories by task name similarity using SequenceMatcher.
#     Returns list of (trajectory_entry, similarity) tuples.
#     """
#     candidates = []
#     for traj_entry in trajectory_data:
#         task_name = traj_entry.get("task_name", "").lower()
#         similarity = calculate_similarity(current_task, task_name)

#         if similarity >= threshold:
#             candidates.append((traj_entry, similarity))

#     return candidates


# def _filter_by_task_embedding(
#     current_task: str,
#     trajectory_data: List[Dict[str, Any]],
#     threshold: float,
#     embedding_model: str
# ) -> List[tuple[Dict[str, Any], float]]:
#     """
#     Filter trajectories by task name similarity using embeddings.
#     Returns list of (trajectory_entry, similarity) tuples.
#     """
#     try:
#         from eval_agent.utils.embedding_matcher import get_embedding_matcher

#         matcher = get_embedding_matcher(model_name=embedding_model)

#         # Extract all task names
#         candidate_tasks = [traj.get("task_name", "") for traj in trajectory_data]

#         # Encode all at once for efficiency
#         query_embedding = matcher.encode([current_task])[0]
#         candidate_embeddings = matcher.encode(candidate_tasks)

#         # Compute all similarities
#         candidates = []
#         for i, (traj_entry, candidate_emb) in enumerate(zip(trajectory_data, candidate_embeddings)):
#             similarity = matcher.compute_similarity(query_embedding, candidate_emb)

#             if similarity >= threshold:
#                 candidates.append((traj_entry, similarity))

#         return candidates

#     except Exception as e:
#         logger.error(f"Error in embedding-based task filtering: {e}")
#         logger.warning("Falling back to sequence-based filtering")
#         return _filter_by_task_sequence(current_task, trajectory_data, threshold)


# def remove_instruction_from_trajectory(trajectory: str) -> str:
#     """
#     Remove the instruction prompt from the trajectory.
#     The instruction is typically at the beginning and ends with "[/INST] OK </s><s>[INST]"

#     Args:
#         trajectory: The full trajectory string including instruction

#     Returns:
#         The trajectory without the instruction prompt
#     """
#     # Find the end of the instruction prompt
#     # Pattern: [/INST] OK </s><s>[INST] ... [/INST]
#     # We want to keep everything after the first "[/INST] OK </s><s>[INST]"

#     pattern = r"\[/INST\]\s*OK\s*</s><s>\[INST\]"
#     match = re.search(pattern, trajectory)

#     if match:
#         # Get everything after the "OK" response
#         start_idx = match.end()
#         return trajectory[start_idx:].strip()

#     return trajectory


# def load_trajectory_data(trajectory_path: str) -> List[Dict[str, Any]]:
#     """
#     Load trajectory data from JSON file.

#     Args:
#         trajectory_path: Path to the trajectory JSON file

#     Returns:
#         List of trajectory dictionaries
#     """
#     with open(trajectory_path, 'r') as f:
#         return json.load(f)


# def format_memory_for_prompt(trajectory: str) -> str:
#     """
#     Format the trajectory as memory to be included in the prompt.

#     Args:
#         trajectory: The cleaned trajectory string

#     Returns:
#         Formatted memory string
#     """
#     return f"""Here is a relevant example from memory that may help you solve similar tasks:

# {trajectory}

# ---

# """
