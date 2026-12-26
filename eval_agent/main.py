import os
import re
import csv
import json
import logging
import pathlib
import argparse
from typing import List, Dict, Any, Optional, Tuple
from tqdm import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm
from colorama import Fore

import eval_agent.tasks as tasks
import eval_agent.agents as agents
import eval_agent.envs as envs
from eval_agent.utils.datatypes import State
from eval_agent.utils.trajectory_updater import (
    extract_task_trajectory,
    extract_task_description,
    extract_memory_trajectory,
    extract_agent_action_trajectory,
    extract_expert_trajectory_for_analysis,
    segment_memory_trajectory,
    build_analysis_prompt,
    build_success_analysis_prompt,
    build_failure_analysis_prompt,
    parse_analysis_response,
    parse_success_analysis_response,
    parse_failure_analysis_response,
    build_erroneous_step_context,
    build_modification_prompt,
    build_success_modification_prompt,
    build_failure_modification_prompt,
    parse_modification_response,
    parse_delete_segments,
    apply_modifications_to_memory,
    update_trajectory_file,
    update_original_memory_file,
    find_expert_segment_index,
    save_memory_update_conversation,
    get_memory_simplest_path,
    get_memory_simplified_segments_path,
    is_memory_simplest,
    record_memory_simplest,
    record_simplified_segment_indices,
)


logger = logging.getLogger("agent_frame")


def is_success_for_task(state: State, task: tasks.Task) -> bool:
    """
    Task-specific success definition.

    - SciWorldTask: reward >= 0.5 AND success == True is considered success.
    - Other tasks: fall back to the original boolean success flag.
    """
    try:
        from eval_agent.tasks import SciWorldTask  # local import to avoid cycles at module import time
    except Exception:
        SciWorldTask = None  # type: ignore

    if 'SciWorldTask' in locals() and isinstance(task, SciWorldTask):
        try:
            reward_ok = (state.reward is not None) and (state.reward >= 0.5)
            return reward_ok and bool(state.success)
        except AttributeError:
            return False

    return bool(state.success)


def resolve_memory_matched_task(state: State, output_path: str, task_id: str) -> Optional[str]:
    matched_task = getattr(state, "memory_matched_task", None)
    if matched_task:
        return matched_task

    if output_path and task_id:
        candidate_path = os.path.join(output_path, f"{task_id}.json")
        try:
            with open(candidate_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data.get("meta", {}).get("memory_matched_task")
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return None

    return None


def parse_task_id(task_id_raw: str) -> Any:
    """
    Parse a task ID token from CLI files.

    Supported formats:
    - Integer ID: "123" -> 123
    - Composite ID: "10_425" -> "10_425" (used by SciWorld)
    """
    task_id_raw = task_id_raw.strip()
    if re.fullmatch(r"\d+", task_id_raw):
        return int(task_id_raw)
    if re.fullmatch(r"\d+_\d+", task_id_raw):
        return task_id_raw
    raise ValueError(f"Unsupported task id format: {task_id_raw}")


def load_task_ids_or_csv_plan(task_ids_file: str) -> Tuple[Optional[List[Any]], Optional[List[Dict[str, Any]]]]:
    """
    Load task selection from JSON list or CSV execution plan.

    Returns:
        (task_ids, csv_plan)
        - JSON mode: (task_ids, None)
        - CSV mode: (None, csv_plan)
    """
    ext = os.path.splitext(task_ids_file)[1].lower()

    if ext == ".csv":
        csv_plan: List[Dict[str, Any]] = []
        with open(task_ids_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            for row_idx, row in enumerate(reader):
                if not row:
                    continue
                forced_memory_task = row[0].strip()
                if not forced_memory_task:
                    continue

                for col_idx, raw_task_id in enumerate(row[1:], start=1):
                    raw_task_id = raw_task_id.strip()
                    if not raw_task_id:
                        continue
                    try:
                        task_id = parse_task_id(raw_task_id)
                    except ValueError:
                        if row_idx == 0:
                            # Allow one header row in CSV files.
                            continue
                        raise ValueError(
                            f"Invalid task id '{raw_task_id}' in CSV {task_ids_file} "
                            f"(row={row_idx + 1}, col={col_idx + 1})"
                        )

                    csv_plan.append({
                        "run_id": f"r{row_idx:04d}_c{col_idx:02d}_t{task_id}",
                        "task_id": task_id,
                        "forced_memory_task": forced_memory_task,
                        "row_idx": row_idx,
                        "col_idx": col_idx,
                    })

        if not csv_plan:
            raise ValueError(f"No valid task entries found in CSV file: {task_ids_file}")

        logger.info(f"Loaded CSV execution plan with {len(csv_plan)} runs from {task_ids_file}")
        return None, csv_plan

    with open(task_ids_file, 'r', encoding='utf-8') as f:
        raw_task_ids = json.load(f)

    if not isinstance(raw_task_ids, list):
        raise ValueError(f"task_ids_file must contain a JSON list, got {type(raw_task_ids)}")

    task_ids: List[Any] = []
    for idx, item in enumerate(raw_task_ids):
        try:
            if isinstance(item, str):
                task_ids.append(parse_task_id(item))
            else:
                task_ids.append(int(item))
        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid task id at index {idx} in {task_ids_file}: {item}"
            )

    logger.info(f"Loaded {len(task_ids)} task IDs from {task_ids_file}")
    return task_ids, None


def create_update_agent(args: argparse.Namespace) -> agents.LMAgent:
    """
    Create an agent for trajectory updates based on configuration.

    Args:
        args: Command line arguments

    Returns:
        An LMAgent instance (either local or API-based), or None for local mode
    """
    if args.update_agent_type == "api":
        # Validate required API parameters
        if not args.update_api_key:
            raise ValueError("--update_api_key is required when --update_agent_type=api")
        if not args.update_api_base:
            raise ValueError("--update_api_base is required when --update_agent_type=api")
        if not args.update_model_name:
            raise ValueError("--update_model_name is required when --update_agent_type=api")

        # Create API-based agent configuration
        api_config = {
            "model_name": args.update_model_name,
            "api_key": args.update_api_key,
            "api_base": args.update_api_base,
            "temperature": args.update_temperature,
        }
        if args.update_max_tokens is not None:
            api_config["max_tokens"] = args.update_max_tokens
        extra_body = {}
        if args.update_thinking:
            extra_body["thinking"] = True
            if args.update_thinking_level:
                extra_body["thinking_level"] = args.update_thinking_level
                # Also pass OpenAI-compatible reasoning knob for providers routing Gemini.
                api_config["reasoning_effort"] = args.update_thinking_level
        if extra_body:
            api_config["extra_body"] = extra_body
        # Update agent does not need action parsing; avoid provider stop truncation
        api_config["disable_stop"] = True

        logger.info(f"Creating API-based update agent with model: {args.update_model_name}")
        if args.update_thinking:
            logger.info(
                "Update agent thinking config: reasoning_effort=%s, extra_body=%s",
                api_config.get("reasoning_effort"),
                json.dumps(extra_body, ensure_ascii=False),
            )
        return agents.APILMAgent(api_config)
    else:
        # Return None to indicate using the local agent
        logger.info("Using local agent for trajectory updates")
        return None


def update_memory_trajectory(
    task_id: str,
    state: State,
    agent: agents.LMAgent,
    output_path: str,
    args: argparse.Namespace,
    saved_conversations: List[Dict[str, str]] = None,
    task: tasks.Task = None,
    env_config: Dict[str, Any] = None,
    update_agent: agents.LMAgent = None,
) -> bool:
    """
    Perform memory trajectory update based on task execution results.

    This function:
    1. Extracts task trajectory and memory segments
    2. Asks LLM to analyze and identify segments to enhance/simplify
    3. Asks LLM to modify the identified segments
    4. Validates the updated memory by re-executing the task
    5. Only commits changes if validation succeeds
    6. Retries update/validation up to 3 times using re-execution data

    Args:
        task_id: The task ID
        state: The completed task state
        agent: The LLM agent used for task execution
        output_path: Path to output directory
        args: Command line arguments
        saved_conversations: Pre-saved conversations dict (to avoid re-calling to_dict())
        task: The task object (needed for re-execution)
        env_config: Environment configuration (needed for re-execution)
        update_agent: Optional separate agent for trajectory updates (if None, uses the main agent)

    Returns:
        True if memory was successfully updated and validated, False otherwise
    """
    matched_task = resolve_memory_matched_task(state, output_path, str(task_id))
    if is_success_for_task(state, task) and matched_task:
        simplest_path = get_memory_simplest_path(args.memory_path)
        if is_memory_simplest(simplest_path, matched_task):
            logger.info(
                f"\n{Fore.YELLOW}Memory '{matched_task}' already marked simplest. "
                f"Skipping update for task {task_id}.{Fore.RESET}\n"
            )
            return False

    logger.info(f"\n{Fore.CYAN}=== Starting Memory Trajectory Update for Task {task_id} ==={Fore.RESET}\n")

    # Use update_agent if provided, otherwise use the main agent
    active_agent = update_agent if update_agent is not None else agent

    # Log which agent is being used
    if update_agent is not None:
        logger.info(f"{Fore.YELLOW}Using separate API-based agent for trajectory updates{Fore.RESET}")
    else:
        logger.info(f"{Fore.YELLOW}Using local agent for trajectory updates{Fore.RESET}")

    # Disable attention tracking during memory update (only for local agent)
    original_attention_state = getattr(agent, 'enable_attention_tracking', False)
    original_per_head_vectors = None
    if hasattr(agent, 'get_per_head_attention_vectors'):
        try:
            original_per_head_vectors = list(agent.get_per_head_attention_vectors() or [])
        except Exception:
            original_per_head_vectors = None

    def restore_tracking_state():
        if hasattr(agent, 'enable_attention_tracking'):
            agent.enable_attention_tracking = original_attention_state
        if original_per_head_vectors is not None and hasattr(agent, 'per_head_attention_vectors'):
            agent.per_head_attention_vectors = original_per_head_vectors

    if hasattr(agent, 'enable_attention_tracking'):
        agent.enable_attention_tracking = False

    # Retry update/validation using re-execution data
    # If the original task was successful, only allow a single update attempt.
    # On validation failure, revert to original memory without retrying.
    # For SciWorld tasks, success is defined by: reward >= 0.5 and success == True.
    initial_task_success = is_success_for_task(state, task)
    max_update_attempts = 1 if initial_task_success else 3
    current_state = state
    current_conversations = saved_conversations if saved_conversations is not None else state.to_dict()["conversations"]

    # Cache the original reward for SciWorld retention decisions after re-execution.
    # - Initial success branch: keep only if validation reward does not decrease.
    # - Initial failure branch: keep-on-improvement fallback may apply (> 0.3).
    original_reward = state.reward if state.reward is not None else 0.0
    try:
        from eval_agent.tasks import SciWorldTask  # local import
    except Exception:
        SciWorldTask = None  # type: ignore
    is_sciworld_task = (SciWorldTask is not None) and isinstance(task, SciWorldTask)

    import shutil
    backup_path = args.memory_path + ".backup"
    backup_created = False

    def create_backup() -> bool:
        nonlocal backup_created
        if backup_created:
            return True
        try:
            shutil.copy2(args.memory_path, backup_path)
            logger.info(f"Created backup of memory file: {backup_path}")
            backup_created = True
            return True
        except Exception as e:
            logger.error(f"Failed to create backup: {e}")
            return False

    def restore_backup():
        nonlocal backup_created
        if not backup_created:
            return
        try:
            shutil.copy2(backup_path, args.memory_path)
            os.remove(backup_path)
            logger.info(f"Restored original memory file from backup")
        except Exception as e:
            logger.error(f"Failed to restore from backup: {e}")
        backup_created = False

    def remove_backup():
        nonlocal backup_created
        if not backup_created:
            return
        try:
            os.remove(backup_path)
        except FileNotFoundError:
            pass
        except Exception as e:
            logger.error(f"Failed to remove backup file: {e}")
        backup_created = False

    try:
        if task is None or env_config is None:
            logger.error("Cannot validate updated memory: task or env_config is None")
            return False

        for attempt in range(1, max_update_attempts + 1):
            logger.info(f"\n{Fore.CYAN}=== Update Attempt {attempt}/{max_update_attempts} for Task {task_id} ==={Fore.RESET}\n")

            state = current_state
            conversations = current_conversations

            # Step 1: Extract task trajectory
            task_trajectory = extract_task_trajectory(conversations)
            logger.info(f"Extracted task trajectory")

            # Extract task description for modification prompt
            task_description = extract_task_description(conversations)
            if task_description:
                logger.info(f"Extracted task description: {task_description}")
            else:
                logger.warning("Could not extract task description")

            # Step 2: Extract and segment memory trajectory
            first_human_value = conversations[0]["value"] if conversations else ""
            memory_trajectory = extract_memory_trajectory(first_human_value)

            if not memory_trajectory:
                logger.warning("No memory trajectory found in the first human message. Skipping update.")
                if backup_created:
                    restore_backup()
                return False

            segments, memory_segments_text = segment_memory_trajectory(
                first_human_value,
                task_name=getattr(task, "task_name", args.exp_config),
            )
            prompt_task_name = getattr(task, "task_name", args.exp_config)
            logger.info(f"Segmented memory trajectory into {len(segments)} segments")

            # Step 2.5: Calculate attention scores from normed_attention_matrix
            max_attention_scores = {}
            avg_attention_scores = {}
            if hasattr(state, 'normed_attention_matrix') and state.normed_attention_matrix:
                normed_matrix = state.normed_attention_matrix
                logger.info(f"Found normed_attention_matrix with {len(normed_matrix)} steps")

                # Calculate max and average attention score for each segment across all steps
                # normed_matrix shape: [step_num, segment_num]
                num_segments = len(segments)

                for seg_idx in range(num_segments):
                    max_score = 0.0
                    sum_score = 0.0
                    count = 0
                    for step_scores in normed_matrix:
                        if seg_idx < len(step_scores):
                            score = step_scores[seg_idx]
                            max_score = max(max_score, score)
                            sum_score += score
                            count += 1
                    max_attention_scores[seg_idx] = max_score
                    avg_attention_scores[seg_idx] = sum_score / count if count > 0 else 0.0

                logger.info(f"Calculated max and avg attention scores for {len(max_attention_scores)} segments")
            else:
                logger.warning("No normed_attention_matrix found in state. Cannot calculate attention scores.")
                if backup_created:
                    restore_backup()
                return False

            # Step 3: Build analysis prompt based on success/failure
            success_for_update = is_success_for_task(state, task)
            if success_for_update:
                # For successful tasks: use the new redundancy analysis pipeline
                logger.info(f"\n{Fore.YELLOW}=== Using Success Redundancy Analysis Pipeline ==={Fore.RESET}")

                # Extract agent action trajectory
                agent_trajectory = extract_agent_action_trajectory(conversations)

                # Build success analysis prompt
                success_analysis_prompt = build_success_analysis_prompt(
                    agent_trajectory,
                    segments,
                    task_name=prompt_task_name,
                )

                logger.info(f"\n{Fore.YELLOW}=== Sending Success Analysis Prompt to LLM ==={Fore.RESET}")
                logger.info(f"Task success: {state.success}")
                logger.info(f"\n{Fore.CYAN}[Success Analysis Prompt]{Fore.RESET}")
                logger.info(f"{success_analysis_prompt}")
                logger.info(f"{Fore.CYAN}{'='*80}{Fore.RESET}\n")

                success_analysis_messages = [{"role": "user", "content": success_analysis_prompt}]

                try:
                    success_analysis_response = active_agent(success_analysis_messages)
                    logger.info(f"\n{Fore.GREEN}=== LLM Success Analysis Response ==={Fore.RESET}")
                    logger.info(success_analysis_response)
                except Exception as e:
                    logger.error(f"Failed to get success analysis response from LLM: {e}")
                    if backup_created:
                        restore_backup()
                    return False

                redundant_indices = parse_success_analysis_response(success_analysis_response)
                logger.info(f"Redundant segments identified: {redundant_indices}")

                if not redundant_indices:
                    if re.search(r'Segment Indices:\s*\[\s*\]', success_analysis_response, re.IGNORECASE):
                        record_task = matched_task or resolve_memory_matched_task(state, output_path, str(task_id))
                        if record_task:
                            simplest_path = get_memory_simplest_path(args.memory_path)
                            if record_memory_simplest(
                                simplest_path,
                                record_task,
                                task_id=str(task_id),
                                reason="segment_indices_empty"
                            ):
                                logger.info(
                                    f"Recorded memory '{record_task}' as simplest in {simplest_path}"
                                )
                        else:
                            logger.warning(
                                "No memory_matched_task found; cannot record simplest memory status."
                            )
                    logger.warning("No redundant segments identified. Skipping update.")
                    # Save conversation even though no redundant segments were found
                    if args.save_update_conv:
                        conv_dir = os.path.join(output_path, "conv")
                        conv_file = os.path.join(conv_dir, f"{task_id}.txt")
                        save_memory_update_conversation(
                            output_path=conv_file,
                            task_id=task_id,
                            analysis_prompt=success_analysis_prompt,
                            analysis_response=success_analysis_response,
                            modification_prompt="N/A - No redundant segments identified",
                            modification_response="N/A - Skipped modification stage",
                            success=True
                        )
                    if backup_created:
                        restore_backup()
                    return False

                # Build success modification prompt with attention scores
                modification_prompt = build_success_modification_prompt(
                    segments=segments,
                    redundant_indices=redundant_indices,
                    max_attention_scores=max_attention_scores,
                    avg_attention_scores=avg_attention_scores,
                    redundancy_analysis=success_analysis_response,
                    task_name=prompt_task_name,
                    task_id=task_id,
                    memory_path=args.memory_path,
                )

                if (
                    "sciworld" in (prompt_task_name or "").lower()
                    and "(No segment selected for simplification.)" in modification_prompt
                ):
                    logger.info(
                        "No SciWorld segments remain after final attention filtering. "
                        "Skipping modification LLM call."
                    )
                    if args.save_update_conv:
                        conv_dir = os.path.join(output_path, "conv")
                        conv_file = os.path.join(conv_dir, f"{task_id}.txt")
                        save_memory_update_conversation(
                            output_path=conv_file,
                            task_id=task_id,
                            analysis_prompt=success_analysis_prompt,
                            analysis_response=success_analysis_response,
                            modification_prompt=modification_prompt,
                            modification_response="SKIPPED: No segment selected after final attention filtering",
                            success=True
                        )
                    if backup_created:
                        restore_backup()
                    return False

                logger.info(f"\n{Fore.YELLOW}=== Sending Success Modification Prompt to LLM ==={Fore.RESET}")
                logger.info(f"\n{Fore.CYAN}[Success Modification Prompt]{Fore.RESET}")
                logger.info(f"{modification_prompt}")
                logger.info(f"{Fore.CYAN}{'='*80}{Fore.RESET}\n")

                modification_messages = [{"role": "user", "content": modification_prompt}]

                try:
                    modification_response = active_agent(modification_messages)
                    logger.info(f"\n{Fore.GREEN}=== LLM Modification Response ==={Fore.RESET}")
                    logger.info(modification_response)
                except Exception as e:
                    logger.error(f"Failed to get modification response from LLM: {e}")
                    # Save conversation even if modification failed (if we have analysis response)
                    if args.save_update_conv and 'success_analysis_response' in locals():
                        conv_dir = os.path.join(output_path, "conv")
                        conv_file = os.path.join(conv_dir, f"{task_id}.txt")
                        save_memory_update_conversation(
                            output_path=conv_file,
                            task_id=task_id,
                            analysis_prompt=success_analysis_prompt,
                            analysis_response=success_analysis_response,
                            modification_prompt=modification_prompt,
                            modification_response=f"ERROR: {e}",
                            success=True
                        )
                    if backup_created:
                        restore_backup()
                    return False

                # Save conversation immediately after getting both responses
                if args.save_update_conv:
                    conv_dir = os.path.join(output_path, "conv")
                    conv_file = os.path.join(conv_dir, f"{task_id}.txt")
                    save_memory_update_conversation(
                        output_path=conv_file,
                        task_id=task_id,
                        analysis_prompt=success_analysis_prompt,
                        analysis_response=success_analysis_response,
                        modification_prompt=modification_prompt,
                        modification_response=modification_response,
                        success=True
                    )

                # Parse modification response
                modifications = parse_modification_response(modification_response)
                delete_indices = parse_delete_segments(modification_response)
                if delete_indices:
                    # Deduplicate while preserving order
                    delete_indices = list(dict.fromkeys(delete_indices))
                logger.info(f"Parsed {len(modifications)} segment modifications")
                if delete_indices:
                    logger.info(f"Parsed {len(delete_indices)} segment deletions")

                if not modifications and not delete_indices:
                    logger.warning("No modifications parsed from LLM response. Skipping update.")
                    if backup_created:
                        restore_backup()
                    return False

                # For success case, all modifications are simplifications or post-deletion fixes
                simplify_indices = [idx for idx in modifications.keys() if idx not in delete_indices]
                enhance_indices = []

                # Apply modifications to memory trajectory
                modified_memory = apply_modifications_to_memory(
                    memory_trajectory,
                    segments,
                    modifications,
                    simplify_indices,
                    enhance_indices,
                    delete_indices
                )

                logger.info(f"Applied {len(simplify_indices)} modifications to memory trajectory (success case)")
                if delete_indices:
                    logger.info(f"Deleted {len(delete_indices)} segments from memory trajectory (success case)")

            else:
                # For failed tasks: use the new failure analysis pipeline
                logger.info(f"\n{Fore.YELLOW}=== Using Failure Analysis Pipeline ==={Fore.RESET}")

                # Extract agent action trajectory and expert trajectory
                agent_trajectory = extract_agent_action_trajectory(conversations)
                expert_trajectory = extract_expert_trajectory_for_analysis(first_human_value)

                if not expert_trajectory:
                    logger.warning("No expert trajectory found. Cannot perform failure analysis. Skipping update.")
                    if backup_created:
                        restore_backup()
                    return False

                # Build failure analysis prompt
                failure_analysis_prompt = build_failure_analysis_prompt(
                    agent_trajectory,
                    expert_trajectory,
                    task_name=prompt_task_name,
                )

                logger.info(f"\n{Fore.YELLOW}=== Sending Failure Analysis Prompt to LLM ==={Fore.RESET}")
                logger.info(f"\n{Fore.CYAN}[Failure Analysis Prompt]{Fore.RESET}")
                logger.info(f"{failure_analysis_prompt}")  # Log complete prompt
                logger.info(f"{Fore.CYAN}{'='*80}{Fore.RESET}\n")

                failure_analysis_messages = [{"role": "user", "content": failure_analysis_prompt}]

                try:
                    failure_analysis_response = active_agent(failure_analysis_messages)
                    logger.info(f"\n{Fore.GREEN}=== LLM Failure Analysis Response ==={Fore.RESET}")
                    logger.info(failure_analysis_response)
                except Exception as e:
                    logger.error(f"Failed to get failure analysis response from LLM: {e}")
                    if backup_created:
                        restore_backup()
                    return False

                # Special case: object not found in analysis response -> skip modification and memory update
                if re.search(r'\bObject not found\b', failure_analysis_response, re.IGNORECASE):
                    logger.warning("Failure analysis returned 'Object not found'. Skipping modification and memory update.")
                    if args.save_update_conv:
                        conv_dir = os.path.join(output_path, "conv")
                        conv_file = os.path.join(conv_dir, f"{task_id}.txt")
                        save_memory_update_conversation(
                            output_path=conv_file,
                            task_id=task_id,
                            analysis_prompt=failure_analysis_prompt,
                            analysis_response=failure_analysis_response,
                            modification_prompt="",
                            modification_response="SKIPPED: Object not found",
                            success=False
                        )
                    if backup_created:
                        restore_backup()
                    return False

                # Parse failure analysis response
                failure_analysis = parse_failure_analysis_response(failure_analysis_response)
                logger.info(f"Parsed failure analysis:")
                logger.info(f"  Erroneous thought: {failure_analysis['erroneous_thought']}")
                logger.info(f"  Erroneous action: {failure_analysis['erroneous_action']}")
                logger.info(f"  Referenced thought: {failure_analysis['referenced_thought']}")
                logger.info(f"  Referenced action: {failure_analysis['referenced_action']}")

                # Find the expert segment index that contains both the referenced thought and action
                expert_segment_idx = find_expert_segment_index(
                    segments,
                    failure_analysis['referenced_thought'],
                    failure_analysis['referenced_action']
                )
                if expert_segment_idx == -1:
                    logger.warning(f"Could not find expert segment containing both thought and action")
                    logger.warning(f"  Referenced thought: {failure_analysis['referenced_thought']}")
                    logger.warning(f"  Referenced action: {failure_analysis['referenced_action']}")
                    logger.warning("Falling back to highest attention segment")
                    # Fallback: use the segment with highest attention
                    expert_segment_idx = max(max_attention_scores.items(), key=lambda x: x[1])[0]

                logger.info(f"Expert segment index: {expert_segment_idx}")

                # Find the erroneous step index by matching both erroneous thought and action in agent trajectory
                erroneous_step_idx = -1
                erroneous_thought = failure_analysis['erroneous_thought'].strip()
                erroneous_action = failure_analysis['erroneous_action'].strip()

                # Parse agent trajectory to extract individual thoughts and actions
                agent_steps = []
                for i, conv in enumerate(conversations):
                    if conv.get("from") == "gpt":
                        content = conv.get("value", "")
                        # Extract thought and action from the assistant's response
                        thought_match = re.search(r'Thought:\s*(.+?)(?:\n|Action:)', content, re.DOTALL | re.IGNORECASE)
                        action_match = re.search(r'Action:\s*(.+?)(?:\n|$)', content, re.IGNORECASE)
                        if thought_match and action_match:
                            agent_steps.append({
                                'thought': thought_match.group(1).strip(),
                                'action': action_match.group(1).strip()
                            })

                # First pass: Find step that matches both thought and action
                # Requirement: erroneous thought and action must be COMPLETELY contained in the step
                for step_idx, step in enumerate(agent_steps):
                    thought_lower = step['thought'].lower()
                    action_lower = step['action'].lower()
                    erroneous_thought_lower = erroneous_thought.lower()
                    erroneous_action_lower = erroneous_action.lower()

                    # Check if both erroneous thought and action are COMPLETELY contained in step
                    # (erroneous content must be substring of step content)
                    thought_match = erroneous_thought_lower in thought_lower
                    action_match = erroneous_action_lower in action_lower

                    if thought_match and action_match:
                        erroneous_step_idx = step_idx
                        logger.info(f"Found erroneous step at index {step_idx}:")
                        logger.info(f"  Thought: {step['thought']}")
                        logger.info(f"  Action: {step['action']}")
                        break

                # Second pass: If not found by both, try action-only matching as fallback
                if erroneous_step_idx == -1:
                    logger.warning(f"Could not find step matching both thought and action, trying action-only matching")
                    for step_idx, step in enumerate(agent_steps):
                        action_lower = step['action'].lower()
                        erroneous_action_lower = erroneous_action.lower()
                        # Action must be completely contained in step
                        if erroneous_action_lower in action_lower:
                            erroneous_step_idx = step_idx
                            logger.info(f"Found erroneous action at step {step_idx}: {step['action']}")
                            break

                # Third pass: if still not found, use the step with highest attention to expert segment
                if erroneous_step_idx == -1:
                    logger.warning(f"Could not find erroneous step by text matching")
                    logger.warning("Falling back to highest attention step")
                    max_attention_step = 0
                    max_attention_value = 0.0
                    for step_idx, step_scores in enumerate(state.normed_attention_matrix):
                        if step_idx < len(step_scores) and expert_segment_idx < len(step_scores):
                            if step_scores[expert_segment_idx] > max_attention_value:
                                max_attention_value = step_scores[expert_segment_idx]
                                max_attention_step = step_idx
                    erroneous_step_idx = max_attention_step

                logger.info(f"Erroneous step index: {erroneous_step_idx}")

                erroneous_step_context = build_erroneous_step_context(
                    conversations=conversations,
                    erroneous_step_idx=erroneous_step_idx,
                    window=3
                )

                # Get attention scores for the erroneous step
                if erroneous_step_idx < len(state.normed_attention_matrix):
                    attention_matrix_row = state.normed_attention_matrix[erroneous_step_idx]
                else:
                    logger.error(f"Erroneous step index {erroneous_step_idx} out of range")
                    if backup_created:
                        restore_backup()
                    return False

                # Build failure modification prompt
                attention_matrix_max = 0.0
                if state.normed_attention_matrix:
                    for step_scores in state.normed_attention_matrix:
                        if step_scores:
                            step_max = max(step_scores)
                            if step_max > attention_matrix_max:
                                attention_matrix_max = step_max
                modification_prompt = build_failure_modification_prompt(
                    segments=segments,
                    failure_analysis=failure_analysis,
                    attention_matrix_row=attention_matrix_row,
                    attention_matrix_max=attention_matrix_max,
                    erroneous_step_idx=erroneous_step_idx,
                    expert_segment_idx=expert_segment_idx,
                    erroneous_step_context=erroneous_step_context,
                    task_name=prompt_task_name,
                )

                logger.info(f"\n{Fore.YELLOW}=== Sending Failure Modification Prompt to LLM ==={Fore.RESET}")
                logger.info(f"\n{Fore.CYAN}[Failure Modification Prompt]{Fore.RESET}")
                logger.info(f"{modification_prompt}")  # Log complete prompt
                logger.info(f"{Fore.CYAN}{'='*80}{Fore.RESET}\n")

                modification_messages = [{"role": "user", "content": modification_prompt}]

                try:
                    modification_response = active_agent(modification_messages)
                    logger.info(f"\n{Fore.GREEN}=== LLM Modification Response ==={Fore.RESET}")
                    logger.info(modification_response)
                except Exception as e:
                    logger.error(f"Failed to get modification response from LLM: {e}")
                    # Save conversation even if modification failed (if we have analysis response)
                    if args.save_update_conv and 'failure_analysis_response' in locals():
                        conv_dir = os.path.join(output_path, "conv")
                        conv_file = os.path.join(conv_dir, f"{task_id}.txt")
                        save_memory_update_conversation(
                            output_path=conv_file,
                            task_id=task_id,
                            analysis_prompt=failure_analysis_prompt,
                            analysis_response=failure_analysis_response,
                            modification_prompt=modification_prompt,
                            modification_response=f"ERROR: {e}",
                            success=False
                        )
                    if backup_created:
                        restore_backup()
                    return False

                # Save conversation immediately after getting both responses
                if args.save_update_conv:
                    conv_dir = os.path.join(output_path, "conv")
                    conv_file = os.path.join(conv_dir, f"{task_id}.txt")
                    save_memory_update_conversation(
                        output_path=conv_file,
                        task_id=task_id,
                        analysis_prompt=failure_analysis_prompt,
                        analysis_response=failure_analysis_response,
                        modification_prompt=modification_prompt,
                        modification_response=modification_response,
                        success=False
                    )

                # Parse modification response
                modifications = parse_modification_response(modification_response)
                delete_indices = parse_delete_segments(modification_response)
                if delete_indices:
                    # Deduplicate while preserving order
                    delete_indices = list(dict.fromkeys(delete_indices))
                logger.info(f"Parsed {len(modifications)} segment modifications")
                if delete_indices:
                    logger.info(f"Parsed {len(delete_indices)} segment deletions")

                if not modifications and not delete_indices:
                    logger.warning("No modifications parsed from LLM response. Skipping update.")
                    if backup_created:
                        restore_backup()
                    return False

                # For failure case, all modifications are enhancements
                enhance_indices = [idx for idx in modifications.keys() if idx not in delete_indices]
                simplify_indices = []

                # Apply modifications to memory trajectory
                modified_memory = apply_modifications_to_memory(
                    memory_trajectory,
                    segments,
                    modifications,
                    simplify_indices,
                    enhance_indices,
                    delete_indices
                )

                logger.info(f"Applied {len(enhance_indices)} enhancements to memory trajectory (failure case)")
                if delete_indices:
                    logger.info(f"Deleted {len(delete_indices)} segments from memory trajectory (failure case)")

            # Step 8: Validate the updated memory by re-executing the task
            logger.info(f"\n{Fore.YELLOW}=== Validating Updated Memory by Re-executing Task ==={Fore.RESET}")

            if not create_backup():
                return False

            # Temporarily update the memory file with modified memory
            try:
                # Prefer using the matched memory task name when available (more reliable than
                # re-parsed task_description, especially for multi-sentence SciWorld tasks).
                update_original_memory_file(
                    args.memory_path,
                    task_description,
                    modified_memory,
                    memory_task_name=matched_task,
                )
                logger.info(f"Temporarily updated memory file for validation")
            except Exception as e:
                logger.error(f"Failed to temporarily update memory file: {e}")
                restore_backup()
                return False

            # Re-execute the task with updated memory (enable attention tracking for retries)
            try:
                logger.info(f"Re-executing task {task_id} with updated memory...")
                logger.info(f"Task details: {task.task_id}")

                # CRITICAL: For ALFWorld, we need to create a new environment instance to load the specific game file
                # The shared task.env advances sequentially, so we create an isolated environment for validation
                if hasattr(task, 'env') and hasattr(task, 'game_file'):
                    logger.info(f"Creating isolated ALFWorld environment for validation")
                    logger.info(f"Game file: {task.game_file}")

                    import alfworld
                    import alfworld.agents.environment as alfworld_envs
                    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos
                    import yaml
                    import textworld

                    # Load ALFWorld config
                    alfworld_data_path = os.environ.get("ALFWORLD_DATA", "eval_agent/data/alfworld")
                    with open(os.path.join(alfworld_data_path, "base_config.yaml")) as f:
                        alfworld_config = yaml.safe_load(f)

                    # Create wrappers for the environment (same as in AlfredTWEnv.init_env)
                    domain_randomization = False  # No randomization for validation
                    alfred_demangler = AlfredDemangler(shuffle=domain_randomization)
                    alfred_infos = AlfredInfos()

                    # Register a single-game environment for validation
                    request_infos = textworld.EnvInfos(won=True, admissible_commands=True, extras=["gamefile"])
                    max_nb_steps_per_episode = 50  # Same as in config

                    # Register and create the environment with only this specific game file
                    env_id = textworld.gym.register_games(
                        [task.game_file],  # Only load this specific game
                        request_infos,
                        batch_size=1,
                        asynchronous=False,  # Synchronous for validation
                        max_episode_steps=max_nb_steps_per_episode,
                        wrappers=[alfred_demangler, alfred_infos]
                    )

                    # Create the validation environment
                    temp_env = textworld.gym.make(env_id)

                    # IMPORTANT: We must call reset() on the underlying textworld environment
                    # to initialize the game state, but we need to extract the observation properly
                    logger.info(f"Initializing validation environment with reset()")
                    try:
                        reset_result = temp_env.reset()
                        # Handle different return formats
                        if isinstance(reset_result, tuple):
                            obs, info = reset_result
                        else:
                            obs = reset_result
                            info = {}

                        # Extract observation text - obs is a list with batch_size=1
                        if isinstance(obs, (list, tuple)) and len(obs) > 0:
                            obs_text = obs[0]
                        else:
                            obs_text = str(obs)

                        # Process observation text - remove the first section (task description is repeated)
                        if isinstance(obs_text, str) and "\n\n" in obs_text:
                            obs_parts = obs_text.split("\n\n")
                            processed_obs = "\n".join(obs_parts[1:]) if len(obs_parts) > 1 else obs_text
                        else:
                            processed_obs = obs_text

                        logger.info(f"Successfully initialized environment, observation length: {len(processed_obs)}")
                    except Exception as e:
                        logger.error(f"Failed to reset validation environment: {e}")
                        raise

                    # Create a temporary task object with the validation environment
                    from eval_agent.tasks import AlfWorldTask
                    validation_task = AlfWorldTask(
                        task_id=task.task_id,
                        game_file=task.game_file,
                        env=temp_env,
                        obs=processed_obs
                    )

                    logger.info(f"Successfully created isolated validation environment")
                else:
                    # For non-ALFWorld tasks, use the original task
                    validation_task = task

                # Reset agent's attention tracking state before validation
                if hasattr(agent, 'reset_attention_tracking'):
                    agent.reset_attention_tracking()
                    logger.info(f"Reset agent attention tracking state for validation")

                # Execute the task - interactive_loop will handle environment reset
                validation_state = interactive_loop(validation_task, agent, env_config, enable_attention_tracking=True)

                # Clean up temporary environment if created
                if hasattr(task, 'env') and hasattr(task, 'game_file'):
                    try:
                        if hasattr(validation_task, 'env') and hasattr(validation_task.env, 'close'):
                            validation_task.env.close()
                            logger.info(f"Closed temporary validation environment")
                    except Exception as cleanup_error:
                        logger.warning(f"Failed to close validation environment: {cleanup_error}")

                # Log detailed validation results
                logger.info(f"\n{Fore.CYAN}=== Validation Results ==={Fore.RESET}")
                logger.info(f"Task ID: {task_id}")
                logger.info(f"Finished: {validation_state.finished}")
                logger.info(f"Success: {validation_state.success}")
                logger.info(f"Steps: {validation_state.steps}")
                if hasattr(validation_state, 'reward') and validation_state.reward is not None:
                    logger.info(f"Reward: {validation_state.reward}")
                if hasattr(validation_state, 'terminate_reason'):
                    logger.info(f"Terminate reason: {validation_state.terminate_reason}")

                # Check if validation succeeded under task-specific semantics
                validation_success = is_success_for_task(validation_state, task)
                validation_reward = validation_state.reward if validation_state.reward is not None else 0.0

                # SciWorld + initial success branch:
                # keep update only when validation reward is non-decreasing.
                reward_non_decreasing = True
                if is_sciworld_task and initial_task_success:
                    reward_non_decreasing = validation_reward >= original_reward
                    logger.info(
                        "SciWorld success-branch retention gate: "
                        f"original_reward={original_reward:.3f}, "
                        f"validation_reward={validation_reward:.3f}, "
                        f"non_decreasing={reward_non_decreasing}"
                    )

                should_keep_update = validation_success and reward_non_decreasing
                if should_keep_update:
                    logger.info(f"\n{Fore.GREEN}✓ Validation PASSED: Task succeeded with updated memory{Fore.RESET}")
                    logger.info(f"Committing changes to memory file")

                    if is_sciworld_task and initial_task_success and 'simplify_indices' in locals() and simplify_indices:
                        simplified_segments_path = get_memory_simplified_segments_path(args.memory_path)
                        if record_simplified_segment_indices(
                            simplified_segments_path,
                            task_id=task_id,
                            indices=simplify_indices,
                            task_name=prompt_task_name,
                        ):
                            logger.info(
                                "Recorded validated simplified segment indices "
                                f"for task {task_id} in {simplified_segments_path}: {simplify_indices}"
                            )

                    # Keep the updated memory file (already updated)
                    remove_backup()

                    # Also update the trajectory output file
                    trajectory_output_path = args.memory_output_path
                    update_trajectory_file(trajectory_output_path, task_id, modified_memory)
                    logger.info(f"Updated trajectory saved to: {trajectory_output_path}")

                    # Save validation execution to JSON file if requested
                    if args.save_update_conv:
                        conv_dir = os.path.join(output_path, "conv")
                        validation_json_file = os.path.join(conv_dir, f"{task_id}.json")
                        try:
                            validation_dict = validation_state.to_dict(format="fastchat")
                            with open(validation_json_file, 'w', encoding='utf-8') as f:
                                json.dump(validation_dict, f, indent=2, ensure_ascii=False)
                            logger.info(f"✓ Saved validation execution to: {validation_json_file}")
                        except Exception as e:
                            logger.error(f"Failed to save validation execution: {e}")

                    return True

                if validation_success and not reward_non_decreasing and is_sciworld_task and initial_task_success:
                    logger.warning(
                        f"\n{Fore.RED}✗ Validation reward regressed for SciWorld success branch: "
                        f"{original_reward:.3f} -> {validation_reward:.3f}. Reverting updated memory.{Fore.RESET}"
                    )
                else:
                    logger.warning(f"\n{Fore.RED}✗ Validation FAILED: Task failed with updated memory{Fore.RESET}")

                # Save validation execution to JSON file if requested (even if failed)
                if args.save_update_conv:
                    conv_dir = os.path.join(output_path, "conv")
                    validation_json_file = os.path.join(conv_dir, f"{task_id}.json")
                    try:
                        validation_dict = validation_state.to_dict(format="fastchat")
                        with open(validation_json_file, 'w', encoding='utf-8') as f:
                            json.dump(validation_dict, f, indent=2, ensure_ascii=False)
                        logger.info(f"✓ Saved validation execution to: {validation_json_file}")
                    except Exception as e:
                        logger.error(f"Failed to save validation execution: {e}")

                # Prepare for next attempt or rollback / conditional keep on final failure
                if attempt < max_update_attempts:
                    logger.warning(
                        f"Retrying update using re-execution data (attempt {attempt + 1}/{max_update_attempts})"
                    )
                    current_state = validation_state
                    current_conversations = validation_state.to_dict()["conversations"]
                    if hasattr(agent, 'enable_attention_tracking'):
                        agent.enable_attention_tracking = False
                    continue

                # Final failure: for SciWorld tasks in the failure branch, allow keeping
                # the modification if reward has improved sufficiently (> 0.3) even if
                # it does not meet the SciWorld success criterion.
                keep_on_improvement = False
                if is_sciworld_task and (not initial_task_success):
                    final_reward = validation_state.reward if validation_state.reward is not None else 0.0
                    improvement = final_reward - original_reward
                    if improvement > 0.3:
                        keep_on_improvement = True
                        logger.warning(
                            f"\n{Fore.YELLOW}Validation did not meet SciWorld success criterion "
                            f"(reward>=0.5 and success=True), but reward improved from "
                            f"{original_reward:.3f} to {final_reward:.3f} "
                            f"(Δ={improvement:.3f} > 0.3). Keeping updated memory for SciWorld task.{Fore.RESET}"
                        )

                if keep_on_improvement:
                    # Commit changes despite not reaching perfect reward.
                    remove_backup()

                    trajectory_output_path = args.memory_output_path
                    update_trajectory_file(trajectory_output_path, task_id, modified_memory)
                    logger.info(f"Updated trajectory saved to: {trajectory_output_path}")

                    # Save final validation execution if requested
                    if args.save_update_conv:
                        conv_dir = os.path.join(output_path, "conv")
                        validation_json_file = os.path.join(conv_dir, f"{task_id}.json")
                        try:
                            validation_dict = validation_state.to_dict(format="fastchat")
                            with open(validation_json_file, 'w', encoding='utf-8') as f:
                                json.dump(validation_dict, f, indent=2, ensure_ascii=False)
                            logger.info(f"✓ Saved validation execution to: {validation_json_file}")
                        except Exception as e:
                            logger.error(f"Failed to save validation execution: {e}")

                    return keep_on_improvement

                logger.warning(f"\n{Fore.RED}✗ Validation FAILED after {max_update_attempts} attempts. Skipping task.{Fore.RESET}")
                restore_backup()
                return False

            except Exception as e:
                logger.error(f"Error during validation: {e}")
                import traceback
                traceback.print_exc()
                restore_backup()
                return False

        return False

    finally:
        restore_tracking_state()


def interactive_loop(
    task: tasks.Task,
    agent: agents.LMAgent,
    env_config: Dict[str, Any],
    enable_attention_tracking: bool = False,
) -> State:
    logger.info(f"Loading environment: {env_config['env_class']}")
    env: envs.BaseEnv = getattr(envs, env_config["env_class"])(task, **env_config)

    # Enable attention tracking if requested
    if enable_attention_tracking and hasattr(agent, 'enable_attention_tracking'):
        agent.enable_attention_tracking = True
        agent.reset_attention_tracking()
        print(f"[MAIN DEBUG] Enabled attention tracking for agent")
    else:
        print(f"[MAIN DEBUG] Attention tracking NOT enabled: enable_attention_tracking={enable_attention_tracking}, hasattr={hasattr(agent, 'enable_attention_tracking')}")

    # reset the environment and set the prompt
    observation, state = env.reset()

    # Debug: Check state after reset
    logger.info(f"[DEBUG] After env.reset(): state.finished={state.finished}, state.success={state.success}")

    init_msg = observation

    logger.info(f"\n{Fore.YELLOW}{init_msg}{Fore.RESET}")

    cur_step = 1
    while not state.finished:
        logger.info(f"\n{Fore.RED}Step {cur_step}{Fore.RESET}\n")
        cur_step += 1
        # agent act
        try:
            llm_output: str = agent(state.history)
            # print("RAW_REPR:", repr(llm_output))
            # color the action in green
            # logger.info(f"\nLM Agent Action:\n\033[92m{action.value}\033[0m")
            logger.info(
                f"\n{Fore.GREEN}{llm_output}{Fore.RESET}\n"
            )
        except Exception as e:
            logger.info(f"Agent failed with error: {e}")
            state.success = False
            state.finished = True
            state.terminate_reason = "exceeding maximum input length"
            break
        # environment step
        observation, state = env.step(llm_output)
        # color the state in blue
        if not state.finished:
            # color the observation in blue
            logger.info(
                f"\n{Fore.BLUE}{observation}{Fore.RESET}\n"
            )

        if state.finished:
            break

    # Collect attention matrix if tracking was enabled
    if enable_attention_tracking and hasattr(agent, 'get_attention_matrix'):
        state.attention_matrix = agent.get_attention_matrix()
        print(f"[MAIN DEBUG] Collected attention matrix with {len(state.attention_matrix)} vectors")

        # Also collect normed attention matrix
        if hasattr(agent, 'get_normed_attention_matrix'):
            state.normed_attention_matrix = agent.get_normed_attention_matrix()
            print(f"[MAIN DEBUG] Collected normed attention matrix with {len(state.normed_attention_matrix)} vectors")
    else:
        print(f"[MAIN DEBUG] Did not collect attention matrix")

    if state.reward is not None:
        logger.info(
            f"Task finished in {state.steps} steps. Success: {state.success}. Reward: {state.reward}"
        )
    else:
        logger.info(
            f"Task finished in {state.steps} steps. Success: {state.success}"
        )

    return state


def main(args: argparse.Namespace):
    with open(os.path.join(args.exp_path, f"{args.exp_config}.json")) as f:
        exp_config: Dict[str, Any] = json.load(f)
    with open(os.path.join(args.agent_path, f"{args.agent_config}.json")) as f:
        agent_config: Dict[str, Any] = json.load(f)
    
    if args.model_name is not None:
        agent_config['config']['model_name'] = args.model_name

    # Build output path with memory configuration suffix
    output_suffix = args.exp_config + args.exp_name
    if args.use_memory:
        if args.use_embedding:
            output_suffix += "_memory_emb"
        else:
            output_suffix += "_memory_seq"

    output_path = os.path.join("outputs_enhanced_100", agent_config['config']['model_name'].replace('/', '_'), output_suffix)
    pathlib.Path(output_path).mkdir(parents=True, exist_ok=True)

    file_handler = logging.FileHandler(os.path.join(output_path, "log.txt"), mode='w')
    logging.basicConfig(
        format="%(message)s",
        handlers=[logging.StreamHandler(), file_handler],
    )

    env_config = exp_config["env_config"]
    agent_config["config"]["segmentation_task"] = args.exp_config

    # Add memory configuration if enabled
    if args.use_memory:
        env_config['use_memory'] = True
        env_config['memory_path'] = args.memory_path
        env_config['use_embedding'] = args.use_embedding
        env_config['embedding_model'] = args.embedding_model
        env_config['memory_threshold'] = args.memory_threshold
        # Use memory-aware instruction if available (e.g., alfworld/sciworld)
        memory_inst_map = {
            "alfworld": "eval_agent/prompt/instructions/alfworld_inst_with_memory.txt",
            "sciworld": "eval_agent/prompt/instructions/sciworld_inst_with_memory.txt",
        }
        memory_inst_path = memory_inst_map.get(args.exp_config)
        if memory_inst_path and os.path.exists(memory_inst_path):
            env_config['instruction_path'] = memory_inst_path
            logger.info(f"Using memory-aware instruction: {memory_inst_path}")

    logger.info(f"Experiment config: \n{json.dumps(exp_config, indent=2)}")

    if env_config['env_class'] == 'WebShopEnv':
        from webshop.web_agent_site.envs import WebAgentTextEnv
        env_config['env'] = WebAgentTextEnv(observation_mode="text", human_goals=True)
    elif env_config['env_class'] == 'SciWorldEnv':
        from scienceworld import ScienceWorldEnv
        from eval_agent.utils.replace_sciworld_score import sciworld_monkey_patch
        sciworld_monkey_patch()
        env_config['env'] = ScienceWorldEnv("", serverPath=os.path.join(os.getcwd(), env_config['env_jar_path']), envStepLimit=200)


    # initialize all the tasks
    task_config: Dict[str, Any] = exp_config["task"]
    task_class: tasks.Task = getattr(tasks, task_config["task_class"])

    # Load task IDs (JSON) or CSV execution plan if provided
    task_ids = None
    csv_execution_plan = None
    if args.task_ids_file is not None:
        task_ids, csv_execution_plan = load_task_ids_or_csv_plan(args.task_ids_file)

    if csv_execution_plan is not None:
        if task_config["task_class"] not in {"AlfWorldTask", "SciWorldTask"}:
            raise ValueError(
                "CSV task_ids_file mode is currently only supported for AlfWorldTask and SciWorldTask."
            )
        all_tasks = None
        n_tasks = len(csv_execution_plan)
    else:
        try:
            all_tasks, n_tasks = task_class.load_tasks(
                args.split, args.part_num, args.part_idx, task_ids=task_ids
            )
        except TypeError:
            # Fallback for task classes that don't support task_ids argument
            if task_ids is not None:
                raise ValueError(
                    f"Task class '{task_config['task_class']}' does not support --task_ids_file."
                )
            all_tasks, n_tasks = task_class.load_tasks(args.split, args.part_num, args.part_idx)
    
    # initialize the agent
    agent: agents.LMAgent = getattr(agents, agent_config["agent_class"])(
        agent_config["config"]
    )

    # Create update agent if --update is enabled and API mode is selected
    update_agent = None
    if args.update and args.update_agent_type == "api":
        try:
            update_agent = create_update_agent(args)
            logger.info(f"{Fore.GREEN}Successfully created API-based update agent{Fore.RESET}")
        except Exception as e:
            logger.error(f"{Fore.RED}Failed to create update agent: {e}{Fore.RESET}")
            raise

    state_list = []

    done_task_id = set()
    if os.path.exists(output_path) and not args.override:
        for file in os.listdir(output_path):
            if not file.endswith('json'):
                continue
            file_path = os.path.join(output_path, file)
            try:
                state = State.load_json(json.load(open(file_path)))
                state_list.append(state)
            except Exception:
                # Ignore non-state JSON files in the output directory.
                continue
            done_task_id.add(file.split('.')[0])
        logger.info(f"Existing output file found. {len(done_task_id)} tasks done.")

    if csv_execution_plan is not None:
        n_todo_tasks = sum(1 for entry in csv_execution_plan if entry["run_id"] not in done_task_id)
    else:
        n_todo_tasks = max(0, n_tasks - len(done_task_id))  # only run the remaining tasks

    if n_todo_tasks == 0:
        logger.info("All tasks done. Exiting.")
        return

    # run the loop for all tasks
    logging.info(f"Running interactive loop for {n_tasks} tasks.")

    with logging_redirect_tqdm():
        pbar = tqdm(total=n_todo_tasks)
        debug_count = 0

        def execute_one_task(
            task: tasks.Task,
            execution_id: str,
            run_env_config: Dict[str, Any],
            close_task_env: bool = False,
        ):
            nonlocal debug_count
            try:
                state = interactive_loop(
                    task,
                    agent,
                    run_env_config,
                    enable_attention_tracking=(args.update or args.track_attention),
                )

                state_list.append(state)

                # Save the task result immediately to preserve the complete state
                task_result_dict = state.to_dict()
                json.dump(task_result_dict, open(os.path.join(output_path, f"{execution_id}.json"), 'w'), indent=4)

                # If --update is enabled, perform memory trajectory update
                if args.update:
                    # Task-specific success definition (e.g., SciWorld uses reward>=0.5 and success=True)
                    task_success_for_update = is_success_for_task(state, task)

                    # If --only_success is enabled and task failed, skip the update
                    if args.only_success and not task_success_for_update:
                        logger.info(
                            f"\n{Fore.YELLOW}Task {task.task_id} (run {execution_id}) failed. "
                            f"Skipping memory update (--only_success enabled).{Fore.RESET}\n"
                        )
                    # If --only_fail is enabled and task succeeded, skip the update
                    elif args.only_fail and task_success_for_update:
                        logger.info(
                            f"\n{Fore.YELLOW}Task {task.task_id} (run {execution_id}) succeeded. "
                            f"Skipping memory update (--only_fail enabled).{Fore.RESET}\n"
                        )
                    else:
                        should_update = True
                        matched_task = resolve_memory_matched_task(state, output_path, execution_id)
                        if task_success_for_update and matched_task:
                            simplest_path = get_memory_simplest_path(args.memory_path)
                            if is_memory_simplest(simplest_path, matched_task):
                                logger.info(
                                    f"\n{Fore.YELLOW}Memory '{matched_task}' already marked simplest. "
                                    f"Skipping update for task {task.task_id} (run {execution_id}).{Fore.RESET}\n"
                                )
                                should_update = False

                        if should_update:
                            logger.info(f"\n{Fore.MAGENTA}{'='*80}{Fore.RESET}")
                            logger.info(f"{Fore.MAGENTA}Update mode enabled - Starting memory trajectory update{Fore.RESET}")
                            logger.info(f"{Fore.MAGENTA}{'='*80}{Fore.RESET}\n")

                            try:
                                # Pass the already-saved dict to avoid re-calling to_dict()
                                update_success = update_memory_trajectory(
                                    task_id=execution_id,
                                    state=state,
                                    agent=agent,
                                    output_path=output_path,
                                    args=args,
                                    saved_conversations=task_result_dict["conversations"],
                                    task=task,
                                    env_config=run_env_config,
                                    update_agent=update_agent,
                                )

                                if update_success:
                                    logger.info(
                                        f"\n{Fore.GREEN}✓ Memory trajectory successfully updated and validated for "
                                        f"task {task.task_id} (run {execution_id}){Fore.RESET}\n"
                                    )
                                else:
                                    logger.warning(
                                        f"\n{Fore.YELLOW}⚠ Memory trajectory update skipped or failed validation for "
                                        f"task {task.task_id} (run {execution_id}){Fore.RESET}\n"
                                    )
                            except Exception as e:
                                logger.error(f"Error during memory trajectory update: {e}")
                                import traceback
                                traceback.print_exc()

                # Save per-head attention scores to separate directory if available
                if args.update and hasattr(agent, 'get_per_head_attention_vectors'):
                    per_head_vectors = agent.get_per_head_attention_vectors()
                    print(f"[MAIN DEBUG] Retrieved per_head_vectors: {len(per_head_vectors) if per_head_vectors else 0} steps")
                    if per_head_vectors:
                        # Create attention_score directory
                        attention_score_dir = os.path.join(output_path, "attention_score")
                        pathlib.Path(attention_score_dir).mkdir(parents=True, exist_ok=True)

                        # Save per-head attention for this task run
                        per_head_file = os.path.join(attention_score_dir, f"{execution_id}.json")
                        with open(per_head_file, 'w') as f:
                            json.dump(per_head_vectors, f, indent=4)
                        print(f"[MAIN DEBUG] Saved per-head attention to {per_head_file}")
                    else:
                        print(f"[MAIN DEBUG] No per_head_vectors to save for task run {execution_id}")
                else:
                    print(f"[MAIN DEBUG] Skipping per-head save: update={args.update}, hasattr={hasattr(agent, 'get_per_head_attention_vectors')}")

                debug_count += 1
                pbar.update(1)
            finally:
                if close_task_env and hasattr(task, "env") and hasattr(task.env, "close"):
                    try:
                        task.env.close()
                    except Exception:
                        pass

        if csv_execution_plan is not None:
            for plan_entry in csv_execution_plan:
                if args.debug and debug_count == 5:
                    break

                execution_id = plan_entry["run_id"]
                task_id = plan_entry["task_id"]
                forced_memory_task = plan_entry["forced_memory_task"]

                # skip done runs
                if execution_id in done_task_id:
                    continue

                logger.info(
                    f"CSV run {execution_id}: task_id={task_id}, forced_memory_task='{forced_memory_task}'"
                )

                single_task_iter, _ = task_class.load_tasks(
                    args.split,
                    args.part_num,
                    args.part_idx,
                    task_ids=[task_id],
                )
                task = next(single_task_iter)

                run_env_config = dict(env_config)
                run_env_config["forced_memory_task"] = forced_memory_task
                execute_one_task(task, execution_id, run_env_config, close_task_env=True)
        else:
            for i, task in enumerate(all_tasks):
                # Only test 5 tasks in debug mode
                if args.debug and i == 5:
                    break

                execution_id = str(task.task_id)

                # skip done tasks
                if execution_id in done_task_id:
                    continue

                execute_one_task(task, execution_id, env_config)

        pbar.close()
    
    logger.warning("All tasks done.")
    logger.warning(f"Output saved to {output_path}")

    # calculate metrics
    reward_list = []
    success_list = []
    for state in state_list:
        if state.reward is not None:
            reward_list.append(state.reward)
        success_list.append(state.success)

    if len(reward_list) != 0:
        logger.warning(f"Average reward: {sum(reward_list)/len(success_list):.4f}")
    logger.warning(f"Success rate: {sum(success_list)/len(success_list):.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Run the interactive loop.")
    parser.add_argument(
        "--exp_name",
        type=str,
        default="",
        help="The name of the experiemnt.",
    )
    parser.add_argument(
        "--exp_path",
        type=str,
        default="./eval_agent/configs/task",
        help="Config path of experiment.",
    )
    parser.add_argument(
        "--exp_config",
        type=str,
        default="webshop",
        help="Config of experiment.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="Evaluation split.",
    )
    parser.add_argument(
        "--part_num",
        type=int,
        default=1,
        help="Evaluation part.",
    )
    parser.add_argument(
        "--part_idx",
        type=int,
        default=-1,
        help="Evaluation part.",
    )
    parser.add_argument(
        "--agent_path",
        type=str,
        default="./eval_agent/configs/model",
        help="Config path of model.",
    )
    parser.add_argument(
        "--agent_config",
        type=str,
        default="fastchat",
        help="Config of model.",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        required=False,
        help="Model name. It will override the 'model_name' in agent_config"
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Whether to run in debug mode (10 ex per task).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Whether to run in debug mode (10 ex per task).",
    )
    parser.add_argument(
        "--override",
        action="store_true",
        help="Whether to ignore done tasks.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Whether to run in interactive mode for demo purpose.",
    )
    parser.add_argument(
        "--use_memory",
        action="store_true",
        help="Whether to use agentic memory (inject similar trajectories as examples).",
    )
    parser.add_argument(
        "--memory_path",
        type=str,
        default="data/alfworld_trajectories_extracted.json",
        help="Path to the trajectory memory file.",
    )
    parser.add_argument(
        "--use_embedding",
        action="store_true",
        help="Whether to use embedding-based similarity for memory matching (default: sequence-based).",
    )
    parser.add_argument(
        "--embedding_model",
        type=str,
        default="BAAI/bge-large-en-v1.5",
        help="Embedding model to use for similarity matching.",
    )
    parser.add_argument(
        "--memory_threshold",
        type=float,
        default=0.3,
        help="Similarity threshold for memory matching (0-1). Auto-adjusted to 0.5 for embedding matching.",
    )
    parser.add_argument(
        "--mask_heads",
        type=str,
        default=None,
        help="Heads to mask in format 'layer,head;layer,head;...', e.g. '17,19;19,15'"
    )
    parser.add_argument(
        "--task_ids_file",
        type=str,
        default=None,
        help=(
            "Path to task selection file. "
            "JSON mode: a list of task IDs (e.g., [0, 5, 10, 15]). "
            "CSV mode (ALFWorld/SciWorld): first column is forced memory task_name, "
            "remaining columns are task IDs to execute in row-major order."
        )
    )
    parser.add_argument(
        "--track_attention",
        action="store_true",
        help="Enable attention tracking during task execution without requiring --update.",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Enable memory trajectory update mode. After each task, the system will analyze the execution and update the memory trajectory file.",
    )
    parser.add_argument(
        "--only_success",
        action="store_true",
        help="When used with --update, only process successful tasks. Skip memory update for failed tasks.",
    )
    parser.add_argument(
        "--only_fail",
        action="store_true",
        help="When used with --update, only process failed tasks. Skip memory update for successful tasks.",
    )
    parser.add_argument(
        "--memory_output_path",
        type=str,
        default="./data/alfworld_trajectories_modified_v2.json",
        help="Path to save the modified memory trajectories (used with --update).",
    )
    parser.add_argument(
        "--update_agent_type",
        type=str,
        default="local",
        choices=["local", "api"],
        help="Type of agent to use for trajectory updates: 'local' (use the same agent as task execution) or 'api' (use API-based agent).",
    )
    parser.add_argument(
        "--update_api_key",
        type=str,
        default=None,
        help="API key for the update agent (required when --update_agent_type=api).",
    )
    parser.add_argument(
        "--update_api_base",
        type=str,
        default=None,
        help="API base URL for the update agent (required when --update_agent_type=api).",
    )
    parser.add_argument(
        "--update_model_name",
        type=str,
        default=None,
        help="Model name for the update agent (required when --update_agent_type=api).",
    )
    parser.add_argument(
        "--update_temperature",
        type=float,
        default=0.7,
        help="Temperature for the update agent (default: 0.7).",
    )
    parser.add_argument(
        "--update_max_tokens",
        type=int,
        default=None,
        help="Maximum tokens for the update agent (default: provider default).",
    )
    parser.add_argument(
        "--update_thinking",
        action="store_true",
        help="Enable provider-specific thinking mode for the update agent (API only).",
    )
    parser.add_argument(
        "--update_thinking_level",
        type=str,
        default=None,
        help="Optional thinking level for the update agent (provider-specific).",
    )
    parser.add_argument(
        "--save_update_conv",
        action="store_true",
        help="Save memory update conversation (analysis and modification prompts/responses) to conv/ directory.",
    )
    args = parser.parse_args()

    # Validate that --only_success and --only_fail are not used together
    if args.only_success and args.only_fail:
        parser.error("--only_success and --only_fail cannot be used together. Please choose one or neither.")

    # Validate API parameters when using API-based update agent
    if args.update and args.update_agent_type == "api":
        if not args.update_api_key:
            parser.error("--update_api_key is required when --update_agent_type=api")
        if not args.update_api_base:
            parser.error("--update_api_base is required when --update_agent_type=api")
        if not args.update_model_name:
            parser.error("--update_model_name is required when --update_agent_type=api")

    if args.verbose:
        logger.setLevel(logging.INFO)
    elif args.debug:
        logger.setLevel(logging.DEBUG)
    else:
        logger.setLevel(logging.WARNING)

    main(args)
