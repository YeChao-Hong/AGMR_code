# import json
# import time
# import logging
# import os
# import pathlib
# from datetime import datetime
# from typing import List, Dict, Union, Any
# import requests
# from fastchat.model.model_adapter import get_conversation_template
# from requests.exceptions import Timeout, ConnectionError

# from .base import LMAgent

# logger = logging.getLogger("agent_frame")


# def _add_to_set(s, new_stop):
#     if not s:
#         return
#     if isinstance(s, str):
#         new_stop.add(s)
#     else:
#         new_stop.update(s)


# class FastChatAgent(LMAgent):
#     """This agent is a test agent, which does nothing. (return empty string for each action)"""

#     def __init__(
#         self,
#         config
#     ) -> None:
#         super().__init__(config)
#         self.controller_address = config["controller_address"]
#         self.model_name = config["model_name"]
#         self.temperature = config.get("temperature", 0)
#         self.max_new_tokens = config.get("max_new_tokens", 512)
#         self.top_p = config.get("top_p", 0)

#         # Initialize prompt logging
#         self.prompt_save_dir = "./visualize/prompt_75"
#         pathlib.Path(self.prompt_save_dir).mkdir(parents=True, exist_ok=True)
#         self.step_counter = 0
#         self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

#     def __call__(self, messages: List[dict]) -> str:
#         controller_addr = self.controller_address
#         worker_addr = controller_addr
#         if worker_addr == "":
#             raise ValueError
#         gen_params = {
#             "model": self.model_name,
#             "temperature": self.temperature,
#             "max_new_tokens": self.max_new_tokens,
#             "echo": False,
#             "top_p": self.top_p,
#         }
#         conv = get_conversation_template(self.model_name)
#         for history_item in messages:
#             role = history_item["role"]
#             content = history_item["content"]
#             if role == "user":
#                 conv.append_message(conv.roles[0], content)
#             elif role == "assistant":
#                 conv.append_message(conv.roles[1], content)
#             else:
#                 raise ValueError(f"Unknown role: {role}")
#         conv.append_message(conv.roles[1], None)
#         prompt = conv.get_prompt()

#         # Save the full prompt to file
#         self.step_counter += 1
#         prompt_filename = f"step_{self.step_counter:03d}_session_{self.session_id}.txt"
#         prompt_filepath = os.path.join(self.prompt_save_dir, prompt_filename)

#         with open(prompt_filepath, 'w', encoding='utf-8') as f:
#             f.write("="*80 + "\n")
#             f.write(f"PROMPT SENT TO MODEL (Step {self.step_counter})\n")
#             f.write(f"Session ID: {self.session_id}\n")
#             f.write(f"Model: {self.model_name}\n")
#             f.write(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
#             f.write("="*80 + "\n\n")
#             f.write("CONVERSATION HISTORY:\n")
#             f.write("-"*80 + "\n")
#             for idx, msg in enumerate(messages):
#                 f.write(f"[{idx}] {msg.get('role', 'unknown')}:\n")
#                 f.write(f"{msg.get('content', '')}\n")
#                 f.write("-"*80 + "\n")
#             f.write("\n")
#             f.write("FORMATTED PROMPT:\n")
#             f.write("="*80 + "\n")
#             f.write(prompt)
#             f.write("\n" + "="*80 + "\n")

#         print(f"[Prompt saved to: {prompt_filepath}]")

#         new_stop = set()
#         _add_to_set(self.stop_words, new_stop)
#         _add_to_set(conv.stop_str, new_stop)
#         gen_params.update(
#             {
#                 "prompt": prompt,
#                 "stop": list(new_stop),
#                 "stop_token_ids": conv.stop_token_ids,
#             }
#         )
#         headers = {"User-Agent": "FastChat Client"}
#         for _ in range(3):
#             try:
#                 response = requests.post(
#                     controller_addr + "/worker_generate_stream",
#                     headers=headers,
#                     json=gen_params,
#                     stream=True,
#                     timeout=120,
#                 )
#                 text = ""
#                 for line in response.iter_lines(decode_unicode=False, delimiter=b"\0"):
#                     if line:
#                         data = json.loads(line)
#                         if data["error_code"] != 0:
#                             assert False, data["text"]
#                         text = data["text"]

#                 # Save the model's response to the same file
#                 with open(prompt_filepath, 'a', encoding='utf-8') as f:
#                     f.write("\n")
#                     f.write("MODEL RESPONSE:\n")
#                     f.write("="*80 + "\n")
#                     f.write(text)
#                     f.write("\n" + "="*80 + "\n")

#                 print(f"[Response saved to: {prompt_filepath}]")

#                 return text
#             # if timeout or connection error, retry
#             except Timeout:
#                 print("Timeout, retrying...")
#             except ConnectionError:
#                 print("Connection error, retrying...")
#             time.sleep(5)
#         else:
#             raise Exception("Timeout after 3 retries.")


# import json
# import time
# import logging
# from typing import List, Dict, Union, Any
# import requests
# from fastchat.model.model_adapter import get_conversation_template
# from requests.exceptions import Timeout, ConnectionError

# from .base import LMAgent

# logger = logging.getLogger("agent_frame")


# def _add_to_set(s, new_stop):
#     if not s:
#         return
#     if isinstance(s, str):
#         new_stop.add(s)
#     else:
#         new_stop.update(s)


# class FastChatAgent(LMAgent):
#     """This agent is a test agent, which does nothing. (return empty string for each action)"""

#     def __init__(
#         self,
#         config
#     ) -> None:
#         super().__init__(config)
#         self.controller_address = config["controller_address"]
#         self.model_name = config["model_name"]
#         self.temperature = config.get("temperature", 0)
#         self.max_new_tokens = config.get("max_new_tokens", 512)
#         self.top_p = config.get("top_p", 0)

#         # Attention tracking
#         self.enable_attention_tracking = False
#         self.attention_vectors = []  # List of attention vectors, one per step
#         self.segment_ranges_history = []  # Store segment_ranges for each step

#     def reset_attention_tracking(self):
#         """Reset attention tracking for a new task."""
#         self.attention_vectors = []
#         self.segment_ranges_history = []

#     def get_attention_matrix(self):
#         """Get the collected attention matrix (raw)."""
#         return self.attention_vectors

#     def get_normed_attention_matrix(self):
#         """
#         Get the normed attention matrix.

#         For each step:
#         1. Multiply attention vector by total token count for that step
#         2. Remove first 3 and last 1 attention scores

#         Returns:
#             List of normed attention vectors (one per step)
#         """
#         normed_matrix = []

#         for step_idx, (attn_vec, seg_ranges) in enumerate(zip(self.attention_vectors, self.segment_ranges_history)):
#             # Calculate total token count for this step
#             if seg_ranges:
#                 total_tokens = seg_ranges[-1][1]  # Last segment's end position
#             else:
#                 total_tokens = 0

#             # Multiply by total tokens
#             normed_vec = [score * total_tokens for score in attn_vec]

#             # Remove first 3 and last 1 elements
#             if len(normed_vec) > 4:  # Need at least 5 elements to remove 4
#                 normed_vec = normed_vec[3:-1]
#             else:
#                 # If vector is too short, keep it as is
#                 print(f"[WARNING] Step {step_idx}: attention vector too short ({len(normed_vec)} elements), cannot remove first 3 and last 1")

#             normed_matrix.append(normed_vec)

#         return normed_matrix

#     def __call__(self, messages: List[dict]) -> str:
#         controller_addr = self.controller_address
#         worker_addr = controller_addr
#         if worker_addr == "":
#             raise ValueError
#         gen_params = {
#             "model": self.model_name,
#             "temperature": self.temperature,
#             "max_new_tokens": self.max_new_tokens,
#             "echo": False,
#             "top_p": self.top_p,
#         }
#         conv = get_conversation_template(self.model_name)
#         for history_item in messages:
#             role = history_item["role"]
#             content = history_item["content"]
#             if role == "user":
#                 conv.append_message(conv.roles[0], content)
#             elif role == "assistant":
#                 conv.append_message(conv.roles[1], content)
#             else:
#                 raise ValueError(f"Unknown role: {role}")
#         conv.append_message(conv.roles[1], None)
#         prompt = conv.get_prompt()

#         # If attention tracking is enabled, split prompt into semantic segments
#         segment_ranges = None
#         if self.enable_attention_tracking:
#             # Load tokenizer once
#             from transformers import AutoTokenizer
#             from eval_agent.utils.prompt_segmentation import segment_prompt, get_segment_token_ranges

#             print(f"[DEBUG] Attention tracking enabled")
#             # print(f"\n{'='*80}")
#             # print(f"[PROMPT TO BE SEGMENTED]")
#             # print(f"{'='*80}")
#             # print(prompt)
#             # print(f"{'='*80}\n")

#             tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)

#             # Use the specialized prompt segmentation module
#             segments = segment_prompt(prompt)
#             print(f"[DEBUG] Segmented prompt into {len(segments)} segments")

#             # # Print each segment for verification
#             # print(f"\n{'='*80}")
#             # print(f"[SEGMENTS]")
#             # print(f"{'='*80}")
#             # for i, seg in enumerate(segments):
#             #     print(f"\n--- Segment {i} (length: {len(seg)} chars) ---")
#             #     print(seg[:200] + ("..." if len(seg) > 200 else ""))  # Print first 200 chars
#             # print(f"{'='*80}\n")

#             segment_ranges = get_segment_token_ranges(prompt, segments, tokenizer)
#             # Convert tuples to lists for JSON serialization
#             segment_ranges = [list(r) for r in segment_ranges]
#             print(f"[DEBUG] Segment ranges: {segment_ranges}")

#             gen_params["return_attentions"] = True
#             gen_params["segment_ranges"] = segment_ranges
#             print(f"[DEBUG] Added attention params to gen_params")

#         new_stop = set()
#         _add_to_set(self.stop_words, new_stop)
#         _add_to_set(conv.stop_str, new_stop)
#         gen_params.update(
#             {
#                 "prompt": prompt,
#                 "stop": list(new_stop),
#                 "stop_token_ids": conv.stop_token_ids,
#             }
#         )
#         headers = {"User-Agent": "FastChat Client"}
#         for _ in range(3):
#             try:
#                 response = requests.post(
#                     controller_addr + "/worker_generate_stream",
#                     headers=headers,
#                     json=gen_params,
#                     stream=True,
#                     timeout=120,
#                 )
#                 text = ""
#                 segment_attention = None
#                 for line in response.iter_lines(decode_unicode=False, delimiter=b"\0"):
#                     if line:
#                         data = json.loads(line)
#                         if data["error_code"] != 0:
#                             assert False, data["text"]
#                         text = data["text"]
#                         # Collect attention vector if present
#                         if "segment_attention" in data:
#                             segment_attention = data["segment_attention"]
#                             print(f"[DEBUG] Received segment_attention: {segment_attention}")

#                 # Store attention vector for this step
#                 if self.enable_attention_tracking and segment_attention is not None:
#                     self.attention_vectors.append(segment_attention)
#                     self.segment_ranges_history.append(segment_ranges)
#                     print(f"[DEBUG] Stored attention vector, total vectors: {len(self.attention_vectors)}")
#                 elif self.enable_attention_tracking:
#                     print(f"[DEBUG] Attention tracking enabled but no segment_attention received")

#                 return text
#             # if timeout or connection error, retry
#             except Timeout:
#                 print("Timeout, retrying...")
#             except ConnectionError:
#                 print("Connection error, retrying...")
#             time.sleep(5)
#         else:
#             raise Exception("Timeout after 3 retries.")

import json
import time
import logging
import re
from typing import List, Dict, Union, Any, Tuple
import requests
from fastchat.model.model_adapter import get_conversation_template
from requests.exceptions import Timeout, ConnectionError

from .base import LMAgent

logger = logging.getLogger("agent_frame")


def _add_to_set(s, new_stop):
    if not s:
        return
    if isinstance(s, str):
        new_stop.add(s)
    else:
        new_stop.update(s)


OBSERVATION_BLOCK_PATTERN = re.compile(
    r"\[INST\]\s*Observation:.*?\[/INST\]",
    re.DOTALL,
)

DEFAULT_SELECTED_HEADS: List[Tuple[int, int]] = [
    (17, 18),
    (17, 19),
    (19, 15),
    (19, 17),
    (19, 22),
]


def _merge_ranges(ranges: List[List[int]]) -> List[List[int]]:
    """Merge overlapping/adjacent [start, end) ranges."""
    if not ranges:
        return []
    sorted_ranges = sorted(ranges, key=lambda x: (x[0], x[1]))
    merged = [sorted_ranges[0][:]]
    for start, end in sorted_ranges[1:]:
        last = merged[-1]
        if start <= last[1]:
            last[1] = max(last[1], end)
        else:
            merged.append([start, end])
    return merged


def _compute_observation_excluded_token_ranges(prompt: str, tokenizer) -> List[List[int]]:
    """
    Compute token ranges for [INST] Observation ... [/INST], excluding [/INST] itself.
    Returned ranges are [start, end), token-index based.
    """
    char_ranges = []
    end_tag = "[/INST]"
    for match in OBSERVATION_BLOCK_PATTERN.finditer(prompt):
        char_start = match.start()
        char_end_exclusive = max(char_start, match.end() - len(end_tag))
        if char_end_exclusive > char_start:
            char_ranges.append((char_start, char_end_exclusive))

    if not char_ranges:
        return []

    encoded = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    offset_mapping = encoded.get("offset_mapping")
    excluded_token_ranges: List[List[int]] = []

    if offset_mapping is not None:
        for char_start, char_end in char_ranges:
            token_start = None
            token_end = None
            for idx, (off_start, off_end) in enumerate(offset_mapping):
                if off_end <= char_start:
                    continue
                token_start = idx
                break
            if token_start is None:
                continue

            token_end = token_start
            for idx in range(token_start, len(offset_mapping)):
                off_start, _ = offset_mapping[idx]
                if off_start >= char_end:
                    break
                token_end = idx + 1

            if token_end > token_start:
                excluded_token_ranges.append([token_start, token_end])
    else:
        # Fallback when tokenizer does not provide offset mapping.
        for char_start, char_end in char_ranges:
            token_start = len(
                tokenizer(prompt[:char_start], add_special_tokens=False)["input_ids"]
            )
            token_end = len(
                tokenizer(prompt[:char_end], add_special_tokens=False)["input_ids"]
            )
            if token_end > token_start:
                excluded_token_ranges.append([token_start, token_end])

    return _merge_ranges(excluded_token_ranges)


class FastChatAgent(LMAgent):
    """This agent is a test agent, which does nothing. (return empty string for each action)"""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.controller_address = config["controller_address"]
        self.model_name = config["model_name"]
        self.temperature = config.get("temperature", 0)
        self.max_new_tokens = config.get("max_new_tokens", 512)
        self.top_p = config.get("top_p", 0)
        self.segmentation_task = config.get("segmentation_task", "alfworld")
        self.attention_use_hooks = bool(config.get("attention_use_hooks", False))
        self.attention_selected_heads = config.get(
            "attention_selected_heads", DEFAULT_SELECTED_HEADS
        )

        # Attention tracking
        self.enable_attention_tracking = False
        self.attention_vectors = []          # List of attention vectors, one per step
        self.segment_ranges_history = []     # Store segment_ranges for each step
        self.per_head_attention_vectors = [] # List of per-head attention dicts, one per step
        self.tokenizer = None                # Lazy-loaded tokenizer for attention tracking

    def reset_attention_tracking(self):
        """Reset attention tracking for a new task."""
        self.attention_vectors = []
        self.segment_ranges_history = []
        self.per_head_attention_vectors = []

    def get_attention_matrix(self):
        """Get the collected attention matrix (raw)."""
        return self.attention_vectors

    def get_per_head_attention_vectors(self):
        """Get the collected per-head attention vectors."""
        return self.per_head_attention_vectors

    def get_normed_attention_matrix(self):
        """
        Get the normed attention matrix.

        For each step:
        1. Multiply attention vector by total token count for that step
        2. Remove first 3 and last 1 attention scores
        """
        normed_matrix = []

        for attn_vec, seg_ranges in zip(self.attention_vectors, self.segment_ranges_history):
            total_tokens = seg_ranges[-1][1] if seg_ranges else 0
            normed_vec = [score * total_tokens for score in attn_vec]

            if len(normed_vec) > 4:
                normed_vec = normed_vec[3:-1]

            normed_matrix.append(normed_vec)

        return normed_matrix

    def __call__(self, messages: List[dict]) -> str:
        controller_addr = self.controller_address
        worker_addr = controller_addr
        if worker_addr == "":
            raise ValueError

        gen_params = {
            "model": self.model_name,
            "temperature": self.temperature,
            "max_new_tokens": self.max_new_tokens,
            "echo": False,
            "top_p": self.top_p,
        }

        conv = get_conversation_template(self.model_name)
        for history_item in messages:
            role = history_item["role"]
            content = history_item["content"]
            if role == "user":
                conv.append_message(conv.roles[0], content)
            elif role == "assistant":
                conv.append_message(conv.roles[1], content)
            else:
                raise ValueError(f"Unknown role: {role}")

        conv.append_message(conv.roles[1], None)
        prompt = conv.get_prompt()

        segment_ranges = None
        if self.enable_attention_tracking:
            from transformers import AutoTokenizer
            from eval_agent.utils.prompt_segmentation import (
                segment_prompt,
                get_segment_token_ranges,
            )

            # Load tokenizer once and cache it
            if self.tokenizer is None:
                print(f"[AGENT DEBUG] Loading tokenizer for {self.model_name}")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name, trust_remote_code=True
                )
                print(f"[AGENT DEBUG] Tokenizer loaded successfully")

            segments = segment_prompt(prompt, task_name=self.segmentation_task)
            segment_ranges = get_segment_token_ranges(prompt, segments, self.tokenizer)
            segment_ranges = [list(r) for r in segment_ranges]

            gen_params["return_attentions"] = True
            gen_params["segment_ranges"] = segment_ranges
            gen_params["use_attention_hooks"] = self.attention_use_hooks
            gen_params["selected_heads"] = self.attention_selected_heads
            # Exclude Observation tokens from segment attention (SciWorld + AlfWorld).
            if str(self.segmentation_task).strip().lower() in {"sciworld", "alfworld"}:
                excluded_token_ranges = _compute_observation_excluded_token_ranges(
                    prompt, self.tokenizer
                )
                if excluded_token_ranges:
                    gen_params["excluded_token_ranges"] = excluded_token_ranges

        new_stop = set()
        _add_to_set(self.stop_words, new_stop)
        _add_to_set(conv.stop_str, new_stop)

        gen_params.update(
            {
                "prompt": prompt,
                "stop": list(new_stop),
                "stop_token_ids": conv.stop_token_ids,
            }
        )

        headers = {"User-Agent": "FastChat Client"}

        for _ in range(3):
            try:
                response = requests.post(
                    controller_addr + "/worker_generate_stream",
                    headers=headers,
                    json=gen_params,
                    stream=True,
                    timeout=120,
                )

                text = ""
                segment_attention = None
                per_head_attention = None
                prompt_token_count = None

                for line in response.iter_lines(
                    decode_unicode=False, delimiter=b"\0"
                ):
                    if line:
                        data = json.loads(line)
                        if data["error_code"] != 0:
                            assert False, data["text"]
                        text = data["text"]
                        if "segment_attention" in data:
                            segment_attention = data["segment_attention"]
                        if "per_head_attention" in data:
                            per_head_attention = data["per_head_attention"]
                        if "prompt_token_count" in data:
                            prompt_token_count = data["prompt_token_count"]

                if self.enable_attention_tracking and segment_attention is not None:
                    self.attention_vectors.append(segment_attention)
                    self.segment_ranges_history.append(segment_ranges)
                    print(f"[AGENT DEBUG] Stored segment_attention, total vectors: {len(self.attention_vectors)}")
                    if per_head_attention is not None:
                        # Create a combined dict with per_head_attention and prompt_token_count
                        step_data = {
                            "per_head_attention": per_head_attention,
                            "prompt_token_count": prompt_token_count
                        }
                        self.per_head_attention_vectors.append(step_data)
                        print(f"[AGENT DEBUG] Stored per_head_attention with {len(per_head_attention)} heads, prompt_tokens: {prompt_token_count}, total steps: {len(self.per_head_attention_vectors)}")
                    else:
                        print(f"[AGENT DEBUG] per_head_attention is None!")
                elif self.enable_attention_tracking:
                    print(
                        "[DEBUG] Attention tracking enabled but no segment_attention received"
                    )

                return text

            except Timeout:
                pass
            except ConnectionError:
                pass

            time.sleep(5)

        raise Exception("Timeout after 3 retries.")
