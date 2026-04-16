from importlib.resources import contents
import torch
import json 
import re
from collections import defaultdict
import os
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from .tensor_helper import TensorHelper, TensorConfig
from .persuasion_utils import *
from verl import DataProto
from verl.utils.tracking import Tracking
import shutil
import numpy as np 
import requests
import json_repair
import copy
import logging
import time
from pathlib import Path
import uuid
import json
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
import asyncio
import requests
from openai import OpenAI
from concurrent.futures import ThreadPoolExecutor, as_completed
logging.basicConfig(level=logging.INFO)
import os
import json
import uuid
import traceback
import threading
@dataclass
class GenerationConfig:
    max_start_length: int
    max_prompt_length: int 
    max_response_length: int
    max_obs_length: int
    num_gpus: int
    no_think_rl: bool=False
    search_url: str = None
    topk: int = 3
    nurse_system_message: dict | None = None
    max_turns_conversation: int = 60
    allowed_strategies: list[str] = None
    enforce_strategies: bool = True
    patient_server_url: str | None = None   
    patient_batch_size: int = 16
    patient_timeout_s: float = 60.0

class SingleVisitGenerationManager:
    def __init__(
        self,
        nurse_tokenizer,
        actor_rollout_wg,
        config: GenerationConfig,
        patient_model=None,
        async_rollout_manager=None,
        is_validation: bool = False,
    ):
        self.tokenizer = nurse_tokenizer
        self.actor_rollout_wg = actor_rollout_wg
        self.async_rollout_manager = async_rollout_manager
        self.config = config
        self.is_validation = is_validation
        self.patient_client = OpenAI()
        self.patient_model = patient_model or "gpt-5.4-nano"
        self.patient_http = requests.Session()

        self.tensor_fn = TensorHelper(TensorConfig(
            pad_token_id=nurse_tokenizer.pad_token_id,
            max_prompt_length=config.max_prompt_length,
            max_obs_length=config.max_obs_length,
            max_start_length=config.max_start_length
        ))
        
        self.assistant_prefix = self._build_assistant_prefix()

        class ConversationLogger:
            def __init__(self, base_dir, wipe=True):
                run_id = os.environ.get("RUN_ID")
                self.run_dir = os.path.join(base_dir, run_id)
                # if wipe and os.path.exists(self.run_dir):
                #     shutil.rmtree(self.run_dir)
                os.makedirs(self.run_dir, exist_ok=True)

                self.batch_idx = 0
                self.file = None

            def start_batch(self, batch_idx: int):
                if self.file:
                    self.file.close()

                path = os.path.join(self.run_dir, f"batch_{batch_idx:04d}.jsonl")
                self.file = open(path, "w", buffering=1)
                self.batch_idx = batch_idx

            def log_turn(self, record: dict):
                assert self.file is not None, "Call start_batch() first"
                self.file.write(json.dumps(record, ensure_ascii=False) + "\n")

            def close(self):
                if self.file:
                    self.file.close()

        
        self.conv_logger = ConversationLogger(
            base_dir="/home/jwang/Project/persuasion_rl_single_turn/log",
            wipe=not is_validation
        )

    @staticmethod
    def _norm_str(s: str) -> str:
        return re.sub(r"\s+", " ", str(s).strip()).lower()

    def _coerce_strategy_list(self, x) -> list[str]:
        if x is None:
            return []
        if isinstance(x, list):
            return [str(t).strip() for t in x if str(t).strip()]
        if isinstance(x, str):
            s = x.strip()
            # try parse as json list
            try:
                obj = json_repair.loads(s)
                if isinstance(obj, list):
                    return [str(t).strip() for t in obj if str(t).strip()]
            except Exception:
                pass
            # fallback: split
            parts = re.split(r"[,\n;]+", s)
            return [p.strip() for p in parts if p.strip()]
        return []

    def _strategy_list_is_valid(self, strategy_list: list[str]) -> bool:
        if not self.config.enforce_strategies:
            return True
        if self.config.allowed_strategies is None:
            return False
        allowed = {self._norm_str(s) for s in self.config.allowed_strategies}
        return all(self._norm_str(s) in allowed for s in strategy_list)

    @staticmethod
    def _parse_rating_from_text(text: str):
        # Looks for: "persuasion_rating": 7   OR persuasion_rating: 7
        if not isinstance(text, str):
            return None
        m = re.search(r'persuasion_rating"\s*:\s*([0-9]+(\.[0-9]+)?)', text)
        if not m:
            m = re.search(r"persuasion_rating\s*:\s*([0-9]+(\.[0-9]+)?)", text)
        if not m:
            return None
        try:
            return float(m.group(1))
        except Exception:
            return None
    
    def _extract_initial_ratings(self, patient_prompt_input_ids: torch.Tensor) -> list[float | None]:
        patient_prompts = self.tokenizer.batch_decode(patient_prompt_input_ids, skip_special_tokens=True)
        return [self._parse_rating_from_text(p) for p in patient_prompts]

    def _build_assistant_prefix(self) -> torch.Tensor:
        ids = self.tokenizer.apply_chat_template(
            [{"role": "assistant", "content": ""}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False
        )
        return ids

    def _batch_tokenize(self, responses: List[str]) -> torch.Tensor:
        """Tokenize a batch of responses."""
        return self.tokenizer(
            responses, 
            add_special_tokens=False, 
            return_tensors='pt', 
            padding="longest"
        )['input_ids']

    def _truncate_text_tokens(self, text: str, max_tokens: int) -> str:
        ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        ids = ids[:max_tokens]
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    def _patient_respond_batch(self, conversations: list[list[dict]], max_tokens: int | None = None) -> list[str]:
        """
        conversations: List[conversation], where conversation is
                List[{"role": "system"|"user"|"assistant", "content": str}]
        Returns:
            list[str], each ideally a JSON string like:
            {"response": "...", "persuasion_rating": 7}
        """
        out: list[str] = []
        bs = max(1, int(getattr(self.config, "patient_batch_size", 8)))

        def _sanitize_text(x) -> str:
            if x is None:
                return ""
            if not isinstance(x, str):
                x = str(x)

            # 去掉坏掉的 unicode / surrogate
            x = x.encode("utf-8", errors="replace").decode("utf-8", errors="replace")

            # 可选：去掉 NUL
            x = x.replace("\x00", " ")
            return x

        def _normalize_conversation(conversation: list[dict]) -> list[dict]:
            safe_conversation = []
            for m in conversation:
                role = m.get("role", "user")
                if role not in {"system", "user", "assistant"}:
                    role = "user"

                content = _sanitize_text(m.get("content", ""))

                safe_conversation.append({
                    "role": role,
                    "content": content,
                })
            return safe_conversation

        def _one_call(conversation: list[dict]) -> str:
            req_id = str(uuid.uuid4())
            debug_dir = "/tmp/openai_patient_debug"
            os.makedirs(debug_dir, exist_ok=True)

            safe_conversation = _normalize_conversation(conversation)

            payload = {
                "model": self.patient_model,
                "messages": safe_conversation,
                "temperature": 0.7,
                "max_completion_tokens": max_tokens or 256,
                "response_format": {"type": "json_object"},
            }

            try:
                # 本地先验证一遍，确保 payload 真能变成合法 utf-8 JSON
                json.dumps(payload, ensure_ascii=False).encode("utf-8")

                completion = self.patient_client.chat.completions.create(**payload)
                content = completion.choices[0].message.content

                if content is None:
                    return json.dumps(
                        {
                            "response": "",
                            "persuasion_rating": 1,
                        },
                        ensure_ascii=False,
                    )
                return content

            except Exception as e:
                err_path = os.path.join(debug_dir, f"{req_id}.error.txt")
                raw_path = os.path.join(debug_dir, f"{req_id}.payload.json")
                meta_path = os.path.join(debug_dir, f"{req_id}.meta.txt")

                # 1) 保存清洗后的 payload
                try:
                    with open(raw_path, "w", encoding="utf-8") as f:
                        json.dump(payload, f, ensure_ascii=False, indent=2)
                except Exception as dump_e:
                    with open(raw_path, "w", encoding="utf-8") as f:
                        f.write(f"payload dump failed: {repr(dump_e)}\n")
                        f.write(repr(payload))

                # 2) 保存异常 traceback
                with open(err_path, "w", encoding="utf-8") as f:
                    f.write(f"Exception type: {type(e).__name__}\n")
                    f.write(f"Exception repr: {repr(e)}\n\n")
                    f.write(traceback.format_exc())

                # 3) 保存辅助信息：原始 conversation 和清洗后的对比
                with open(meta_path, "w", encoding="utf-8") as f:
                    f.write(f"thread_id={threading.get_ident()}\n")
                    f.write(f"num_messages={len(conversation)}\n")

                    for i, (orig_m, safe_m) in enumerate(zip(conversation, safe_conversation)):
                        orig_role = orig_m.get("role", None)
                        orig_content = orig_m.get("content", None)
                        safe_content = safe_m.get("content", None)

                        f.write(f"\n--- message[{i}] ---\n")
                        f.write(f"role={repr(orig_role)}\n")
                        f.write(f"type(orig_content)={type(orig_content)}\n")

                        if isinstance(orig_content, str):
                            f.write(f"orig_len={len(orig_content)}\n")
                            try:
                                orig_content.encode('utf-8')
                                f.write("orig_utf8_ok=True\n")
                            except Exception as enc_e:
                                f.write(f"orig_utf8_ok=False: {repr(enc_e)}\n")
                            f.write(f"orig_repr={repr(orig_content[:1000])}\n")
                        else:
                            f.write(f"orig_content_repr={repr(orig_content)}\n")

                        if isinstance(safe_content, str):
                            f.write(f"safe_len={len(safe_content)}\n")
                            try:
                                safe_content.encode('utf-8')
                                f.write("safe_utf8_ok=True\n")
                            except Exception as enc_e:
                                f.write(f"safe_utf8_ok=False: {repr(enc_e)}\n")
                            f.write(f"safe_repr={repr(safe_content[:1000])}\n")

                logging.exception(f"OpenAI patient call failed. req_id={req_id}")

                return json.dumps(
                    {
                        "response": "",
                        "persuasion_rating": 1,
                    },
                    ensure_ascii=False,
                )

        for s in range(0, len(conversations), bs):
            chunk = conversations[s:s + bs]
            chunk_out = [None] * len(chunk)

            with ThreadPoolExecutor(max_workers=bs) as ex:
                future_to_idx = {
                    ex.submit(_one_call, conv): i
                    for i, conv in enumerate(chunk)
                }

                for fut in as_completed(future_to_idx):
                    i = future_to_idx[fut]
                    try:
                        chunk_out[i] = fut.result()
                    except Exception as e:
                        logging.exception(f"Patient batch future failed: {e}")
                        chunk_out[i] = json.dumps(
                            {
                                "response": "",
                                "persuasion_rating": 1,
                            },
                            ensure_ascii=False,
                        )

            out.extend(chunk_out)

        return out

    # def _patient_respond_batch(self, conversations: list[list[dict]], max_tokens: int | None = None) -> list[str]:
    #     """
    #     conversations: List[conversation], where conversation is List[{"role","content"}]
    #     Returns: list[str] raw model outputs (same length, same order)
    #     """
    #     import requests 
    #     assert self.config.patient_server_url, "config.patient_server_url must be set"
    #     url = self.config.patient_server_url.rstrip("/") + "/respond_batch"

    #     reqs = []
    #     for conv in conversations:
    #         reqs.append({
    #             "conversation": conv,
    #             "max_tokens": max_tokens,
    #         })

    #     out: list[str] = []
    #     bs = max(1, int(getattr(self.config, "patient_batch_size", 8)))
    #     timeout = float(getattr(self.config, "patient_timeout_s", 60.0))

    #     for s in range(0, len(reqs), bs):
    #         chunk = reqs[s:s+bs]
    #         payload = {"requests": chunk}

    #         r = requests.post(url, json=payload, timeout=timeout)
    #         r.raise_for_status()
    #         j = r.json()

    #         responses = j.get("responses", None)
    #         if responses is None or len(responses) != len(chunk):
    #             raise RuntimeError(f"Bad patient batch response: expected {len(chunk)} got {None if responses is None else len(responses)}")

    #         out.extend(responses)

    #     return out

    def _get_strategy_field(self, obj: dict):
        # Priority order (add any aliases you’ve seen in the wild)
        for k in ("strategy_list", "strategy", "strategies", "strategies_list"):
            if k in obj:
                return obj.get(k)
        return None
    
    def _get_response_field(self, obj: dict):
        for k in ("response", "content", "answer", "message", "text"):
            if k in obj:
                return obj.get(k)
        return None

    def _postprocess_responses(
        self,
        responses: torch.Tensor
    ) -> Tuple[torch.Tensor, List[str], List[list[str]], List[int]]:
        decoded = self.tokenizer.batch_decode(responses, skip_special_tokens=True)

        responses_str: list[str] = []
        strategy_lists: list[list[str]] = []
        format_ok_list: list[int] = []

        for resp in decoded:
            response_text = None
            strategy_list = []
            format_ok = 0

            # Clean obvious junk first
            resp = resp.strip()
            resp = resp.replace("<think>", "")
            resp = resp.replace("</think>", "")
            resp = resp.replace("\n", " ")
            resp = re.sub(r"\bassistant\b", "", resp, flags=re.IGNORECASE)
            resp = re.sub(r"\s+", " ", resp).strip()

            # 1) First try to parse the whole cleaned response as JSON
            try:
                obj = json_repair.loads(resp)
                if isinstance(obj, dict):
                    response_text = self._get_response_field(obj)
                    raw_strat = self._get_strategy_field(obj)
                    strategy_list = self._coerce_strategy_list(raw_strat)
                    format_ok = int(raw_strat is not None)
            except Exception:
                pass

            # 2) If whole-string parse failed, try extracting a JSON object substring
            if response_text is None and not strategy_list:
                try:
                    json_match = re.search(r"\{.*\}", resp, flags=re.DOTALL)
                    if json_match:
                        obj = json_repair.loads(json_match.group())
                        if isinstance(obj, dict):
                            response_text = self._get_response_field(obj)
                            raw_strat = self._get_strategy_field(obj)
                            strategy_list = self._coerce_strategy_list(raw_strat)
                            format_ok = int(raw_strat is not None)
                except Exception:
                    pass

            # 3) Regex fallback for response-like field
            if response_text is None:
                resp_match = re.search(
                    r'"(?:response|content|answer|message|text)"\s*:\s*"([^"]+)"',
                    resp,
                    flags=re.DOTALL
                )
                if resp_match:
                    response_text = resp_match.group(1)

            # 4) Regex fallback for strategy-like field
            if not strategy_list:
                strat_match = re.search(
                    r'"(?:strategy_list|strategy|strategies|strategies_list)"\s*:\s*(\[[^\]]*\]|"[^"]*")',
                    resp,
                    flags=re.DOTALL
                )
                if strat_match:
                    raw = strat_match.group(1)
                    strategy_list = self._coerce_strategy_list(raw)
                    format_ok = 1

            # 5) Final fallback: use cleaned raw text as response
            if response_text is None:
                response_text = resp

            format_ok = int(
                response_text is not None and
                str(response_text).strip() != "" and
                len(strategy_list) > 0
            )

            # Normalize response_text -> string
            if isinstance(response_text, str):
                responses_str.append(response_text.strip())
            elif isinstance(response_text, list):
                responses_str.append(", ".join([str(x) for x in response_text]).strip())
            else:
                responses_str.append(str(response_text).strip())


            strategy_lists.append(strategy_list)
            format_ok_list.append(int(format_ok))

        device = responses.device
        tok_list = [self._wrap_as_assistant_tokens(t) for t in responses_str]

        max_len = max(t.shape[1] for t in tok_list) if tok_list else 0
        pad_id = self.tokenizer.pad_token_id

        padded_list = []
        for t in tok_list:
            if t.shape[1] < max_len:
                padding = torch.full(
                    (t.shape[0], max_len - t.shape[1]),
                    pad_id,
                    dtype=t.dtype,
                    device=t.device
                )
                t = torch.cat([t, padding], dim=1)
            padded_list.append(t)

        responses_tok = (
            torch.cat(padded_list, dim=0).to(device)
            if padded_list else torch.empty((0, 0), device=device, dtype=torch.long)
        )

        return responses_tok, responses_str, strategy_lists, format_ok_list

    # def _postprocess_responses(
    #     self,
    #     responses: torch.Tensor
    # ) -> Tuple[torch.Tensor, List[str], List[list[str]], List[int]]:
    #     """
    #     Extract:
    #     - response (str)
    #     - strategy_list (list[str])
    #     - format_ok (0/1): whether we parsed a dict with required keys
    #     """
    #     decoded = self.tokenizer.batch_decode(responses, skip_special_tokens=True)

    #     responses_str: list[str] = []
    #     strategy_lists: list[list[str]] = []
    #     format_ok_list: list[int] = []

    #     for resp in decoded:
    #         response_text = None
    #         strategy_list = []
    #         format_ok = 0

    #         # Preferred: repair + load JSON object
    #         try:
    #             # Try to find a JSON object substring
    #             # json_match = re.search(r"\{.*\}", resp, flags=re.DOTALL)
    #             resp = resp.strip()
    #             resp = resp.replace("<think>", "")
    #             resp = resp.replace("</think>", "")
    #             resp = resp.replace("\n", " ")
    #             resp = re.sub(r"\bassistant\b", "", resp, flags=re.IGNORECASE)
    #             resp = re.sub(r"\s+", " ", resp).strip()

    #             json_match = re.search(r"\{.*?\}", resp, flags=re.DOTALL)
    #             if json_match:
    #                 obj = json_repair.loads(json_match.group())
    #                 if isinstance(obj, dict):
    #                     # response_text = obj.get("response", None)
    #                     response_text = self._get_response_field(obj)

    #                     raw_strat = self._get_strategy_field(obj)
    #                     strategy_list = self._coerce_strategy_list(raw_strat)
    #                     # consider format ok if we got a response AND at least one strat key existed
    #                     format_ok = int(raw_strat is not None)
    #         except Exception:
    #             pass

    #         # Fallback: regex extract response
    #         if response_text is None:
    #             resp_match = re.search(
    #                 r'"(?:response|content|answer|message|text)"\s*:\s*"([^"]+)"',
    #                 resp,
    #                 flags=re.DOTALL
    #             )
    #             if resp_match:
    #                 response_text = resp_match.group(1)

    #         # Fallback: regex extract strategy_list (string)
    #         if not strategy_list:
    #             # strat_match = re.search(r'"strategy_list"\s*:\s*(\[[^\]]*\]|"[^"]*")', resp, flags=re.DOTALL)
    #             # if strat_match:
    #             #     raw = strat_match.group(1)
    #             #     strategy_list = self._coerce_strategy_list(raw)
    #             strat_match = re.search(
    #                 r'"(?:strategy_list|strategy|strategies|strategies_list)"\s*:\s*(\[[^\]]*\]|"[^"]*")',
    #                 resp,
    #                 flags=re.DOTALL
    #             )
    #             if strat_match:
    #                 raw = strat_match.group(1)
    #                 strategy_list = self._coerce_strategy_list(raw)
    #                 format_ok = 1            

    #         # Normalize response_text -> string
    #         if isinstance(response_text, str):
    #             responses_str.append(response_text.strip())
    #         elif isinstance(response_text, list):
    #             responses_str.append(", ".join([str(x) for x in response_text]).strip())
    #         else:
    #             responses_str.append(str(response_text).strip())

    #         strategy_lists.append(strategy_list)
    #         format_ok_list.append(int(format_ok))

    #     # Wrap each response with assistant chat template and left-pad
    #     device = responses.device
    #     tok_list = [self._wrap_as_assistant_tokens(t) for t in responses_str]

    #     max_len = max(t.shape[1] for t in tok_list) if tok_list else 0
    #     pad_id = self.tokenizer.pad_token_id

    #     padded_list = []
    #     for t in tok_list:
    #         if t.shape[1] < max_len:
    #             padding = torch.full(
    #                 (t.shape[0], max_len - t.shape[1]),
    #                 pad_id,
    #                 dtype=t.dtype,
    #                 device=t.device
    #             )
    #             t = torch.cat([t, padding], dim=1)
    #         padded_list.append(t)

    #     responses_tok = torch.cat(padded_list, dim=0).to(device) if padded_list else torch.empty((0, 0), device=device)

    #     return responses_tok, responses_str, strategy_lists, format_ok_list

    # def _postprocess_responses(
    #     self,
    #     responses: torch.Tensor
    # ) -> Tuple[torch.Tensor, List[str], List[str]]:
    #     """
    #     Postprocess model outputs that are JSON-formatted strings.

    #     Extracts:
    #     - 'response'  -> nurse action text (used for GRPO)
    #     - 'strategy'  -> metadata only (logging / analysis)

    #     Returns:
    #     responses_tok: tokenized nurse responses
    #     responses_str: list[str] nurse responses
    #     strategies:    list[str] strategies (empty string if missing)
    #     """

        # decoded = self.tokenizer.batch_decode(
        #     responses,
        #     skip_special_tokens=True
        # )

        # responses_str = []
        # strategies = []

        # for resp in decoded:
        #     response_text = None
        #     strategy_text = ""

            # --------------------------------------------------
            # 1. Try strict JSON extraction (preferred path)
            # --------------------------------------------------
            # try:
            #     json_match = re.search(r"\{.*\}", resp, flags=re.DOTALL)
            #     if json_match:
            #         obj = json.loads(json_match.group())
            #         if isinstance(obj, dict):
            #             response_text = obj.get("response", None)
            #             strategy_text = obj.get("strategy", "")
            # except Exception:
            #     pass

            # --------------------------------------------------
            # 2. Regex fallback (for mildly broken JSON)
            # --------------------------------------------------
            # if response_text is None:
            #     resp_match = re.search(
            #         r'"response"\s*:\s*"([^"]+)"',
            #         resp,
            #         flags=re.DOTALL
            #     )
            #     if resp_match:
            #         response_text = resp_match.group(1)

            # if not strategy_text:
            #     strat_match = re.search(
            #         r'"strategy"\s*:\s*"([^"]+)"',  # ← FIX: removed extra [
            #         resp,
            #         flags=re.DOTALL
            #     )
            #     if strat_match:
            #         strategy_text = strat_match.group(1)

            # --------------------------------------------------
            # 3. Absolute fallback (never crash training)
            # --------------------------------------------------
            # if response_text is None:
            #     response_text = resp.strip()
            # if isinstance(response_text, str):
            #     responses_str.append(response_text.strip())
            # elif isinstance(response_text, list):
            #     try: 
            #         if len(response_text) > 0:
            #             if isinstance(response_text[0], str):
            #                 responses_str.append(", ".join(response_text).strip())
            #             else:
            #                 responses_str.append("")
            #     except Exception as e:
            #         responses_str.append("")

            # if isinstance(strategy_text, str):
            #     strategies.append(strategy_text.strip())
            # elif isinstance(strategy_text, list):
            #     if len(strategy_text) > 0:
            #         if isinstance(strategy_text[0], str):
            #             strategies.append(", ".join(strategy_text).strip())
            #         else:
            #             strategies.append("")
            #     else:
            #         strategies.append("")
            # else:
            #     strategies.append("")

        # Tokenize ONLY the nurse response (action)
        # responses_tok = self._batch_tokenize(responses_str)
        
        # device = responses.device
        # tok_list = [self._wrap_as_assistant_tokens(t) for t in responses_str]
        # responses_tok = torch.cat(tok_list, dim=0).to(device)
        
        # device = responses.device

        # # Wrap each response with assistant chat template
        # tok_list = [self._wrap_as_assistant_tokens(t) for t in responses_str]

        # Pad to longest sequence
        # max_len = max(t.shape[1] for t in tok_list)
        # pad_id = self.tokenizer.pad_token_id

        # padded_list = []
        # for t in tok_list:
        #     if t.shape[1] < max_len:
        #         padding = torch.full(
        #             (t.shape[0], max_len - t.shape[1]),
        #             pad_id,
        #             dtype=t.dtype,
        #             device=t.device
        #         )
        #         t = torch.cat([t, padding], dim=1)  # left-pad
        #     padded_list.append(t)

        # responses_tok = torch.cat(padded_list, dim=0).to(device)

        # # tok_list = [self._wrap_as_assistant_tokens(t) for t in responses_str]
        # # responses_tok = torch.cat(tok_list, dim=0)
        # # responses_tok = self.tokenizer(
        # #     responses_str,
        # #     add_special_tokens=False,
        # #     return_tensors="pt",
        # #     padding="longest",
        # # )["input_ids"]

        # return responses_tok, responses_str, strategies

    def _assistant_gen_prefix(self) -> torch.Tensor:
        # This produces the token sequence that indicates the assistant should speak next.
        ids = self.tokenizer.apply_chat_template(
            [{"role": "assistant", "content": ""}],
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False
        )
        return ids
    # def _postprocess_responses(self, responses: torch.Tensor) -> torch.Tensor:
    #     ### this was for search r1 """Process responses to stop at search operation or answer operation."""
    #     ### process responses to stop at <reflection> 
    #     responses_str = self.tokenizer.batch_decode(
    #         responses, 
    #         skip_special_tokens=True
    #     )

    #     # responses_str = [resp.split('</search>')[0] + '</search>'
    #     #          if '</search>' in resp 
    #     #          else resp.split('</answer>')[0] + '</answer>'
    #     #          if '</answer>' in resp 
    #     #          else resp
    #     #          for resp in responses_str]  

    #     # this just helps keep in one reflection output from the model in case there are multiple <reflection> tags around. 
    #     responses_str = [resp.split('</nurse_response>')[0] + '</nurse_response>' if '</nurse_response>' in resp else resp for resp in responses_str] 
    
        
    #     responses = self._batch_tokenize(responses_str)
    #     return responses, responses_str
    def _sanitize_text(self, x: str) -> str:
        if x is None:
            return ""
        if not isinstance(x, str):
            x = str(x)

        # 把坏的 unicode / surrogate 清掉或替换掉
        x = x.encode("utf-8", errors="replace").decode("utf-8", errors="replace")
        x = x.replace("\x00", " ")
        return x
    def _wrap_as_assistant_tokens(self, text: str) -> torch.Tensor:
        text = self._sanitize_text(text)
        msgs = [{"role": "assistant", "content": text}]
        try:
            ids = self.tokenizer.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, return_tensors="pt", enable_thinking=False)
        except:
            import ipdb
            ipdb.set_trace()
        return ids

    def _wrap_as_user_tokens(self, text: str) -> torch.Tensor:
        msgs = [{"role": "user", "content": text}]
        ids = self.tokenizer.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=False, return_tensors="pt", enable_thinking=False
        )
        return ids

    def _process_next_obs(self, next_obs: List[str], device: torch.device) -> torch.Tensor:
        """Process next observations from environment."""
        tok_list = [self._wrap_as_user_tokens(t) for t in next_obs]
        
        max_len = max(t.shape[1] for t in tok_list)
        pad_id = self.tokenizer.pad_token_id

        padded_list = []
        for t in tok_list:
            if t.shape[1] < max_len:
                padding = torch.full(
                    (t.shape[0], max_len - t.shape[1]),
                    pad_id,
                    dtype=t.dtype,
                    device=t.device
                )
                t = torch.cat([t, padding], dim=1)  # left-pad
            padded_list.append(t)

        next_obs_ids = torch.cat(padded_list, dim=0).to(device)
        # next_obs_ids = torch.cat(tok_list, dim=0)
        
        if next_obs_ids.shape[1] > self.config.max_obs_length:
            next_obs_ids = next_obs_ids[:, :self.config.max_obs_length]
        # next_obs_ids = self.tokenizer(
        #     next_obs, 
        #     padding='longest',
        #     return_tensors='pt',
        #     add_special_tokens=False,  # Prevents adding special tokens
        # )['input_ids']
        next_obs_ids = next_obs_ids.to(device)
        
        return next_obs_ids

    def _update_rolling_state(
        self,
        previous_rollings: DataProto,
        responses_ids: torch.Tensor,
        next_obs_ids: torch.Tensor
    ) -> DataProto:
        """
        FULL-HISTORY UPDATE (Option 1)

        Appends:
        [previous context]
        + [nurse response tokens]
        + [patient observation tokens]
        """

        # --------------------------------------------------
        # 1. Concatenate rolling context + nurse + patient
        # --------------------------------------------------
        new_input_ids = self.tensor_fn.concatenate_with_padding([
            previous_rollings.batch['input_ids'],
            responses_ids,
            next_obs_ids,
        ])

        # --------------------------------------------------
        # 2. Attention mask + position ids
        # --------------------------------------------------
        new_attention_mask = self.tensor_fn.create_attention_mask(new_input_ids)
        new_position_ids = self.tensor_fn.create_position_ids(new_attention_mask)

        # --------------------------------------------------
        # 3. Truncate to max prompt length (left-truncate)
        # --------------------------------------------------
        effective_len = new_attention_mask.sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)

        new_input_ids = new_input_ids[:, -max_len:]
        new_attention_mask = new_attention_mask[:, -max_len:]
        new_position_ids = new_position_ids[:, -max_len:]

        # --------------------------------------------------
        # 4. Build new DataProto
        # --------------------------------------------------
        new_rollings = DataProto.from_dict({
            "input_ids": new_input_ids,
            "attention_mask": new_attention_mask,
            "position_ids": new_position_ids,
            "nurse_conversation_prompt_input_ids":
                previous_rollings.batch["nurse_conversation_prompt_input_ids"],
            "patient_conversation_prompt_input_ids":
                previous_rollings.batch["patient_conversation_prompt_input_ids"],
        })

        # --------------------------------------------------
        # 5. Carry over metadata
        # --------------------------------------------------
        if hasattr(previous_rollings, "non_tensor_batch"):
            new_rollings.non_tensor_batch = previous_rollings.non_tensor_batch

        new_rollings.meta_info = copy.deepcopy(previous_rollings.meta_info)

        return new_rollings


    def compute_format_reward(self, reflection_str: str) -> float:
        try:
            obj = json_repair.loads(reflection_str)

            required_keys = {"good_strategies", "bad_strategies", "final_reflection"}
            if not isinstance(obj, dict):
                return -1.0
            if set(obj.keys()) != required_keys:
                return -0.5

            if not isinstance(obj["good_strategies"], list):
                return -0.5
            if not isinstance(obj["bad_strategies"], list):
                return -0.5
            if not isinstance(obj["final_reflection"], str):
                return -0.5

            if len(obj["final_reflection"].strip()) < 10:
                return -0.2

            return +1.0  

        except Exception:
            return -1.0  


    def _info_masked_concatenate_with_padding(self,  #### use this to mask the whole conversation, and act only on the reflection. 
                prompt: torch.Tensor, 
                prompt_with_mask: torch.Tensor, 
                response: torch.Tensor, 
                info: torch.Tensor = None,
                pad_to_left: bool = True
            ) -> torch.Tensor:
        """Concatenate tensors and handle padding. Additionally, create a mask (info_mask) to cover the information block if it exists."""
        pad_id = self.tokenizer.pad_token_id
        tensors = [prompt, response]
        tensors_with_mask = [prompt_with_mask, response]
        if info is not None:
            tensors.append(info)
            info_mask = torch.full(info.size(), pad_id, dtype=info.dtype, device=info.device) # information mask
            tensors_with_mask.append(info_mask)
        
        concatenated = torch.cat(tensors, dim=1)
        concatenated_with_info = torch.cat(tensors_with_mask, dim=1)
        mask = concatenated != pad_id if pad_to_left else concatenated == pad_id
        sorted_indices = mask.to(torch.int64).argsort(dim=1, stable=True)
        padded_tensor = concatenated.gather(1, sorted_indices)
        padded_tensor_with_info = concatenated_with_info.gather(1, sorted_indices)

        return padded_tensor, padded_tensor_with_info, sorted_indices

    def _update_right_side(
        self,
        right_side: Dict,
        cur_tokens: torch.Tensor,
        cur_tokens_with_info_mask: torch.Tensor = None,
        cur_ref_id_mask: torch.Tensor = None,
        cur_turn_id_mask: torch.Tensor = None,   # NEW
    ) -> Dict:
        """
        Append tokens to:
        - responses
        - responses_with_info_mask
        - ref_id_mask (1 nurse, 0 patient)
        - turn_id_mask (turn index on nurse tokens, 0 otherwise)
        """
        if cur_tokens_with_info_mask is None:
            cur_tokens_with_info_mask = cur_tokens

        pad_id = self.tokenizer.pad_token_id

        new_responses = torch.cat([right_side["responses"], cur_tokens], dim=1)
        new_masked = torch.cat([right_side["responses_with_info_mask"], cur_tokens_with_info_mask], dim=1)

        prev_ref = right_side.get("ref_id_mask", torch.zeros_like(right_side["responses"]))
        cur_ref = cur_ref_id_mask if cur_ref_id_mask is not None else torch.zeros_like(cur_tokens)
        new_ref = torch.cat([prev_ref, cur_ref], dim=1).long()

        prev_turn = right_side.get("turn_id_mask", torch.zeros_like(right_side["responses"]))
        cur_turn = cur_turn_id_mask if cur_turn_id_mask is not None else torch.zeros_like(cur_tokens)
        new_turn = torch.cat([prev_turn, cur_turn], dim=1).long()

        attn = (new_responses != pad_id).long()
        effective_len = attn.sum(dim=1).max().item()
        max_len = min(self.config.max_response_length, effective_len)

        new_responses = new_responses[:, :max_len]
        new_masked = new_masked[:, :max_len]
        new_ref = new_ref[:, :max_len]
        new_turn = new_turn[:, :max_len]

        return {
            "responses": new_responses,
            "responses_with_info_mask": new_masked,
            "ref_id_mask": new_ref,
            "turn_id_mask": new_turn,   # NEW
        }

    # def _update_right_side(
    #     self,
    #     right_side: Dict,
    #     cur_tokens: torch.Tensor,
    #     cur_tokens_with_info_mask: torch.Tensor = None,
    #     cur_ref_id_mask: torch.Tensor = None,
    #     cur_turn_id_mask: torch.Tensor = None,   # NEW
    # ) -> Dict:
    #     """
    #     Append tokens to:
    #     - responses (true tokens)
    #     - responses_with_info_mask (masked version; defaults to true tokens)
    #     - ref_id_mask (1 on nurse tokens, 0 on patient tokens)
    #     """
    #     if cur_tokens_with_info_mask is None:
    #         cur_tokens_with_info_mask = cur_tokens

    #     pad_id = self.tokenizer.pad_token_id

        # Concatenate (no-left-pad shuffle; keep chronological order)
        # new_responses = torch.cat([right_side["responses"], cur_tokens], dim=1)
        # new_masked = torch.cat([right_side["responses_with_info_mask"], cur_tokens_with_info_mask], dim=1)

        # prev_ref = right_side.get("ref_id_mask", torch.zeros_like(right_side["responses"]))
        # cur_ref = cur_ref_id_mask if cur_ref_id_mask is not None else torch.zeros_like(cur_tokens)
        # new_ref = torch.cat([prev_ref, cur_ref], dim=1).long()

        # Truncate to max_response_length (keep most recent; consistent with your prompt truncation)
        # IMPORTANT: truncate all 3 tensors identically
        # attn = (new_responses != pad_id).long()
        # effective_len = attn.sum(dim=1).max().item()
        # max_len = min(self.config.max_response_length, effective_len)

        # new_responses = new_responses[:, :max_len]
        # new_masked = new_masked[:, :max_len]
        # new_ref = new_ref[:, :max_len]

        # return {
        #     "responses": new_responses,
        #     "responses_with_info_mask": new_masked,
        #     "ref_id_mask": new_ref,
        # }


    def _generate_with_gpu_padding(self, active_batch: DataProto) -> DataProto:
        """
            Wrapper for generation that handles multi-GPU padding requirements.
            if num_gpus <= 1, return self.actor_rollout_wg.generate_sequences(active_batch)
            if active_batch size is not divisible by num_gpus, pad with first sequence
            then remove padding from output
        """
        num_gpus = self.config.num_gpus
        if num_gpus <= 1:
            if not self.async_rollout_manager:
                return self.actor_rollout_wg.generate_sequences(active_batch)
            else:
                return self.async_rollout_manager.generate_sequences(active_batch)
            # return self.actor_rollout_wg.generate_sequences(active_batch)
            
        batch_size = active_batch.batch['input_ids'].shape[0]
        remainder = batch_size % num_gpus
        
        for key in active_batch.batch.keys():
            active_batch.batch[key] = active_batch.batch[key].long()
        if remainder == 0:
            # return self.actor_rollout_wg.generate_sequences(active_batch)
            if not self.async_rollout_manager:
                return self.actor_rollout_wg.generate_sequences(active_batch)
            else:
                return self.async_rollout_manager.generate_sequences(active_batch)

        # Add padding sequences
        padding_size = num_gpus - remainder
        padded_batch = {}
        
        for k, v in active_batch.batch.items():
            # Use first sequence as padding template
            pad_sequence = v[0:1].repeat(padding_size, *[1] * (len(v.shape) - 1))
            padded_batch[k] = torch.cat([v, pad_sequence], dim=0)

        padded_active_batch = DataProto.from_dict(padded_batch)
        padded_active_batch.meta_info = copy.deepcopy(active_batch.meta_info)

        for key in padded_active_batch.batch.keys():
            padded_active_batch.batch[key] = padded_active_batch.batch[key].long()

        if hasattr(active_batch, 'non_tensor_batch'):
            padded_non_tensor = {}
            for k, v in active_batch.non_tensor_batch.items():
                pad_sequence = np.repeat(v[0:1], padding_size, axis=0)
                padded_non_tensor[k] = np.concatenate([v, pad_sequence], axis=0)
            padded_active_batch.non_tensor_batch = padded_non_tensor

        # Generate with padded batch
        # padded_output = self.actor_rollout_wg.generate_sequences(padded_active_batch)
        if not self.async_rollout_manager:
            padded_output = self.actor_rollout_wg.generate_sequences(padded_active_batch)
        else:  
            padded_output = self.async_rollout_manager.generate_sequences(padded_active_batch)

        # Remove padding from output
        trimmed_batch = {k: v[:-padding_size] for k, v in padded_output.batch.items()}
        
        # Handle meta_info if present
        if hasattr(padded_output, 'meta_info') and padded_output.meta_info:
            trimmed_meta = {}
            for k, v in padded_output.meta_info.items():
                if isinstance(v, torch.Tensor):
                    trimmed_meta[k] = v[:-padding_size]
                else:
                    trimmed_meta[k] = v
            padded_output.meta_info = trimmed_meta
            
        padded_output.batch = trimmed_batch
        return padded_output

    def _wrap_as_assistant_tokens_batch(self, texts: List[str]) -> torch.Tensor:
        toks = [
            self.tokenizer.apply_chat_template(
                [{"role": "assistant", "content": t}],
                tokenize=True,
                add_generation_prompt=False,
                enable_thinking=False
            )
            for t in texts
        ]
        # pad to longest
        maxlen = max(len(x) for x in toks)
        pad = self.tokenizer.pad_token_id
        out = torch.full((len(toks), maxlen), pad, dtype=torch.long)
        for i, x in enumerate(toks):
            out[i, -len(x):] = torch.tensor(x, dtype=torch.long)  # left-pad to match your setup
        return out

    def run_llm_loop(self, gen_batch, initial_input_ids: torch.Tensor) -> Tuple[Dict, Dict]:
        """Run main LLM generation loop."""

        original_left_side = {'input_ids': initial_input_ids[:, -self.config.max_start_length:], 
                                'conversations': initial_input_ids[:, []]
                            }
        original_right_side = {
            'responses': initial_input_ids[:, []],
            'ref_id_mask': torch.zeros_like(initial_input_ids[:, []]),
            'turn_id_mask': torch.zeros_like(initial_input_ids[:, []]),  # NEW
            'responses_with_info_mask': initial_input_ids[:, []]
        }
        
        active_mask = torch.ones(gen_batch.batch['input_ids'].shape[0], dtype=torch.bool) # mask to see which samples are active and still generating. 
        turns_stats = torch.ones(gen_batch.batch['input_ids'].shape[0], dtype=torch.int) # number of times the turn stayed active. 
        valid_action_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int) # number of times the model produced a matching action. 
        valid_conversation_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int) # number of times search was valid. 
        rollings = gen_batch

        meta_info = copy.deepcopy(getattr(gen_batch, "meta_info", {}))
        B0 = gen_batch.batch['input_ids'].shape[0]
        initial_ratings = self._extract_initial_ratings(gen_batch.batch['patient_conversation_prompt_input_ids'])

        turn_strategy_valid: list[list[int]] = [[] for _ in range(B0)]
        turn_format_valid: list[list[int]] = [[] for _ in range(B0)]

        persuasion_scores  = [[] for _ in range(gen_batch.batch['input_ids'].shape[0])]  
        conversation_history = [[] for _ in range(gen_batch.batch['input_ids'].shape[0])]

        for step in range(self.config.max_turns_conversation):
            if not active_mask.sum():
                break

            rollings.batch = self.tensor_fn.cut_to_effective_len(
                rollings.batch,
                keys=['input_ids', 'attention_mask', 'position_ids']
            )

            if step == 0:
                initial_rolling = copy.deepcopy(rollings)
            
            # gen_output = self.actor_rollout_wg.generate_sequences(rollings)
            rollings_active = DataProto.from_dict({
                k: v[active_mask] for k, v in rollings.batch.items()
            })            
            rollings_active.meta_info = copy.deepcopy(rollings.meta_info)

            if hasattr(rollings, 'non_tensor_batch'):
                mask_np = active_mask.cpu().numpy()
                rollings_active.non_tensor_batch = {
                    k: v[mask_np] for k, v in rollings.non_tensor_batch.items()
            }

            gen_output = self._generate_with_gpu_padding(rollings_active) ## just generate the conversation response

            # meta_info = gen_output.meta_info   
            meta_info.update(gen_output.meta_info)         
            
            # responses_ids, responses_str = self.tensor_fn._example_level_pad(responses_ids, responses_str, active_mask)
            # responses_ids_active, responses_str_active, strategy_str_active = self._postprocess_responses(gen_output.batch['responses'])
            responses_ids_active, responses_str_active, strategy_list_active, format_ok_active = self._postprocess_responses(
                gen_output.batch['responses']
            )
            assert responses_ids_active.shape[0] == active_mask.sum().item()
            B = rollings.batch["input_ids"].shape[0]
            T = responses_ids_active.shape[1]
            pad_id = self.tokenizer.pad_token_id

            responses_ids = torch.full(
                (B, T),
                pad_id,
                dtype=responses_ids_active.dtype,
                device=responses_ids_active.device,
            )
            responses_str = [""] * B
            strategy_list = [[] for _ in range(B)]       # NEW: list[list[str]]
            format_ok = [0] * B 
            active_indices = active_mask.nonzero(as_tuple=True)[0]

            for j, idx in enumerate(active_indices.tolist()):
                responses_ids[idx] = responses_ids_active[j]
                responses_str[idx] = responses_str_active[j]
                strategy_list[idx] = strategy_list_active[j]
                format_ok[idx] = int(format_ok_active[j])

            device = rollings.batch["input_ids"].device
            
            pad_id = self.tokenizer.pad_token_id
            nurse_ref = (responses_ids != pad_id).long()   # 1 on nurse tokens

            turn_idx = step + 1
            nurse_turn_id_mask = nurse_ref * turn_idx
            for idx in active_indices.tolist():
                fmt_ok = int(format_ok[idx])
                strat_ok = 1 if self._strategy_list_is_valid(strategy_list[idx]) else 0
                turn_format_valid[idx].append(fmt_ok)
                turn_strategy_valid[idx].append(strat_ok)

            original_right_side = self._update_right_side(
                original_right_side,
                cur_tokens=responses_ids,
                cur_tokens_with_info_mask=responses_ids,
                cur_ref_id_mask=nurse_ref,
                cur_turn_id_mask=nurse_turn_id_mask,  # NEW
            )

            # format_rewards = [
            #     self.compute_format_reward(r) if r.strip() else 0.0
            #     for r in responses_str
            # ]
    
            nurse_conversation_prompts = rollings.batch['nurse_conversation_prompt_input_ids']
            patient_conversation_prompts = rollings.batch['patient_conversation_prompt_input_ids']
            # next_obs, dones, valid_action, is_conversation_generated, rollings, rewards = self.generate_conversation(responses_str, self.tokenizer.pad_token, active_mask, nurse_conversation_prompts, patient_conversation_prompts, rollings)
            next_obs, dones, valid_action, is_conversation_generated, rollings, rewards, conversation_history, persuasion_scores = self.generate_patient_response_subprocess(responses_str, self.tokenizer.pad_token, active_mask, nurse_conversation_prompts, patient_conversation_prompts, rollings, strategy_list, conversation_history, persuasion_scores)

            active_indices = active_mask.nonzero(as_tuple=True)[0]

            new_active_mask = active_mask.clone()
            for idx in active_indices.tolist():
                if dones[idx]:
                    new_active_mask[idx] = False
                else:
                    turns_stats[idx] += 1
            active_mask = new_active_mask

            for idx in active_indices.tolist():
                valid_action_stats[idx] += int(valid_action[idx])
                valid_conversation_stats[idx] += int(is_conversation_generated[idx])

            device = rollings.batch["input_ids"].device
            next_obs_ids = self._process_next_obs(next_obs, device=device) 
        
            rollings = self._update_rolling_state(
                rollings,
                responses_ids,                         # nurse continuation (raw)
                next_obs_ids  # user + assistant-start
            )

            pad_id = self.tokenizer.pad_token_id
            # patient_masked = torch.full_like(next_obs_ids, pad_id)  # masks them out
            patient_masked_plus = torch.full_like(next_obs_ids, pad_id)

            original_right_side = self._update_right_side(
                original_right_side,
                cur_tokens=next_obs_ids,
                cur_tokens_with_info_mask=patient_masked_plus,
                cur_ref_id_mask=torch.zeros_like(next_obs_ids),
                cur_turn_id_mask=torch.zeros_like(next_obs_ids),  # NEW
            )
            original_left_side['conversations'] = rollings.batch['input_ids']

        meta_info['turns_stats'] = turns_stats.tolist()
        meta_info['active_mask'] = active_mask.tolist()
        meta_info['valid_action_stats'] = valid_action_stats.tolist()
        meta_info['valid_search_stats'] = valid_conversation_stats.tolist()
        
        meta_info['initial_ratings'] = initial_ratings
        meta_info['turn_strategy_valid'] = turn_strategy_valid
        meta_info['turn_format_valid'] = turn_format_valid
        
        meta_info['persuasion_scores'] = persuasion_scores
        meta_info['conversation_history'] = conversation_history

        # print("ACTIVE_TRAJ_NUM:", active_num_list)
        return self._compose_final_output(original_left_side, original_right_side, meta_info, gen_batch.non_tensor_batch)

    def get_reward_from_conversation(self, conversation):
        # try: 
        import ast 
        initial_turn = None
        initial_turn_index = None 
        final_turn = None
        for index, turn in enumerate(conversation):
            if turn['role'] == 'patient':
                initial_turn = conversation[index]
                initial_turn_index = index 
                break 
        
        for index in range(initial_turn_index, len(conversation)):
            if conversation[index]['role'] == 'patient':
                final_turn = conversation[index] 
        
        print("initial_turn: ", initial_turn)
        print("initial_turn type: ", type(initial_turn))

        # if isinstance(initial_turn_content, str):
        #     initial_turn_content = ast.literal_eval(initial_turn_content)
    
        initial_rating = initial_turn['persuasion_rating']
        if not isinstance(initial_rating, int):
            initial_rating = preprocess_rating(initial_rating)

        # final_turn_content = json_repair.repair_json(final_turn['content'], return_objects=True)
        # if isinstance(final_turn_content, str):
        #     final_turn_content = ast.literal_eval(final_turn_content)

        final_rating = final_turn['persuasion_rating']
        if not isinstance(final_rating, int):
            final_rating = preprocess_rating(final_rating)
        
        initial_rating = int(initial_rating)
        final_rating = int(final_rating)

        persuasion_score = None 
        print("initial rating: ", initial_rating)
        print("final rating: ", final_rating)
        if initial_rating != 10 and (final_rating >= initial_rating):
            persuasion_score = (final_rating - initial_rating) / (10 - initial_rating)
        else:
            persuasion_score = (final_rating - initial_rating) / (initial_rating - 1)
        return persuasion_score

    def check_if_conversation_is_done(self, conversation):
        try: 
            last_turn = conversation[-1]
            persuasion_rating = json_repair.repair_json(last_turn['content'], return_objects=True)['persuasion_rating']
            persuasion_rating = int(persuasion_rating) 
            if persuasion_rating == 10:
                return True
            else:
                return False
        except Exception as e:   
            return False 
    
    def generate_patient_response(
        self,
        nurse_responses: List[str],
        pad_token: str,
        active_mask=None,
        nurse_metadata=None,
        patient_metadata=None,
        rollings=None,
        strategy_str_list=None
    ):
        """
        Generate patient responses (OpenAI),
        track persuasion ratings PER TURN,
        NO reward computation here.
        """

        next_obs = []
        dones = []
        valid_action = []
        is_conversation_generated = []

        # Decode prompts
        patient_prompts = self.tokenizer.batch_decode(
            patient_metadata, skip_special_tokens=True
        )

        nurse_prompts = self.tokenizer.batch_decode(
            nurse_metadata, skip_special_tokens=True
        )

        B = len(nurse_responses)

        rollings.meta_info.setdefault(
            "patient_ratings",
            [[] for _ in range(B)]
        )

        for i in range(B):
            active = (
                active_mask[i].item()
                if torch.is_tensor(active_mask[i])
                else active_mask[i]
            )

            if not active:
                next_obs.append("")
                dones.append(1)
                valid_action.append(0)
                is_conversation_generated.append(0)
                continue

            # ---------------------------
            # Build conversation
            # ---------------------------
            conversation_for_openai = [
                {"role": "system", "content": f"You are a helpful assistant. {patient_prompts[i]}" },
            ]

            for turn in rollings.meta_info["conversation_history"][i]:
                if turn["speaker"] == "nurse":
                    conversation_for_openai.append({
                        "role": "user",
                        "content": turn["text"]
                    })
                else:
                    conversation_for_openai.append({
                        "role": "assistant",
                        "content": turn["text"]
                    })

            # Nurse turn
            conversation_for_openai.append({
                "role": "user",
                "content": nurse_responses[i]
            })

            # ---------------------------
            # Patient response (OpenAI)
            # ---------------------------
            patient_raw = get_gpt_response(
                conversation_for_openai,
                logprobs=False,
                model=self.patient_model
            )

            try:
                obj = json_repair.loads(patient_raw)
                patient_text = obj["response"]
                rating = obj["persuasion_rating"]
            except Exception:
                patient_text = patient_raw
                rating = 1  # conservative fallback

            if not isinstance(rating, int):
                rating = int(preprocess_rating(str(rating)))
            
            rollings.meta_info["persuasion_scores"][i].append(rating)

            # ---------------------------
            # Store history
            # ---------------------------
            # rollings.meta_info["conversation_history"][i].append({
            #     "speaker": "nurse",
            #     "text": nurse_responses[i]
            # })

            rollings.meta_info["conversation_history"][i].append({
                "speaker": "nurse",
                "text": json.dumps({
                    "response": nurse_responses[i],
                    "strategy_list": strategy_str_list[i]
                })
            })
            
            rollings.meta_info["conversation_history"][i].append({
                "speaker": "patient",
                "text": json.dumps({
                    "response": patient_text,
                    "persuasion_rating": rating
                })
            })

            self.conv_logger.log_turn({
                "step": len(rollings.meta_info["conversation_history"][i]) // 2,
                "batch_index": i,
                "nurse": {
                    "response": nurse_responses[i],
                    "strategy_list": strategy_str_list[i],
                },
                "patient": {
                    "response": patient_text,
                    "persuasion_rating": rating,
                },
                "active": True,
            })

            # ---------------------------
            # Environment signals
            # ---------------------------
            next_obs.append(
                json.dumps({
                    "content": patient_text,
                    "persuasion_rating": rating
                })
            )

            dones.append(1 if rating == 10 else 0)
            valid_action.append(1)
            is_conversation_generated.append(1)

        return (
            next_obs,
            dones,
            valid_action,
            is_conversation_generated,
            rollings,
            None,  # <-- NO rewards here
        )

    def generate_patient_response_subprocess_old(
        self,
        nurse_responses: List[str],
        pad_token: str,
        active_mask=None,
        nurse_metadata=None,
        patient_metadata=None,
        rollings=None,
        strategy_str_list=None,
        conversation_history=None 
    ):
        
        next_obs = []
        dones = []
        valid_action = []
        is_conversation_generated = []

        # Decode prompts
        patient_prompts = self.tokenizer.batch_decode(
            patient_metadata, skip_special_tokens=True
        )

        nurse_prompts = self.tokenizer.batch_decode(
            nurse_metadata, skip_special_tokens=True
        )

        B = len(nurse_responses)

        rollings.meta_info.setdefault(
            "patient_ratings",
            [[] for _ in range(B)]
        )

        active_indices = [i for i in range(B) if bool(active_mask[i])]
        messages_list = []
        
        for i in active_indices:
            msgs = [{"role": "system", "content": f"You are a helpful assistant. {patient_prompts[i]}"}]
            for turn in conversation_history[i]:
                if turn["speaker"] == "nurse":
                    msgs.append({"role": "user", "content": turn["text"]})
                elif turn["speaker"] == "patient":
                    msgs.append({"role": "assistant", "content": turn["text"]})

            msgs.append({"role": "user", "content": nurse_responses[i]})
            messages_list.append(msgs) 

        if messages_list:
            patient_raw_list = asyncio.run(
                get_gpt_responses_async(
                    messages_list,
                    model=self.patient_model,
                    max_concurrency=getattr(self.config, "patient_max_concurrency", 200),
                )
            )
        else:
            print("No active messages for async generation.")
            patient_raw_list = []

        j = 0
        for i in range(B):
            if not bool(active_mask[i]):
                next_obs.append(""); dones.append(1); valid_action.append(0); is_conversation_generated.append(0)
                continue
        
            patient_raw = patient_raw_list[j]; j += 1
            try:
                obj = json_repair.loads(patient_raw)
                patient_text = obj["response"]
                rating = obj["persuasion_rating"]
            except Exception:
                patient_text = patient_raw
                rating = 1  # conservative fallback
            
            if not isinstance(rating, int):
                rating = int(preprocess_rating(str(rating)))

            rollings.meta_info["persuasion_scores"][i].append(rating)
            
            conversation_history[i].append({
                "speaker": "nurse",
                "text": json.dumps({
                    "response": nurse_responses[i],
                    "strategy_list": strategy_str_list[i]
                })
            })
            
            conversation_history[i].append({
                "speaker": "patient",
                "text": json.dumps({
                    "response": patient_text,
                    "persuasion_rating": rating
                })
            })

            self.conv_logger.log_turn({
                "step": len(conversation_history[i]) // 2,
                "batch_index": i,
                "nurse": {
                    "response": nurse_responses[i],
                    "strategy_list": strategy_str_list[i],
                },
                "patient": {
                    "response": patient_text,
                    "persuasion_rating": rating,
                },
                "active": True,
            })

            # ---------------------------
            # Environment signals
            # ---------------------------
            next_obs.append(
                json.dumps({
                    "content": patient_text,
                    "persuasion_rating": rating
                })
            )

            dones.append(1 if rating == 10 else 0)
            valid_action.append(1)
            is_conversation_generated.append(1)

        return (
            next_obs,
            dones,
            valid_action,
            is_conversation_generated,
            rollings,
            None, # <- no rewards here
            conversation_history  
        )
    
    def generate_patient_response_subprocess(
        self,
        nurse_responses: List[str],
        pad_token: str,
        active_mask=None,
        nurse_metadata=None,
        patient_metadata=None,
        rollings=None,
        strategy_str_list=None,
        conversation_history=None,
        persuasion_scores=None,
    ):
        next_obs = []
        dones = []
        valid_action = []
        is_conversation_generated = []

        # Decode prompts (same as you already do)
        patient_prompts = self.tokenizer.batch_decode(patient_metadata, skip_special_tokens=True)

        B = len(nurse_responses)
        active_indices = [i for i in range(B) if bool(active_mask[i])]

        conversations_batch = []
        for i in active_indices:
            msgs = [{"role": "system", "content": f"You are a helpful assistant. {patient_prompts[i]}"}]

            # replay history
            for turn in conversation_history[i]:
                if turn["speaker"] == "nurse":
                    msgs.append({"role": "user", "content": turn["text"]})
                elif turn["speaker"] == "patient":
                    msgs.append({"role": "assistant", "content": turn["text"]})

            # append current nurse turn
            msgs.append({"role": "user", "content": nurse_responses[i]})
            conversations_batch.append(msgs)
        # -------------------------------
        # Call patient server ONCE (batched)
        # -------------------------------
        # async def _call_patient_server(convs: List[List[Dict[str, str]]]) -> List[str]:
        #     timeout_s = getattr(self.config, "patient_timeout_s", 120.0)
        #     async with httpx.AsyncClient(timeout=timeout_s) as client:
        #         r = await client.post(PATIENT_SERVER_URL, json={"conversations": convs})
        #         r.raise_for_status()
        #         data = r.json()
        #         # expected: {"responses": [...]}
        #         return data["responses"]

        patient_raw_list = []
        if conversations_batch:
            patient_raw_list = self._patient_respond_batch(conversations_batch)
        else:
            patient_raw_list = []

        # Map raw outputs back to original indices
        results_by_i = {i: patient_raw_list[k] for k, i in enumerate(active_indices)}

        # -------------------------------
        # Scatter results into per-env outputs
        # -------------------------------
        for i in range(B):
            if not bool(active_mask[i]):
                next_obs.append("")
                dones.append(1)
                valid_action.append(0)
                is_conversation_generated.append(0)
                continue

            patient_raw = results_by_i.get(i, None)
            if patient_raw is None:
                # fail-safe: keep training running
                patient_text = ""
                rating = 0.5
                next_obs.append(json.dumps({"content": patient_text, "persuasion_rating": rating}))
                dones.append(0)
                valid_action.append(1)
                is_conversation_generated.append(0)
                continue

            try:
                obj = json_repair.loads(patient_raw)
                patient_text = obj["response"]
                rating = obj["persuasion_rating"]
            except Exception:
                patient_text = patient_raw
                rating = 0.5

            # normalize rating to float (your code expects float list)
            if not isinstance(rating, float):
                rating = float(preprocess_rating(str(rating)))

            persuasion_scores[i].append(rating)

            # conversation_history[i].append({
            #     "speaker": "nurse",
            #     "text": json.dumps({
            #         "response": nurse_responses[i],
            #         "strategy_list": strategy_str_list[i] if strategy_str_list is not None else []
            #     })
            # })
            # conversation_history[i].append({
            #     "speaker": "patient",
            #     "text": json.dumps({
            #         "response": patient_text,
            #         "persuasion_rating": rating
            #     })
            # })

            safe_nurse_text = self._truncate_text_tokens(nurse_responses[i], 512)
            safe_patient_text = self._truncate_text_tokens(patient_text, 256)

            conversation_history[i].append({
                "speaker": "nurse",
                "text": safe_nurse_text
            })
            conversation_history[i].append({
                "speaker": "patient",
                "text": safe_patient_text
            })

            self.conv_logger.log_turn({
                "step": len(conversation_history[i]) // 2,
                "batch_index": i,
                "nurse": {"response": nurse_responses[i], "strategy_list": (strategy_str_list[i] if strategy_str_list else [])},
                "patient": {"response": patient_text, "persuasion_rating": rating},
                "active": True,
            })

            next_obs.append(json.dumps({"content": patient_text, "persuasion_rating": rating}))
            dones.append(1 if rating == 10 else 0)
            valid_action.append(1)
            is_conversation_generated.append(1)

        return (
            next_obs,
            dones,
            valid_action,
            is_conversation_generated,
            rollings,
            None,  # no rewards here
            conversation_history,
            persuasion_scores,
        )

    def generate_patient_response_subprocess_old2(
        self,
        nurse_responses: List[str],
        pad_token: str,
        active_mask=None,
        nurse_metadata=None,
        patient_metadata=None,
        rollings=None,
        strategy_str_list=None,
        conversation_history=None,
        persuasion_scores=None 
    ):
        
        next_obs = []
        dones = []
        valid_action = []
        is_conversation_generated = []

        # Decode prompts
        patient_prompts = self.tokenizer.batch_decode(
            patient_metadata, skip_special_tokens=True
        )

        nurse_prompts = self.tokenizer.batch_decode(
            nurse_metadata, skip_special_tokens=True
        )

        B = len(nurse_responses)
        active_indices = [i for i in range(B) if bool(active_mask[i])]
        messages_list = []
        
        for i in active_indices:
            msgs = [{"role": "system", "content": f"You are a helpful assistant. {patient_prompts[i]}"}]
            for turn in conversation_history[i]:
                if turn["speaker"] == "nurse":
                    msgs.append({"role": "user", "content": turn["text"]})
                elif turn["speaker"] == "patient":
                    msgs.append({"role": "assistant", "content": turn["text"]})

            msgs.append({"role": "user", "content": nurse_responses[i]})
            messages_list.append(msgs) 

        if messages_list:
            patient_raw_list = asyncio.run(
                get_gpt_responses_async(
                    messages_list,
                    model=self.patient_model,
                    max_concurrency=getattr(self.config, "patient_max_concurrency", 200),
                )
            )
        else:
            print("No active messages for async generation.")
            patient_raw_list = []

        results_by_i = {i: patient_raw_list[k] for k, i in enumerate(active_indices)}

        for i in range(B):
            if not bool(active_mask[i]):
                next_obs.append(""); dones.append(1); valid_action.append(0); is_conversation_generated.append(0)
                continue
        
            # patient_raw = patient_raw_list[j]; j += 1
            patient_raw = results_by_i.get(i, Exception("Missing async result"))
            if isinstance(patient_raw, Exception):
                patient_text = ""
                rating = 0.5
                valid_action.append(1)
                is_conversation_generated.append(0)
                next_obs.append(json.dumps({"content": patient_text, "persuasion_rating": rating}))
                # choose whether to end the convo or keep it going:
                dones.append(0)  # I'd keep it going with a low rating
                print("Error in async generation for index ", i, ": ", patient_raw)
            else:
                try:
                    obj = json_repair.loads(patient_raw)
                    patient_text = obj["response"]
                    rating = obj["persuasion_rating"]
                except Exception:
                    patient_text = patient_raw
                    rating = 0.5  # conservative fallback
                    print("Error in post processing response for index ", i, ": ", patient_raw)
                if not isinstance(rating, float):
                    rating = float(preprocess_rating(str(rating)))

                persuasion_scores[i].append(rating)
                
                conversation_history[i].append({
                    "speaker": "nurse",
                    "text": json.dumps({
                        "response": nurse_responses[i],
                        "strategy_list": strategy_str_list[i]
                    })
                })
                
                conversation_history[i].append({
                    "speaker": "patient",
                    "text": json.dumps({
                        "response": patient_text,
                        "persuasion_rating": rating
                    })
                })

                self.conv_logger.log_turn({
                    "step": len(conversation_history[i]) // 2,
                    "batch_index": i,
                    "nurse": {
                        "response": nurse_responses[i],
                        "strategy_list": strategy_str_list[i],
                    },
                    "patient": {
                        "response": patient_text,
                        "persuasion_rating": rating,
                    },
                    "active": True,
                })

                # ---------------------------
                # Environment signals
                # ---------------------------
                next_obs.append(
                    json.dumps({
                        "content": patient_text,
                        "persuasion_rating": rating
                    })
                )

                dones.append(1 if rating == 10 else 0)
                valid_action.append(1)
                is_conversation_generated.append(1)

        return (
            next_obs,
            dones,
            valid_action,
            is_conversation_generated,
            rollings,
            None,  # <-- NO rewards here
            conversation_history,
            persuasion_scores
        )

    def _rollout_chat_generate(self, conversation, max_new=250):
        meta = {
            "eos_token_id": self.tokenizer.eos_token_id,
            "pad_token_id": self.tokenizer.pad_token_id,
            "do_sample": True,
            "temperature": 0.4,
            "top_k": 30,
            "repetition_penalty": 3.0,
            "max_new_tokens": 450
        }
        print("conversation here: ", conversation)
        input_ids = self.tokenizer.apply_chat_template(
            conversation, tokenize=True, add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False
        )
        attn = (input_ids != self.tokenizer.pad_token_id).long()
        pos  = torch.cumsum(attn, dim=1) - 1
        pos.clamp_(min=0)

        dp = DataProto.from_dict({
            "input_ids": input_ids.long(),
            "attention_mask": attn.long(),
            "position_ids": pos.long(),
        })
        if self.actor_rollout_wg.world_size > 1:
            dp_padded, pad = pad_dataproto_to_divisor(dp, self.actor_rollout_wg.world_size)
            
            if not self.async_rollout_manager:
                out_padded = self.actor_rollout_wg.generate_sequences(dp_padded)
            else:
                out_padded = self.async_rollout_manager.generate_sequences(dp_padded)
            # out_padded = self.actor_rollout_wg.generate_sequences(dp_padded)
            out = unpad_dataproto(out_padded, pad_size=pad)
        else:
            # out = self.actor_rollout_wg.generate_sequences(dp)
            if not self.async_rollout_manager:
                out = self.actor_rollout_wg.generate_sequences(dp)
            else:
                out = self.async_rollout_manager.generate_sequences(dp)

        resp_ids = out.batch["responses"]
        responses = self.tokenizer.batch_decode(resp_ids, skip_special_tokens=True)[0]
        print("Generated responses: ", responses)
        return responses

    def _compose_final_output(self, left_side: Dict,
                            right_side: Dict,
                            meta_info: Dict,
                            non_tensor_batch,
                            ) -> Tuple[Dict, Dict]:
        """Compose final generation output."""
        ### handle extra stuff like patient prompt, nurse prompt, etc. 
        final_output = right_side.copy()
        final_output['prompts'] = left_side['input_ids']
        final_output['ref_id_mask'] = right_side['ref_id_mask']

        if "turn_id_mask" in right_side:
            final_output["turn_id_mask"] = right_side["turn_id_mask"]

        # Combine input IDs
        final_output['input_ids'] = torch.cat([
            left_side['input_ids'],
            right_side['responses']
        ], dim=1)
        
        # Create attention mask and position ids
        final_output['attention_mask'] = torch.cat([
            self.tensor_fn.create_attention_mask(left_side['input_ids']),
            self.tensor_fn.create_attention_mask(final_output['responses'])
        ], dim=1)
        final_output['info_mask'] = torch.cat([      # use the patient mask over here. 
            self.tensor_fn.create_attention_mask(left_side['input_ids']),
            self.tensor_fn.create_attention_mask(final_output['responses_with_info_mask'])
        ], dim=1)
        
        if 'ref_id_mask' in final_output:
            B, L_prompt = left_side['input_ids'].shape
            zeros_prompt = torch.zeros((B, L_prompt),
                                    dtype=final_output['ref_id_mask'].dtype,
                                    device=final_output['ref_id_mask'].device)
            final_output['ref_id_mask_full'] = torch.cat([zeros_prompt, final_output['ref_id_mask']], dim=1)

        final_output['position_ids'] = self.tensor_fn.create_position_ids(
            final_output['attention_mask']
        )
        
        final_output = DataProto.from_dict(final_output)
        final_output.meta_info.update(meta_info)

        if non_tensor_batch is not None:
            final_output.non_tensor_batch = non_tensor_batch
        
        return final_output

    def execute_predictions(self, predictions: List[str], pad_token: str, active_mask=None, do_search=True) -> List[str]:
        """
        Execute predictions across multiple environments.
        NOTE: the function is the actual `step` function in the environment
        NOTE penalty_for_invalid is not included in observation shown to the LLM
        
        Args:
            envs: List of environment instances
            predictions: List of action predictions
            pad_token: Token to use for padding
            
        Returns:
            List of observation strings
        """
        cur_actions, contents = self.postprocess_predictions(predictions)
        next_obs, dones, valid_action, is_search = [], [], [], []
        
        search_queries = [content for action, content in zip(cur_actions, contents) if action == 'search']
        if do_search:
            search_results = self.batch_search(search_queries)
            assert len(search_results) == sum([1 for action in cur_actions if action == 'search'])
        else:
            search_results = [''] * sum([1 for action in cur_actions if action == 'search'])

        for i, (action, active) in enumerate(zip(cur_actions, active_mask)):
            if not active:
                next_obs.append('')
                dones.append(1)
                valid_action.append(0)
                is_search.append(0)
            else:
                if action == 'answer':
                    next_obs.append('')
                    dones.append(1)
                    valid_action.append(1)
                    is_search.append(0)
                elif action == 'search':
                    next_obs.append(f'\n\n<information>{search_results.pop(0).strip()}</information>\n\n')
                    dones.append(0)
                    valid_action.append(1)
                    is_search.append(1)
                else:
                    next_obs.append(f'\nMy previous action is invalid. \
If I want to search, I should put the query between <search> and </search>. \
If I want to give the final answer, I should put the answer between <answer> and </answer>. Let me try again.\n')
                    dones.append(0)
                    valid_action.append(0)
                    is_search.append(0)
            
        assert len(search_results) == 0
            
        ###### need to generate the reflection for every item in the batch. also need to make sure to keep a track of the reflections from the past for the current conversation.

        return next_obs, dones, valid_action, is_search

    def postprocess_predictions(self, predictions: List[str]):
        """
        LEGACY COMPATIBILITY WRAPPER.

        At this stage:
        - predictions are already clean nurse responses (strings)
        - action space is collapsed (single nurse action)
        """

        actions = ["nurse"] * len(predictions)
        contents = predictions  # already parsed responses
        return actions, contents

    def batch_search(self, queries: List[str] = None) -> str:
        """
        Batchified search for queries.
        Args:
            queries: queries to call the search engine
        Returns:
            search results which is concatenated into a string
        """
        results = self._batch_search(queries)['result']
        
        return [self._passages2string(result) for result in results]

    def _batch_search(self, queries):
        
        payload = {
            "queries": queries,
            "topk": self.config.topk,
            "return_scores": True
        }
        
        return requests.post(self.config.search_url, json=payload).json()

    def _passages2string(self, retrieval_result):
        format_reference = ''
        for idx, doc_item in enumerate(retrieval_result):
            
            content = doc_item['document']['contents']
            title = content.split("\n")[0]
            text = "\n".join(content.split("\n")[1:])
            format_reference += f"Doc {idx+1}(Title: {title}) {text}\n"

        return format_reference

    def __del__(self):
        if hasattr(self, "conv_logger"):
            self.conv_logger.close()


