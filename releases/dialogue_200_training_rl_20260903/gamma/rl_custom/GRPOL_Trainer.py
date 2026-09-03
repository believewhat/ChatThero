import torch
import torch.nn.functional as F
from trl import GRPOTrainer
import torch
from contextlib import nullcontext
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from trl.models import unwrap_model_for_generation
from trl.data_utils import maybe_apply_chat_template, is_conversational
from accelerate.utils import broadcast_object_list, gather, gather_object, is_peft_model, set_seed
IGNORE_TOKEN_ID = -100
from collections import deque
from trl.trainer.utils import (
   disable_dropout_in_model,
   generate_model_card,
   get_comet_experiment_url,
   pad,
   selective_log_softmax,
)


def nanstd(tensor: torch.Tensor) -> torch.Tensor:
   """
   Compute the standard deviation of a tensor, ignoring NaNs. This function only supports 1D tensors.


   Args:
       tensor (`torch.Tensor`):
           Input tensor of shape `(N,)`.


   Returns:
       `torch.Tensor`:
           Standard deviation of the tensor, ignoring NaNs.
   """
   variance = torch.nanmean((tensor - torch.nanmean(tensor, keepdim=True)) ** 2)  # Compute variance ignoring NaNs
   count = torch.sum(~torch.isnan(tensor))  # Count of non-NaN values
   variance *= count / (count - 1)  # Bessel's correction
   return torch.sqrt(variance)
def nanmin(tensor: torch.Tensor) -> torch.Tensor:
   """
   Compute the minimum value of a tensor, ignoring NaNs. This function only supports 1D tensors.


   Args:
       tensor (`torch.Tensor`): Input tensor of shape `(N,)`.


   Returns:
       `torch.Tensor`: Minimum value of the tensor, ignoring NaNs. Returns NaN if all values are NaN.
   """
   if torch.isnan(tensor).all():
       return torch.tensor(float("nan"), dtype=tensor.dtype, device=tensor.device)
   return torch.min(tensor[~torch.isnan(tensor)])
def nanmax(tensor: torch.Tensor) -> torch.Tensor:
   """
   Compute the maximum value of a tensor, ignoring NaNs. This function only supports 1D tensors.


   Args:
       tensor (`torch.Tensor`): Input tensor of shape `(N,)`.


   Returns:
       `torch.Tensor`: Maximum value of the tensor, ignoring NaNs. Returns NaN if all values are NaN.
   """
   if torch.isnan(tensor).all():
       return torch.tensor(float("nan"), dtype=tensor.dtype, device=tensor.device)
   return torch.max(tensor[~torch.isnan(tensor)])


import torch
import torch.nn.functional as F
import re




def extract_chain_label(text, answer=None):
   """
   合并所有<think>和</think>后内容，标准化难度标签，并拼回<answer>，最终格式为
   <think><Easy/Hard> ...chain... </think><answer>...</answer>
   """
   # 1. 判断是否回答正确
   is_correct = False
   answer_tag = ""
   match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
   if match:
       parsed_answer = match.group(1).strip()
       answer_tag = match.group(0)  # 包含<answer>标签
       if answer is not None and len(answer) > 0:
           # 支持如 ["A"] 或 "A" 或 ["A: xxxx"]
           gold = str(answer[0]).strip().upper()
           pred = str(parsed_answer).strip().upper()
           is_correct = pred.startswith(gold)
   else:
       answer_tag = ""


   # 2. 只修正第一个难度标签（后续都删掉）
   def difficulty_replace(match):
       return "<Easy>" if is_correct else "<Hard>"
   # 只改第一个
   text = re.sub(r'<\s*(Easy|Hard)\s*>', difficulty_replace, text, count=1)


   # 3. 合并所有<think>内容
   think_blocks = re.findall(r'<think>(.*?)</think>', text, re.DOTALL)
   merged_think = ' '.join(think_blocks).strip()


   # 4. 合并</think>后到<answer>前的内容
   last_think_end = [m.end() for m in re.finditer(r'</think>', text)]
   post_think_content = ""
   if last_think_end:
       last_pos = last_think_end[-1]
       post = text[last_pos:]
       m_post = re.search(r'(.*?)(<answer>|$)', post, re.DOTALL)
       if m_post:
           post_think_content = m_post.group(1).strip()


   # 5. 拼接所有链
   all_chain = f"{merged_think} {post_think_content}".strip()


   # 6. 标点和换行转 '->'，连续合并
   all_chain = re.sub(r'[\n\r。.!！？?!]', ' -> ', all_chain)
   all_chain = re.sub(r'(\s*->\s*)+', ' -> ', all_chain)
   all_chain = all_chain.strip('-> ').strip()


   # 7. 只保留第一个难度标签，其他全部去掉（比如后面链条或内容里如果有“<Easy>”或“<Hard>”）
   # 提取开头<Easy>/<Hard>，其余去掉
   m = re.match(r'<\s*(Easy|Hard)\s*>', all_chain)
   if m:
       difficulty_tag = m.group(0).replace(" ", "")
       chain_body = all_chain[m.end():].lstrip()
   else:
       difficulty_tag = "<Easy>" if is_correct else "<Hard>"
       chain_body = all_chain
   # 链中剩余标签清除
   chain_body = re.sub(r'<\s*Easy\s*>|<\s*Hard\s*>', '', chain_body).strip()


   # 8. 合成输出
   if chain_body:
       chain_body = chain_body.replace('<think>', '')
       chain_body = chain_body.replace('</think>', '')
       result = f"<think>{difficulty_tag} {chain_body}</think>"
   else:
       result = f"<think>{difficulty_tag}</think>"


   if answer_tag:
       result += answer_tag


   return result




def extract_chain_label2(text, text2, answer=None):
   """
   合并所有<think>和</think>后内容，标准化难度标签，并拼回<answer>，最终格式为
   <think><Easy/Hard> ...chain... </think><answer>...</answer>
   """
   # 1. 判断是否回答正确
   is_correct = False
   answer_tag = ""
   match = re.search(r'<answer>(.*?)</answer>', text, re.DOTALL)
   if match:
       parsed_answer = match.group(1).strip()
       answer_tag = match.group(0)  # 包含<answer>标签
       if answer is not None and len(answer) > 0:
           # 支持如 ["A"] 或 "A" 或 ["A: xxxx"]
           gold = str(answer[0]).strip().upper()
           pred = str(parsed_answer).strip().upper()
           is_correct = pred.startswith(gold)
   else:
       answer_tag = ""


   # 2. 只修正第一个难度标签（后续都删掉）
   def difficulty_replace():
       return "<Easy>" if is_correct else "<Hard>"
   return f"<think> {difficulty_replace()} {text2}</think>{answer_tag}"


import torch
from torch.nn.utils.rnn import pad_sequence


from trl import DPOTrainer


import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence


class GRPOLTrainer(GRPOTrainer):
   IGNORE_TOKEN_ID = -100


   def __init__(self, *args, **kwargs):
       super().__init__(*args, **kwargs)
       # 推荐：初始化ref_model（冻结），避免DPO loss无意义。
       import copy
       self.ref_model = copy.deepcopy(self.model).eval()
       for p in self.ref_model.parameters():
           p.requires_grad = False


   def compute_loss(self, model, inputs, *args, **kwargs):
       # 1. RL loss
       device = next(model.parameters()).device
       inputs = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()}
       rl_loss = self._compute_loss(model, inputs)


       # 2. DPO Loss部分
       prompt_ids = inputs["prompt_ids"]
       completion_ids = inputs["completion_ids"]
       answers = self.processing_class.batch_decode(
           inputs['answer'].tolist(), skip_special_tokens=True
       )
       correct_think = self.processing_class.batch_decode(
           inputs['correct_think'],  # 不要用 .tolist()，用 tensor 直接传也可
           skip_special_tokens=True,
           clean_up_tokenization_spaces=True
       )
       correct_think = [x.split('!!!')[0] for x in correct_think]
       """
       self.processing_class.batch_decode(
           [input_ids[0][702:]], skip_special_tokens=True
       )
      
       """
       batch_size = prompt_ids.size(0)


       prompt_ids_list = []
       chosen_ids_list = []
       rejected_ids_list = []


       for i in range(int(batch_size/2)):
           cur_prompt_ids = prompt_ids[i]
          
           completion_text = self.processing_class.decode(completion_ids[i], skip_special_tokens=True)
           #label_str = extract_chain_label(completion_text, answers[i])


           label_str = extract_chain_label2(completion_text, correct_think[i], answers[i])
           if not label_str:
               continue
           # 正样本（修改后的completion_text）
           chosen_ids = torch.tensor(
               self.processing_class.encode(label_str, add_special_tokens=False),
               dtype=cur_prompt_ids.dtype, device=cur_prompt_ids.device
           )
           input_ids_chosen = torch.cat([cur_prompt_ids, chosen_ids], dim=0)
           input_ids_rejected = torch.cat([cur_prompt_ids, completion_ids[i]], dim=0)


           prompt_ids_list.append(cur_prompt_ids)
           chosen_ids_list.append(input_ids_chosen)
           rejected_ids_list.append(input_ids_rejected)
           # 记录每个样本的prompt长度（用于只统计completion logp）


       if len(chosen_ids_list) == 0:
           return rl_loss


       # Pad批量
       chosen_batch = pad_sequence(chosen_ids_list, batch_first=True, padding_value=self.processing_class.pad_token_id)
       rejected_batch = pad_sequence(rejected_ids_list, batch_first=True, padding_value=self.processing_class.pad_token_id)


       chosen_attention_mask = (chosen_batch != self.processing_class.pad_token_id).long()
       rejected_attention_mask = (rejected_batch != self.processing_class.pad_token_id).long()


       beta = 0.1


       # 高效矢量化，只统计completion部分logp
       def get_completion_logps(model, input_ids, attention_mask, prompt_lens):
           outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
           logits = outputs.logits  # [B, L, V]
           log_probs = torch.log_softmax(logits, dim=-1)
           labels = input_ids[:, 1:]
           log_probs = log_probs[:, :-1, :]
           mask = attention_mask[:, 1:]
           chosen_logprobs = torch.gather(log_probs, 2, labels.unsqueeze(-1)).squeeze(-1) * mask  # [B, L-1]
           # 矢量化mask截断
           B, Lm1 = chosen_logprobs.size()
           device = chosen_logprobs.device
           idxs = torch.arange(Lm1, device=device).unsqueeze(0).expand(B, Lm1)  # [B, L-1]
           comp_mask = idxs >= (torch.as_tensor(prompt_lens, device=device).unsqueeze(1) - 1)
           comp_logprobs = chosen_logprobs * comp_mask
           return comp_logprobs.sum(dim=1)  # [B]


       # 当前model对chosen/rejected的completion logp sum
       prompt_len = len(prompt_ids[0])
       B = chosen_batch.size(0)
       prompt_lens = torch.full((B,), prompt_len, device=chosen_batch.device)
       policy_chosen_logps = get_completion_logps(model, chosen_batch, chosen_attention_mask, prompt_lens)
       policy_rejected_logps = get_completion_logps(model, rejected_batch, rejected_attention_mask, prompt_lens)


       # ref model的logp sum
       with torch.no_grad():
           ref_chosen_logps = get_completion_logps(self.ref_model, chosen_batch, chosen_attention_mask, prompt_lens)
           ref_rejected_logps = get_completion_logps(self.ref_model, rejected_batch, rejected_attention_mask, prompt_lens)


       delta = (policy_chosen_logps - policy_rejected_logps) - (ref_chosen_logps - ref_rejected_logps)
       dpo_loss = -F.logsigmoid(beta * delta).mean()
       total_loss = rl_loss + dpo_loss * 5
       return total_loss
  
   def _get_per_token_logps2(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None) -> torch.Tensor:
       batch_size = batch_size or input_ids.size(0)  # Chunk inputs into smaller batches to reduce memory peak
       all_logps = []
       all_logist = []
       for i in range(0, input_ids.size(0), batch_size):
           input_ids_batch = input_ids[i : i + batch_size]
           attention_mask_batch = attention_mask[i : i + batch_size]


           # We add 1 to `logits_to_keep` because the last logits of the sequence is later excluded
           logits = model(
               input_ids=input_ids_batch, attention_mask=attention_mask_batch, logits_to_keep=logits_to_keep + 1
           ).logits
           logits = logits[:, :-1, :]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred
           input_ids_batch = input_ids_batch[:, -logits_to_keep:]
           # For transformers<=4.48, logits_to_keep argument isn't supported, so here we drop logits ourselves.
           # See https://github.com/huggingface/trl/issues/2770
           logits = logits[:, -logits_to_keep:]
           # Divide logits by sampling temperature.
           # See https://huggingface.co/blog/the_n_implementation_details_of_rlhf_with_ppo#policy-training-implementation-details
           logits = logits / self.temperature
           logps = selective_log_softmax(logits, input_ids_batch)  # compute logprobs for the input tokens
           all_logps.append(logps)
           all_logist.append(logits[:,].cpu())
       return torch.cat(all_logps, dim=0), torch.cat(all_logist, dim=0).to('cpu')
def patched_generate_and_score_completions(self, inputs):
   device = self.accelerator.device
   mode = "train" if self.model.training else "eval"


   prompts = [x["prompt"] for x in inputs]
   prompts_text = [maybe_apply_chat_template(example, self.processing_class)["prompt"] for example in inputs]
   prompt_inputs = self.processing_class(
       text=prompts_text, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False
   )
   prompt_inputs = super(GRPOTrainer, self)._prepare_inputs(prompt_inputs)
   prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]


   if self.max_prompt_length is not None:
       prompt_ids = prompt_ids[:, -self.max_prompt_length :]
       prompt_mask = prompt_mask[:, -self.max_prompt_length :]


   # Only patch the standard generation path (非vLLM)
   with unwrap_model_for_generation(
       self.model_wrapped, self.accelerator, gather_deepspeed3_params=self.args.ds3_gather_for_generation
   ) as unwrapped_model:
       with (
           FSDP.summon_full_params(self.model_wrapped, recurse=False)
           if self.is_fsdp_enabled
           else nullcontext()
       ):
           prompt_completion_ids = unwrapped_model.generate(
               prompt_ids, attention_mask=prompt_mask, generation_config=self.generation_config
           )
       # 处理生成结果
       prompt_length = prompt_ids.size(1)
       prompt_ids = prompt_completion_ids[:, :prompt_length]
       completion_ids = prompt_completion_ids[:, prompt_length:]
   is_eos = completion_ids == self.processing_class.eos_token_id
   eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
   eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
   sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
   completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()


   # 下面保持原有其它流程
   completion_ids_list = [
       [id.item() for id, m in zip(row, mask_row) if m] for row, mask_row in zip(completion_ids, completion_mask)
   ]
   completion_lengths = completion_mask.sum(1)


   # If mask_truncated_completions is enabled, zero out truncated completions in completion_mask
   if self.mask_truncated_completions:
       truncated_completions = ~is_eos.any(dim=1)
       completion_mask = completion_mask * (~truncated_completions).unsqueeze(1).int()


   # Concatenate prompt_mask with completion_mask for logit computation
   attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)  # (B, P+C)


   logits_to_keep = completion_ids.size(1)  # we only need to compute the logits for the completion tokens
   batch_size = self.args.per_device_train_batch_size if mode == "train" else self.args.per_device_eval_batch_size
   # 如果只关心completion部分


   with torch.no_grad():
       old_per_token_logps, completion_logits = self._get_per_token_logps2(
           self.model, prompt_completion_ids, attention_mask, logits_to_keep, batch_size
       )
       if self.num_iterations <= 1 and self.args.steps_per_generation <= self.args.gradient_accumulation_steps:
           old_per_token_logps = None
   completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
   completions = completions_text


   keys = [key for key in inputs[0] if key not in ["prompt", "completion", "completion_ids"]]
   reward_kwargs = {key: [example[key] for example in inputs] for key in keys}


   reward_kwargs["output_logits"] = completion_logits  # ⭐️重点


   rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)


   for i, (reward_func, reward_processing_class, reward_func_name) in enumerate(
       zip(self.reward_funcs, self.reward_processing_classes, self.reward_func_names)
   ):
       if isinstance(reward_func, torch.nn.Module):  # 若是模型
           if is_conversational(inputs[0]):
               messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
               texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
           else:
               texts = [p + c for p, c in zip(prompts, completions)]
           reward_inputs = reward_processing_class(
               text=texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
           )
           reward_inputs = super(GRPOTrainer, self)._prepare_inputs(reward_inputs)
           with torch.inference_mode():
               rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]
       else:  # 你的自定义reward函数
           output_reward_func = reward_func(
               prompts=prompts, completions=completions, completion_ids=completion_ids_list, **reward_kwargs
           )
           output_reward_func = [reward if reward is not None else torch.nan for reward in output_reward_func]
           rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)






# If all reward functions return None for a given row, issue a detailed warning
   if torch.isnan(rewards_per_func).all(dim=1).any():
       nan_row_idx = torch.isnan(rewards_per_func).all(dim=1).nonzero(as_tuple=True)[0][0]
       row_reward_kwargs = {key: value[nan_row_idx] for key, value in reward_kwargs.items()}
       row_reward_kwargs["prompt"] = prompts[nan_row_idx]
       row_reward_kwargs["completion"] = completions[nan_row_idx]
       warnings.warn(
           f"All reward functions returned None for the following kwargs: {row_reward_kwargs}. "
           "Please ensure that at least one reward function returns a valid reward."
       )


   # Gather the reward per function: this part is crucial, because the rewards are normalized per group and the
   # completions may be distributed across processes
   rewards_per_func = gather(rewards_per_func)


   # Apply weights to each reward function's output and sum
   rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)


   # Compute grouped-wise rewards
   mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
   std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
   is_std_zero = torch.isclose(std_grouped_rewards, torch.zeros_like(std_grouped_rewards))


   # Normalize the rewards to compute the advantages
   mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
   std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
   advantages = rewards - mean_grouped_rewards
   if self.scale_rewards:
       advantages = advantages / (std_grouped_rewards + 1e-4)


   # Slice to keep only the local part of the data
   process_slice = slice(
       self.accelerator.process_index * len(prompts),
       (self.accelerator.process_index + 1) * len(prompts),
   )
   all_process_advantages = advantages.clone()  # keep the aggregated advantages for logging
   advantages = advantages[process_slice]


   # Log the metrics
   if mode == "train":
       self.state.num_input_tokens_seen += self.accelerator.gather(attention_mask.sum()).sum().item()
   self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]


   # Log completion lengths, mean, min, max
   agg_completion_lengths = self.accelerator.gather(completion_lengths)
   self._metrics[mode]["completions/mean_length"].append(agg_completion_lengths.float().mean().item())
   self._metrics[mode]["completions/min_length"].append(agg_completion_lengths.float().min().item())
   self._metrics[mode]["completions/max_length"].append(agg_completion_lengths.float().max().item())


   # Identify sequences that terminated with EOS and log their lengths
   agg_terminated_with_eos = self.accelerator.gather(is_eos.any(dim=1))
   term_completion_lengths = agg_completion_lengths[agg_terminated_with_eos]
   clipped_completions_ratio = 1 - len(term_completion_lengths) / len(agg_completion_lengths)
   self._metrics[mode]["completions/clipped_ratio"].append(clipped_completions_ratio)
   if len(term_completion_lengths) == 0:  # edge case where no terminated sequences are found
       term_completion_lengths = torch.zeros(1, device=device)
   self._metrics[mode]["completions/mean_terminated_length"].append(term_completion_lengths.float().mean().item())
   self._metrics[mode]["completions/min_terminated_length"].append(term_completion_lengths.float().min().item())
   self._metrics[mode]["completions/max_terminated_length"].append(term_completion_lengths.float().max().item())


   # Calculate mean reward per function, but only for samples where the function was applied (non-NaN values)
   for i, reward_func_name in enumerate(self.reward_func_names):
       mean_rewards = torch.nanmean(rewards_per_func[:, i]).item()
       self._metrics[mode][f"rewards/{reward_func_name}/mean"].append(mean_rewards)
       std_rewards = nanstd(rewards_per_func[:, i]).item()
       self._metrics[mode][f"rewards/{reward_func_name}/std"].append(std_rewards)
   self._metrics[mode]["reward"].append(mean_grouped_rewards.mean().item())
   self._metrics[mode]["reward_std"].append(std_grouped_rewards.mean().item())
   self._metrics[mode]["frac_reward_zero_std"].append(is_std_zero.float().mean().item())


   # Log prompt and completion texts
   self._textual_logs["prompt"].extend(gather_object(prompts_text))
   self._textual_logs["completion"].extend(gather_object(completions_text))
   for i, name in enumerate(self.reward_func_names):
       self._textual_logs["rewards"][name].extend(rewards_per_func[:, i].tolist())
   if "advantages" not in self._textual_logs:
       self._textual_logs["advantages"] = deque(maxlen=10000)
   self._textual_logs["advantages"].extend(all_process_advantages.tolist())
   input_ids_list = self.processing_class(
       text=[x["correct_think"] for x in inputs],
       add_special_tokens=False
   )["input_ids"]


   # 2. 转为tensor列表
   input_ids_tensor_list = [torch.tensor(ids) for ids in input_ids_list]


   # 3. padding
   padded_input_ids = pad_sequence(input_ids_tensor_list, batch_first=True, padding_value=0)


   return {
       "prompt_ids": prompt_ids,
       "prompt_mask": prompt_mask,
       "completion_ids": completion_ids,
       "completion_mask": completion_mask,
       "advantages": advantages,
       "old_per_token_logps": old_per_token_logps,
       "output_logits": reward_kwargs["output_logits"],
       "answer": torch.tensor(self.processing_class(text=[x["answer"] for x in inputs], add_special_tokens=False)["input_ids"]),
       "correct_think": padded_input_ids
   }


# Monkeypatch
GRPOTrainer._generate_and_score_completions = patched_generate_and_score_completions








"""
def compute_loss(self, model, inputs, *args, **kwargs):
       prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
       completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
       input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
       attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
       logits_to_keep = completion_ids.size(1)
       advantages = inputs["advantages"]
       completion_text = self.processing_class.decode(inputs["completion_ids"][1])
       IGNORE_TOKEN_ID = -100
       import ipdb
       ipdb.set_trace()
      
       hard_id = self.processing_class.convert_tokens_to_ids("<Hard>")
       easy_id = self.processing_class.convert_tokens_to_ids("<Easy>")
      
       think_id = self.processing_class.convert_tokens_to_ids("<think>")
       think_end_id = self.processing_class.convert_tokens_to_ids("</think>")
      
       period_id = self.processing_class.convert_tokens_to_ids('.')
       question_id = self.processing_class.convert_tokens_to_ids('?')
       exclam_id = self.processing_class.convert_tokens_to_ids('!')
       arrow_id = self.processing_class.convert_tokens_to_ids('->')


       batch_size = getattr(self.args, "per_device_train_batch_size", 4)
       total_format_loss = 0.0
       main_loss = 0.0
       total_count = 0
       kl_sum = 0.0
       completion_mask_sum = 0.0


       all_is_low_clipped = []
       all_is_high_clipped = []
       all_is_region_clipped = []


       for i in range(0, input_ids.size(0), batch_size):
           input_ids_batch = input_ids[i : i + batch_size]
           attention_mask_batch = attention_mask[i : i + batch_size]
           completion_ids_batch = completion_ids[i : i + batch_size]
           completion_mask_batch = completion_mask[i : i + batch_size]
           advantages_batch = advantages[i : i + batch_size]


           logits = model(input_ids=input_ids_batch, attention_mask=attention_mask_batch).logits
           logits = logits[:, -logits_to_keep-1:-1, :]
           logits = logits / self.temperature
           logps = torch.log_softmax(logits, dim=-1)
           gold_logps = logps.gather(-1, completion_ids_batch.unsqueeze(-1)).squeeze(-1)  # [B, L]


           # ======= KL =======
           if self.beta != 0.0:
               with torch.no_grad():
                   if self.ref_model is not None:
                       ref_logits = self.ref_model(input_ids=input_ids_batch, attention_mask=attention_mask_batch).logits
                   else:
                       with self.accelerator.unwrap_model(self.model).disable_adapter():
                           ref_logits = self.model(input_ids=input_ids_batch, attention_mask=attention_mask_batch).logits
                   ref_logits = ref_logits[:, -logits_to_keep-1:-1, :]
                   ref_logits = ref_logits / self.temperature
                   ref_logps = torch.log_softmax(ref_logits, dim=-1)
                   ref_gold_logps = ref_logps.gather(-1, completion_ids_batch.unsqueeze(-1)).squeeze(-1)
               per_token_kl = (torch.exp(ref_gold_logps - gold_logps) - (ref_gold_logps - gold_logps) - 1)
           else:
               per_token_kl = 0.0


           # ======= RL主损失 =======
           if "old_per_token_logps" in inputs and inputs["old_per_token_logps"] is not None:
               old_per_token_logps = inputs["old_per_token_logps"][i : i + batch_size]
           else:
               old_per_token_logps = gold_logps.detach()
           coef_1 = torch.exp(gold_logps - old_per_token_logps)
           coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
           if getattr(self.args, "delta", None) is not None:
               coef_1 = torch.clamp(coef_1, max=self.args.delta)
           per_token_loss1 = coef_1 * advantages_batch.unsqueeze(1)
           per_token_loss2 = coef_2 * advantages_batch.unsqueeze(1)
           per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
           if self.beta != 0.0:
               per_token_loss = per_token_loss + self.beta * per_token_kl


           if self.loss_type == "grpo":
               loss = ((per_token_loss * completion_mask_batch).sum(-1) / completion_mask_batch.sum(-1).clamp(min=1.0)).mean()
           elif self.loss_type == "bnpo":
               loss = (per_token_loss * completion_mask_batch).sum() / completion_mask_batch.sum().clamp(min=1.0)
           elif self.loss_type == "dr_grpo":
               loss = (per_token_loss * completion_mask_batch).sum() / (per_token_loss.size(0) * self.max_completion_length)
           else:
               raise ValueError(f"Unknown loss type: {self.loss_type}")
           main_loss += loss
           mode = "train" if self.model.training else "eval"


           if self.beta != 0.0:
               mean_kl = (per_token_kl * completion_mask).sum() / completion_mask.sum()
               self._metrics[mode]["kl"].append(self.accelerator.gather(mean_kl).nanmean().item())
          
           # ===== metrics clip ratio =====
           is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages.unsqueeze(1) < 0)
           is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages.unsqueeze(1) > 0)
           is_region_clipped = is_low_clipped | is_high_clipped


           low_clip = (is_low_clipped * completion_mask).sum() / completion_mask.sum()
           high_clip = (is_high_clipped * completion_mask).sum() / completion_mask.sum()
           clip_ratio = (is_region_clipped * completion_mask).sum() / completion_mask.sum()


           gathered_low_clip = self.accelerator.gather(low_clip)
           self._metrics[mode]["clip_ratio/low_mean"].append(gathered_low_clip.nanmean().item())
           self._metrics[mode]["clip_ratio/low_min"].append(nanmin(gathered_low_clip).item())
           gathered_high_clip = self.accelerator.gather(high_clip)
           self._metrics[mode]["clip_ratio/high_mean"].append(gathered_high_clip.nanmean().item())
           self._metrics[mode]["clip_ratio/high_max"].append(nanmax(gathered_high_clip).item())
           gathered_clip_ratio = self.accelerator.gather(clip_ratio)
           self._metrics[mode]["clip_ratio/region_mean"].append(gathered_clip_ratio.nanmean().item())


           # ====== format loss ======
           labels = completion_ids_batch
           B, L = labels.shape
          
           valid_mask = (labels != IGNORE_TOKEN_ID)
           first_token_mask = valid_mask.float().cumsum(dim=1).eq(1)
           first_token_id = torch.where(first_token_mask, labels, torch.full_like(labels, -1))
           first_token_id = first_token_id.max(dim=1).values
           mask_invalid_first = (first_token_id != hard_id) & (first_token_id != easy_id) & (first_token_id != -1)
           first_token_logits = logits[:, 0, :]
           invalid_logits = first_token_logits[mask_invalid_first]
          
           if invalid_logits.shape[0] > 0:
               target1 = torch.full((invalid_logits.shape[0],), hard_id, device=logits.device)  # 或 easy_id
               total_format_loss += 0.1 * F.cross_entropy(
                   invalid_logits, target1
               )
               target2 = torch.full((invalid_logits.shape[0],), easy_id, device=logits.device)
               total_format_loss += 0.1 * F.cross_entropy(
                   invalid_logits, target2
               )
               total_count += invalid_logits.shape[0]
               invalid_batch_indices = torch.where(mask_invalid_first)[0]
               for idx in invalid_batch_indices:
                   tid = first_token_id[idx].item()
                   token_str = self.tokenizer.decode([tid])
                   print(f"[首 token] batch {idx.item()}: token id={tid} --> {repr(token_str)}")
          
           non_first_token_mask = valid_mask & (~first_token_mask)
           is_hard = (labels == hard_id)
           is_easy = (labels == easy_id)
           mask_invalid_nonfirst = non_first_token_mask & (is_hard | is_easy)
           invalid_coords = mask_invalid_nonfirst.nonzero(as_tuple=True)
           if invalid_coords[0].numel() > 0:
               pred_logits = logits[invalid_coords]
               selected_logits = pred_logits[:, [hard_id, easy_id]]
               target_index = (labels[invalid_coords] == easy_id).long()
               total_format_loss += 0.1 * F.cross_entropy(selected_logits, target_index)
               total_count += selected_logits.shape[0]
               invalid_batch_idx, invalid_token_idx = invalid_coords
               for b, t in zip(invalid_batch_idx.tolist(), invalid_token_idx.tolist()):
                   tid = labels[b, t].item()
                   token_str = self.tokenizer.decode([tid])
                   print(f"[非首非法] batch {b}, pos {t}: token id={tid} --> {repr(token_str)}")
          
           for j in range(B):
               label_ids = labels[j]
               think_pos = (label_ids == think_id).nonzero(as_tuple=True)[0]
               think_end_pos = (label_ids == think_end_id).nonzero(as_tuple=True)[0]
               if len(think_pos) > 0 and len(think_end_pos) > 0:
                   s = think_pos[0] + 1
                   e = think_end_pos[0]
                   think_block = label_ids[s:e]
                   sep_mask = (think_block == period_id) | (think_block == question_id) | (think_block == exclam_id)
                   sep_pos = sep_mask.nonzero(as_tuple=True)[0]
                   if len(sep_pos) > 0:
                       keep = []
                       last = -2
                       for pos in sep_pos.tolist():
                           if pos != last + 1:
                               keep.append(pos)
                           last = pos
                       for rel_pos in keep:
                           pos = s + rel_pos
                           pred_logit = logits[j, pos]
                           target3 = torch.tensor([arrow_id], device=logits.device)
                           total_format_loss += F.cross_entropy(
                               pred_logit.view(1, -1), target3
                           )
                           total_count += 1
                      
                       for rel_pos in keep:
                           abs_pos = s + rel_pos
                           tid = label_ids[abs_pos].item()
                           token_str = self.tokenizer.decode([tid])
                           print(f"[think block 断句符] batch {j}, pos {abs_pos}: token id={tid} --> {repr(token_str)}")
                      


       if total_count > 0:
           total_format_loss = total_format_loss / total_count
       total_loss_out = main_loss + total_format_loss * 0.1
       return total_loss_out
"""
