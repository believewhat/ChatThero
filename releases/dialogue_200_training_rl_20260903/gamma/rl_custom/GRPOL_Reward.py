# custom_reward.py


import torch
import torch.nn.functional as F
import re
import math




def get_first_tag_logits(output_logits, completion_text, tokenizer):
   match = re.search(r'<(Hard|Easy)>', completion_text)
   if not match:
       return 1.0


   tag_str = "<" + match.group(1) + ">"
   tag_ids = tokenizer.encode(tag_str, add_special_tokens=False)
   encoding = tokenizer(completion_text, add_special_tokens=False)
   input_ids = encoding['input_ids']


   # 在 input_ids 里用滑窗找出第一个完整 tag
   tag_start_idx = None
   for i in range(len(input_ids) - len(tag_ids) + 1):
       if input_ids[i:i + len(tag_ids)-1] == tag_ids[:-1]:
           tag_start_idx = i
           break
   if tag_start_idx is None:
       return 1.0


   # Qwen: <Hard> 形如 ['<', 'Hard', '>']，通常 tag_ids[1] 才是 'Hard'
   hard_id = tokenizer.convert_tokens_to_ids('Hard')
   easy_id = tokenizer.convert_tokens_to_ids('Easy')
   logits = output_logits[tag_start_idx + 1]  # 取 <Hard> 的 'Hard' 部分
   probs = F.softmax(logits, dim=-1)
   prob_hard = probs[hard_id].item()
   prob_easy = probs[easy_id].item()
   denom = prob_hard + prob_easy
   if denom == 0:
       return 1.0
   prob = prob_hard / denom
   return prob


def compute_length_penalty(think_steps, logit_coef):
   penalty = 0
   if len(think_steps) == 0:
       return penalty
   center = 10 + 30 * logit_coef  # logit_coef=0=>10, logit_coef=1=>40
   for step in think_steps:
       word_count = len(step.split())
      
       # sigmoid centered at 20, steepness=1/4, 可调 k 越大越陡
       k = 0.3  # 控制斜率，0.2 ≈ 1/5，越大曲线越陡
       penalty += torch.sigmoid(torch.tensor(k * (word_count - center)))
   return 1 - penalty / len(think_steps)


def compute_format_reward(output_text):
   return int("<Hard>" in output_text or "<Easy>" in output_text)




def compute_accuracy_reward(is_correct):
   return 1 if is_correct else 0


def compute_total_reward(
   output_text, output_logits, tokenizer, is_correct, think_steps, think_len, penalty_lambda=0.5
):
   # 2. 解析logit系数
   if output_logits is not None:
       logit_coef = get_first_tag_logits(output_logits, output_text, tokenizer)
   else:
       logit_coef = 1.0
   # 3. 惩罚/奖励
   length_penalty = compute_length_penalty(think_steps, logit_coef)
   format_reward1 = compute_format_reward(output_text)
   format_reward2 = compute_format_reward('\n'.join(think_steps))
   if format_reward1 == 1:
       format_reward = 0.5
   elif format_reward2 == 1 and format_reward1 == 0:
       format_reward = 1
   else:
       format_reward = 0
   accuracy_reward = compute_accuracy_reward(is_correct)
   think_chain = output_text.split("<think>")[1].split("</think>")[0]
   think_chain_len = 0
   if '->' in output_text:
       think_chain_len = len(think_chain.split('->'))
       think_chain_len_tensor = torch.tensor(think_chain_len, dtype=torch.float32)
       think_chain_len = torch.sigmoid(1.021 * (think_chain_len_tensor - 5.5))
   total_reward = min(len(think_steps) / (think_len * logit_coef), 1.0) * 1/8 + length_penalty * 1/8 + format_reward * 1/8 + think_chain_len * 1/8 + accuracy_reward * 1/2
   print("length_penalty:", length_penalty, "format_reward:", format_reward, 'chain_reward:', think_chain_len, "accuracy_reward:", accuracy_reward)
   return total_reward


def get_choice(answer: str, options: dict):
   from thefuzz import fuzz
   highest_score = -1
   highest_option = None
   for char, opt in options.items():
       option = char + ": " + opt
       score = max(fuzz.ratio(answer, option), fuzz.ratio(answer, char), fuzz.ratio(answer, opt))
       if score > highest_score:
           highest_score = score
           highest_option = char
   return highest_option


def split_think_steps(think_chain):
   steps = re.split(r'(?:->|[.!?\n])', think_chain)
   return [s.strip() for s in steps if s.strip()]


def accuracy_reward(completions, **kwargs):
   solutions = kwargs['answer']
   options_list = kwargs['options']
   logits_list = kwargs['output_logits']
   tokenizer = kwargs['tokenizer']
   rewards = []
   for idx, content in enumerate(completions):
       output_logits = logits_list[idx] if logits_list is not None else None
       gold_answer = solutions[idx]
       options = options_list[idx]
       pattern = r'<answer>(.*?)</answer>'
       match = re.search(pattern, content, re.DOTALL)
       if match:
           parsed_answer = match.group(1).strip()
           pred_answer = get_choice(parsed_answer, options)
           is_correct = gold_answer == pred_answer
       else:
           is_correct = False


       think_steps = []
       if "<think>" in content and "</think>" in content:
           think_chain = content.split("<think>")[1].split("</think>")[0]
           think_steps = split_think_steps(think_chain)
       reward = compute_total_reward(
           output_text=content,
           output_logits=output_logits,
           tokenizer=tokenizer,
           is_correct=is_correct,
           think_steps=think_steps,
           think_len=100,
           penalty_lambda=1.0
       )
       rewards.append(reward)
   avg_reward = sum(rewards) / len(rewards) if rewards else 0
   print(f"Total Reward: {avg_reward:.4f}")
   return rewards


def reward_with_tokenizer(reward_func, tokenizer):
   def wrapper(*args, **kwargs):
       kwargs["tokenizer"] = tokenizer
       return reward_func(*args, **kwargs)
   return wrapper
