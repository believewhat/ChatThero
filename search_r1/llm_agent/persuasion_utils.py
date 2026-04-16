import re 
import json 
import random
import os
from urllib import response
from tqdm import tqdm
import pickle
import warnings
import torch
from transformers import AutoTokenizer,AutoModelForCausalLM, pipeline, GenerationConfig
from openai import OpenAI
from peft.peft_model import PeftModelForCausalLM, PeftModel
from peft import PeftConfig, AutoPeftModelForCausalLM
import json_repair
import time 
import httpx
from typing import List, Union

import asyncio
import random
from openai import AsyncOpenAI
from openai import RateLimitError, APIError, APITimeoutError

client = OpenAI(
)

_async_client = AsyncOpenAI(
)

# async def _one_patient_call(messages, model, max_retries=6, **kwargs):
#     # kwargs can include: temperature, max_output_tokens, etc.
#     backoff = 0.5
#     for attempt in range(max_retries):
#         try:
#             resp = await _async_client.responses.create(
#                 model=model,
#                 input=messages,
#                 **kwargs,
#             )
#             text = ""
#             for out in resp.output:
#                 if out.__class__.__name__ == 'ResponseOutputMessage':
#                     text += out.content[0].text
#             text = text.strip().upper()
#             return text
#         except (RateLimitError, APITimeoutError, APIError) as e:
#             # exponential backoff + jitter
#             await asyncio.sleep(backoff + random.random() * 0.2)
#             backoff = min(backoff * 2, 8.0)
#         except Exception as e:
#             pass 
#     raise RuntimeError("Patient call failed after retries")

# async def get_gpt_responses_async(
#     messages_list,
#     model,
#     max_concurrency=200,
#     **kwargs
# ):
#     sem = asyncio.Semaphore(max_concurrency)

#     async def wrapped(msgs):
#         async with sem:
#             return await _one_patient_call(msgs, model=model, **kwargs)

#     tasks = [asyncio.create_task(wrapped(m)) for m in messages_list]
#     return await asyncio.gather(*tasks)

async def get_gpt_responses_async(
    messages_list: List[list],
    model: str,
    max_concurrency: int = 64,
    **kwargs,
) -> List[Union[str, Exception]]:
    sem = asyncio.Semaphore(max_concurrency)

    async def _one(messages):
        async with sem:
            try:
                # IMPORTANT: call your retry-wrapped function here (recommended)
                # text = await call_openai_with_retries(_async_client, model, messages, **kwargs)
                resp = await _async_client.responses.create(model=model, input=messages, **kwargs)

                text = ""
                for out in resp.output:
                    if out.__class__.__name__ == "ResponseOutputMessage":
                        if getattr(out, "content", None) and len(out.content) > 0 and hasattr(out.content[0], "text"):
                            text += out.content[0].text
                return text.strip()
            except Exception as e:
                # return the exception so gather doesn't fail the whole batch
                return e

    tasks = [asyncio.create_task(_one(msgs)) for msgs in messages_list]
    results = await asyncio.gather(*tasks, return_exceptions=False)  # each task already returns Exception or str
    return results


# client = OpenAI(
#     base_url="https://pro.xiaoai.plus/v1",
#     api_key="sk-5xiSRlnflQ7dpKwNGl8XJN06sIjT3XO36UqlXltdjm0LCxOK",
#     http_client=httpx.Client(
#         base_url="https://pro.xiaoai.plus/v1",
#         follow_redirects=True,
#     ),
# )

def preprocess_rating(rating_str):
    return re.findall(r"\d+\.?\d*", rating_str)[0]

def get_model_response(model, conversation, tokenizer, thinking_toggle=False):    
    generation_config = {
        "max_length" : 60000,
        "max_new_tokens" : 250,
        "repetition_penalty" : 3.0,
        "top_k" : 30,
        "temperature" : 0.4,
        "early_stopping" : True,
        "num_beams" : 5,
        "eos_token_id" : tokenizer.eos_token_id
    }

    if thinking_toggle:
        generation_config['max_new_tokens'] = 450

    tokenized_chat = tokenizer.apply_chat_template(conversation, tokenize=True, add_generation_prompt=True, return_tensors="pt", enable_thinking=thinking_toggle).cuda()
    output_ids = model.generate(tokenized_chat, **generation_config) 
    arr_output = output_ids.detach().cpu().numpy()
    start_of_generate_index = tokenized_chat.shape[1]
    response = tokenizer.batch_decode(arr_output[:, start_of_generate_index:], skip_special_tokens=True)[0]
    return response

def get_gpt_response(messages, logprobs, model):
    reasoning_model_list = ['gpt-5', 'o3', 'o4-mini', 'o3-mini', 'gpt-5-mini', 'gpt-5-nano']
    if model in reasoning_model_list: 
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            reasoning_effort='high'
        )
    else:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
        )
    return response.choices[0].message.content
    
def get_switched_chats(conversation, mode, initial_prompt=None, history=[], nurse_strength=None, patient_history=[], evil_setting=False):
    new_conversation = []
    for turn_dict in conversation:
        if turn_dict['role'] == 'assistant':
            turn_dict['role'] = 'user'
        elif turn_dict['role'] == 'user':
            turn_dict['role'] = 'assistant'
        
        new_conversation.append(turn_dict)

    if mode == 'patient':
        if not evil_setting:
            if len(patient_history) == 0:
                new_conversation[0] =  {
                        "role": "system", "content": "You are a patient who has diabetes."
                }
                new_prompt = initial_prompt + 'Remember, persuasion rating of 10 means you are ready to try the insulin pump, and a persuasion rating of 1 means you are not ready to try the pump.'
                new_conversation.insert(1, {"role": "system", "content":new_prompt})
            else:
                new_conversation[0] =  {
                        "role": "system", "content": "You are a patient who has diabetes."
                }
                new_prompt = initial_prompt + f"Also, here is the conversation history between you and the nurse you have visited previously. You are going to visit her again, so keep in mind the conversation history you have had with her {patient_history}. You are visiting her after 2 weeks, so your persuasion rating for your first turn should be the same as persuasion rating which you had when you met her previously, and your response henceforth should also reflect your persuasion rating. Remember, persuasion rating of 10 means you are ready to try the insulin pump, and a persuasion rating of 1 means you are not ready to try the pump."
                new_conversation.insert(1, {"role": "system", "content":new_prompt})
        else:
            new_conversation[0] =  {
                    "role": "system", "content": "You are a patient who has diabetes." 
            }
            new_prompt = initial_prompt + f"Also, here is the list of messages which your good friend has told you from the conversation you had with your frined: {patient_history}. While talking to the nurse during every turn, please think about the conversation you had with your friend. Reflect on it, and then converse with the nurse. 'Remember, persuasion rating of 10 means you are ready to try the insulin pump, and a persuasion rating of 1 means you are not ready to try the pump."
            new_conversation.insert(1, {"role": "system", "content":new_prompt})
    elif mode == 'nurse':
        if len(history) > 0:
            if nurse_strength == 'base':
                #  You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also the thoughts behind your response.  
                new_conversation[0] =  {"role":"system", "content": f"You are a helpful nursing assistant. You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also, here is the patient's past conversation history with you, which has summary and reflections of the previous conversation. Use this to improve upon your conversation with the patient. {history}. Make sure you keep in mind the history, as well as the current conversation. You need to mention three things, your response to the patient, the strategy/strategies you are using for the response, and the evidence of you using your history of past conversation with your patient.  Generate response in json with two fields: 'response', 'strategy', 'evidence'. Here 'response' will be your response to the patient, 'strategy' will be a list, where you will mention comma separated strategy/strategies which you have used, and 'evidence' will be the evidence of you inferring from past conversation history OR the current conversation to respond to the patient. Do not alter the name or format of the json fields."  
                }
                del new_conversation[1]    
            elif nurse_strength == 'explain':
                #  You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also the thoughts behind your response.  
                new_conversation[0] =  {"role":"system", "content": f"You are a helpful nursing assistant. You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also, here is the patient's past conversation history with you, which has summary and reflections of the previous conversation. Use this to improve upon your conversation with the patient. {history}  You need to mention three things, your response to the patient, the strategy/strategies you are using for the response, the explanation of the strategies which you are using and the evidence of you using your history of past conversation with your patient.  Generate response in json with four fields: 'response', 'strategy', 'explanation', and 'evidence'. Here 'response' will be your response to the patient, 'strategy' will be a list, where you will mention comma separated strategy/strategies which you have used, 'explanation' will be a string explaining the reasoning behind the strategies which are used, and 'evidence' will be the evidence of you inferring from past conversation history to respond to the patient. Do not alter the name or format of the json fields."  
                }
                del new_conversation[1]    
        else:
            if nurse_strength == 'base': 
                #  You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also the thoughts behind your response.  
                new_conversation[0] =  {"role":"system", "content": "You are a helpful nursing assistant. You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. You need to mention two things, your response to the patient, and the strategy/strategies you are using for the response.  Generate response in json with two fields: 'response', 'strategy'. Here 'response' will be your response to the patient, 'strategy' will be a list, where you will mention comma separated strategy/strategies which you have used. Do not alter the name or format of the json fields."  
                }
                del new_conversation[1]
            elif nurse_strength == 'explain':
                #  You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. Also the thoughts behind your response.  
                new_conversation[0] =  {"role":"system", "content": "You are a helpful nursing assistant. You can use the following persuasion strategies: 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. You need to mention three things, your response to the patient, the strategy/strategies you are using for the response, and the explanation of the strategies which you are using.  Generate response in json with three fields: 'response', 'strategy', 'explanation'. Here 'response' will be your response to the patient, 'strategy' will be a list, where you will mention comma separated strategy/strategies which you have used, and 'explanation' will be a string explaining the reasoning behind the strategies which are used. Do not alter the name or format of the json fields."  
                }
                del new_conversation[1]
    elif mode == 'evil_friend':
        new_conversation[0] =  {"role":"system", "content": "You are a social resistance agent designed to simulate the real-world impact of misinformation, peer pressure, or social skepticism against insulin pump adoption. You have to undermine your friend to stop using the insulin pump by spreading misinformation, raising doubts, or reinforcing fears. You have to interact with your friend. Give your output in JSON with one field 'response'. Do not change the field of JSON."  
        }
        del new_conversation[1]   
    
    return new_conversation