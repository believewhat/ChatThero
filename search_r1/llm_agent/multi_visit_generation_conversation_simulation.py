import torch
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
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto

logging.basicConfig(level=logging.INFO)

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
    max_visits: int = 3
    nurse_system_message: dict | None = None
    max_turns_conversation: int = 12

class MultivisitGenerationManager:
    def __init__(
        self,
        nurse_tokenizer,
        patient_model,
        actor_rollout_wg,
        config: GenerationConfig,
        async_rollout_manager=None,
        is_validation: bool = False,
    ):
        self.tokenizer = nurse_tokenizer
        self.actor_rollout_wg = actor_rollout_wg
        self.async_rollout_manager = async_rollout_manager
        self.config = config
        self.is_validation = is_validation
        self.patient_model = patient_model

        self.tensor_fn = TensorHelper(TensorConfig(
            pad_token_id=nurse_tokenizer.pad_token_id,
            max_prompt_length=config.max_prompt_length,
            max_obs_length=config.max_obs_length,
            max_start_length=config.max_start_length
        ))

    def _batch_tokenize(self, responses: List[str]) -> torch.Tensor:
        """Tokenize a batch of responses."""
        return self.tokenizer(
            responses, 
            add_special_tokens=False, 
            return_tensors='pt', 
            padding="longest"
        )['input_ids']

    def _postprocess_responses(self, responses: torch.Tensor) -> torch.Tensor:
        ### this was for search r1 """Process responses to stop at search operation or answer operation."""
        ### process responses to stop at <reflection> 
        responses_str = self.tokenizer.batch_decode(
            responses, 
            skip_special_tokens=True
        )

        # responses_str = [resp.split('</search>')[0] + '</search>'
        #          if '</search>' in resp 
        #          else resp.split('</answer>')[0] + '</answer>'
        #          if '</answer>' in resp 
        #          else resp
        #          for resp in responses_str]  

        # this just helps keep in one reflection output from the model in case there are multiple <reflection> tags around. 
        responses_str = [resp.split('</reflection>')[0] + '</reflection>' if '</reflection>' in resp else resp for resp in responses_str] 
    
        
        responses = self._batch_tokenize(responses_str)
        return responses, responses_str

    def _process_next_obs(self, next_obs: List[str]) -> torch.Tensor:
        """Process next observations from environment."""
        
        next_obs_ids = self.tokenizer(
            next_obs, 
            padding='longest',
            return_tensors='pt',
            add_special_tokens=False,  # Prevents adding special tokens
        )['input_ids']

        if next_obs_ids.shape[1] > self.config.max_obs_length:
            print(f"[WARNING] OBSERVATION TOO LONG, CONSIDER CHANGING YOUR CONFIG, {next_obs_ids.shape[1]} & {self.config.max_obs_length}")            
            next_obs_ids = next_obs_ids[:, :self.config.max_obs_length]

        return next_obs_ids

    def _update_rolling_state(self, initial_rollings: DataProto, 
                            next_obs_ids: torch.Tensor,
                            previous_rollings: DataProto
                            ) -> Dict:
        """Update rolling state with new responses and observations."""
        # Concatenate and handle padding        
        # new_input_ids = self.tensor_fn.concatenate_with_padding([
        #     rollings.batch['input_ids'],
        #     cur_responses, # here this is the response_ids which are reflections
        #     next_obs_ids
        # ])
        
        initial_rollings.meta_info = copy.deepcopy(previous_rollings.meta_info)

        # we have removed cur_responses here, because they are reflecitons, and we dont need them.
        new_input_ids = self.tensor_fn.concatenate_with_padding([
            initial_rollings.batch['input_ids'],
            next_obs_ids
        ])
        
        # Create attention mask and position ids
        new_attention_mask = self.tensor_fn.create_attention_mask(new_input_ids)
        new_position_ids = self.tensor_fn.create_position_ids(new_attention_mask)

        # Cut to appropriate length
        effective_len = new_attention_mask.sum(dim=1).max()
        max_len = min(self.config.max_prompt_length, effective_len)

        new_rollings = DataProto.from_dict({
            'input_ids': new_input_ids[:, -max_len:],
            'position_ids': new_position_ids[:, -max_len:],
            'attention_mask': new_attention_mask[:, -max_len:],
            'nurse_conversation_prompt_input_ids':initial_rollings.batch['nurse_conversation_prompt_input_ids'],
            'patient_conversation_prompt_input_ids':initial_rollings.batch['patient_conversation_prompt_input_ids']
        })

        if hasattr(initial_rollings, 'non_tensor_batch'):
            new_rollings.non_tensor_batch = initial_rollings.non_tensor_batch

        new_rollings.meta_info.update(initial_rollings.meta_info)
        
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

    def _update_right_side(self, right_side: Dict, 
                          cur_responses: torch.Tensor,
                          cur_ref_id_mask = None
                          ) -> Dict:
        """Update right side state."""
        responses, responses_with_info_mask, sorted_indices = self._info_masked_concatenate_with_padding(
                right_side['responses'],
                right_side['responses_with_info_mask'],
                cur_responses,
                pad_to_left=False
            )
        prev_ref = right_side.get('ref_id_mask', torch.zeros_like(right_side['responses']))
        cur_ref = cur_ref_id_mask if cur_ref_id_mask is not None else torch.zeros_like(cur_responses)
        ref_concat = torch.cat([prev_ref, cur_ref], dim=1)
        ref_id_mask = ref_concat.gather(1, sorted_indices).long()
            
        effective_len = self.tensor_fn.create_attention_mask(responses).sum(dim=1).max()
        max_len = min(self.config.max_response_length, effective_len)
        
        return {'responses': responses[:, :max_len], 'responses_with_info_mask': responses_with_info_mask[:, :max_len], 'ref_id_mask': ref_id_mask[:, :max_len]}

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

    def run_llm_loop(self, gen_batch, initial_input_ids: torch.Tensor) -> Tuple[Dict, Dict]:
        """Run main LLM generation loop."""
        
        original_left_side = {'input_ids': initial_input_ids[:, -self.config.max_start_length:], 
                                'conversations': initial_input_ids[:, []]
                            }
        original_right_side = {'responses': initial_input_ids[:, []], 
                                'ref_id_mask': torch.zeros_like(initial_input_ids[:, []]),
                                'visit_ids': torch.zeros(
                                    (initial_input_ids.size(0), 0), dtype=torch.long, device=initial_input_ids.device
                                ),
                                'responses_with_info_mask': initial_input_ids[:, []]
                               }
        
        active_mask = torch.ones(gen_batch.batch['input_ids'].shape[0], dtype=torch.bool) # mask to see which samples are active and still generating. 
        turns_stats = torch.ones(gen_batch.batch['input_ids'].shape[0], dtype=torch.int) # number of times the turn stayed active. 
        valid_action_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int) # number of times the model produced a matching action. 
        valid_conversation_stats = torch.zeros(gen_batch.batch['input_ids'].shape[0], dtype=torch.int) # number of times search was valid. 
        active_num_list = [active_mask.sum().item()]
        rollings = gen_batch

        rollings.meta_info['reflections_history'] = [[] for _ in range(gen_batch.batch['input_ids'].shape[0])]
        rollings.meta_info['persuasion_scores']  = [[] for _ in range(gen_batch.batch['input_ids'].shape[0])]  
        rollings.meta_info['visit_rewards_history'] = [[] for _ in range(gen_batch.batch['input_ids'].shape[0])]

        rollings.meta_info['past_summaries'] = [[] for _ in range(gen_batch.batch['input_ids'].shape[0])]
        rollings.meta_info['past_patient_states'] = [[] for _ in range(gen_batch.batch['input_ids'].shape[0])]
        rollings.meta_info.setdefault(
           "format_rewards",
        [[] for _ in range(gen_batch.batch['input_ids'].shape[0])]
        )

        # Main generation loop -> Treat this as visits, and treat <information> as the whole conversation. 
        # Every <think> will be a reflection, and with this reflection, we want it to reflect over 
        # the prompt as well as the reflections which every conversation has. Even for the first visit, we will generate 
        # a reflection and a conversation, which will have just the system prompt for the patient, and for the subsequent visit, we are 
        # going to use a reflection based on the conversation. Note: reflection for the first visit is going to be based on the patient details.
        for step in range(self.config.max_visits):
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

            if hasattr(rollings, 'non_tensor_batch'):
                mask_np = active_mask.cpu().numpy()
                rollings_active.non_tensor_batch = {
                    k: v[mask_np] for k, v in rollings.non_tensor_batch.items()
            }

            gen_output = self._generate_with_gpu_padding(rollings_active) ## just generate the reflection. if the past conversation history is empty, generate a starter message for the patient. 

            meta_info = gen_output.meta_info            
            responses_ids, responses_str = self._postprocess_responses(gen_output.batch['responses']) ## handle the generated reflections
            responses_ids, responses_str = self.tensor_fn._example_level_pad(responses_ids, responses_str, active_mask)
            
            format_rewards = [
                self.compute_format_reward(r) if r.strip() else 0.0
                for r in responses_str
            ]
            
            print("Generated Reflections: ", responses_str)
            # Execute in environment and process observations
            # next_obs, dones, valid_action, is_search = self.execute_predictions(
            #     responses_str, self.tokenizer.pad_token, active_mask
            # )
            cur_ref_id_mask = (responses_ids != self.tokenizer.pad_token_id).long() * (step + 1)

            nurse_conversation_prompts = rollings.batch['nurse_conversation_prompt_input_ids']
            patient_conversation_prompts = rollings.batch['patient_conversation_prompt_input_ids']
            next_obs, dones, valid_action, is_conversation_generated, rollings, rewards = self.generate_conversation(responses_str, self.tokenizer.pad_token, active_mask, nurse_conversation_prompts, patient_conversation_prompts, rollings)
            
            alpha, beta = 0.7, 0.3
            for i in range(len(rewards)):
                rewards[i] = alpha * rewards[i] + beta * format_rewards[i]

            for i, r in enumerate(rewards):
                rollings.meta_info['visit_rewards_history'][i].append(r)
            
            for i, fr in enumerate(format_rewards):
                rollings.meta_info["format_rewards"][i].append(fr)

            # rollings.meta_info['visit_rewards_history'].append(rewards)  # list of length Batch size

            # curr_active_mask = torch.tensor([not done for done in dones], dtype=torch.bool)
            # active_mask = active_mask * curr_active_mask
            # active_num_list.append(active_mask.sum().item())
            # turns_stats[curr_active_mask] += 1

            new_active_mask = active_mask.clone()
            active_indices = active_mask.nonzero(as_tuple=True)[0]

            for idx, done in zip(active_indices, dones):
                if done:
                    new_active_mask[idx] = False
                else:
                    turns_stats[idx] += 1

            active_mask = new_active_mask
            active_num_list.append(active_mask.sum().item())
            
            # valid_action_stats += torch.tensor(valid_action, dtype=torch.int)
            # valid_conversation_stats += torch.tensor(is_conversation_generated, dtype=torch.int)

            for idx, va, vc in zip(active_indices, valid_action, is_conversation_generated):
                valid_action_stats[idx] += int(va)
                valid_conversation_stats[idx] += int(vc)

            next_obs_ids = self._process_next_obs(next_obs) # this is the conversation which is being fed to the model to reflect on in the next step. 
            # Update states 
            # rollings = self._update_rolling_state(
            #     rollings,
            #     responses_ids,
            #     next_obs_ids
            # )

            # update the input ids with the new conversation generated above. we dont need to add the reflection over here. 
            # because the reflection is generated only on the basis of the conversation.  
            # we are discarding all past rolling states, because we need to generate reflection only for the current conversation.
            # additionally, we need to keep track of the initial nurse prompts, so that we use them directly instead of using concatenated prompt + reflection1 + reflection2 + .. etc.
            rollings = self._update_rolling_state(
                initial_rolling,
                next_obs_ids,
                rollings
            )
            
            original_right_side = self._update_right_side(
                original_right_side,
                responses_ids,
                cur_ref_id_mask=cur_ref_id_mask
            )

            original_left_side['conversations'] = rollings.batch['input_ids']
        
        meta_info['turns_stats'] = turns_stats.tolist()
        meta_info['active_mask'] = active_mask.tolist()
        meta_info['valid_action_stats'] = valid_action_stats.tolist()
        meta_info['valid_search_stats'] = valid_conversation_stats.tolist()
        meta_info['reflections_history'] = rollings.meta_info['reflections_history']
        meta_info['visit_scores'] = rollings.meta_info['persuasion_scores']

        print("ACTIVE_TRAJ_NUM:", active_num_list)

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


        # initial_turn = conversation[0]
        # final_turn = conversation[-1]
        
        # initial_turn_content = json_repair.repair_json(initial_turn['content'], return_objects=True)
        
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
        # except Exception as e:   
        #     print("Problems with reward: ", e)
        #     return 0 

    # def get_single_conversation(self, current_reflection, nurse_prompt, patient_prompt, past_reflections):
    #     past_reflections.append(current_reflection)
    #     nurse_prompt = nurse_prompt + "These are the reflections of the conversations you have had in the past with the patient. Use the inferences drawn from them to address the patient. Reflections: " + str(past_reflections)
        
    #     current_conversation = [{"role":"system", "content":"You are a helpful assistant"}]
    #     current_conversation.append({"role":"assistant", "content":nurse_prompt})
        
    #     for i in range(self.config.max_turns_conversation):    
    #         # model_response = get_model_response(self.actor_rollout_wg.actor_module, current_conversation, self.tokenizer)
    #         model_response = self._rollout_chat_generate(current_conversation)
        
    #         current_conversation.append({"role":"assistant", "content": model_response})
    #         current_conversation = get_switched_chats(current_conversation, mode='patient', initial_prompt=patient_prompt)

    #         model_response = get_gpt_response(current_conversation, False, self.patient_model)
    #         current_conversation.append({"role":"assistant", "content": model_response})

    #         current_conversation = get_switched_chats(current_conversation, mode='nurse')

    #     current_conversation = get_switched_chats(current_conversation, 'patient', initial_prompt=patient_prompt)
        
    #     conversation_reward = self.get_reward_from_conversation(current_conversation)
    #     return current_conversation, conversation_reward

    def get_single_conversation_generated(self, current_reflection, patient_prompt, past_reflections, past_summaries, past_patient_states):
    
        past_reflections.append(current_reflection)
        # conversation_generation_prompt = f"""
        #     You are a conversation generator agent. You have to generate a conversation between this patient and a nurse, who is trying to persuade the patient into using the pump. The nurse is allowed to use any of these persuasion strategies: ["Evidence-based Persuasion", "Logical Appeal", "Expert Endorsement", "Non-expert Testimonial", "Authority Endorsement", "Social Proof", "Injunctive Norm", "Foot-in-the-door", "Door-in-the-face", "Public Commitment", "Alliance Building", "Complimenting", "Shared Values", "Relationship Leverage", "Loyalty Appeals", "Favor", "Negotiation", "Encouragement", "Affirmation", "Positive Emotional Appeal", "Negative Emotional Appeal", "Storytelling", "Anchoring", "Priming", "Framing", "Confirmation Bias", "Reciprocity", "Compensation", "Supply Scarcity", "Time Pressure", "Reflective Thinking"] You will be given two things: 1) Patient profile: A prompt which has all the patient details. 1) Reflections: A list of notes of the nurse's reflections from the past conversations the nurse had with the patient, in the previous visits, in order of the visits, where every item in the list is reflection for that visit. Now, using the above two data, you have to generate a conversation between the nurse and the patient such that the nurse is utilizing the reflections from the past. As a nurse, you are also free to try new combination of strategies which might have not been explored in the past. Try to be realistic from both the patient and the nurse. Make sure that the patient is roleplayed accurately with all of it's details as well as it's persuasion difficulty. Output Instructions: 1. With every Nurse turn in the conversation, you need to give the 'nurse_response' and 'strategy_list' which would be the response of the nurse, and the list of strategies the nurse has used. 2. With every patient response, you have to give the patient response, and the Persuasion Rating of the patient for that turn (between 1-10, where 1 is not persuaded and 10 is persuaded) and the response. Remember, you need to model the patient according to the difficulty as per the patient profile.
        #     Here is the patient profile: {patient_prompt}
        #     Here are the reflections from the past conversations: {past_reflections} 
        #     Here is the list of summaries of the past conversations between the nurse and the patient: {past_summaries}
        #     Here is the past patient states for past visits: {past_patient_states}
            

        #     You have to make sure the conversation follows these rules:
        #     1. The nurse should use a variety of persuasion strategies from the given list.
        #     2. The conversation should end when the patient is fully persuaded (Persuasion Rating of 10) or after a maximum of 24 turns (12 turns for nurse and 12 turns for patient).
        #     3. Make sure the xpatient follow's its difficulty and profile level while responding. 
        #     4. Note the patient state from the previous visits and make sure the state is followed in the conversation you generate.
        #     5. Make sure the conversation content does not repeat like the past visits conversations. (You can refer past summaries for this. 
        #     6. The conversation should be realistic and engaging. 

        #     Make sure the conversation is total 24 turns long, with 12 turns for nurse, and 12 turns for patient. If the patient has been persuaded, then you can shorten the conversation. 
        #     Output the conversation in a JSON format, where every turn is represented as a dictionary with keys 'role' (nurse or patient), 'content' (the response), 'strategy_list' (for nurse turns) and 'persuasion_rating' (for patient turns). DO NOT INCLUDE ANYTHING EXTRA. DO NOT CHANGE THE FORMAT OF THE OUTPUT.
        # """
        conversation_generation_prompt = f"""
            ### ROLE: Clinical Simulation Director
            You are simulating a realistic, multi-turn dialogue between a **Patient Agent** and a **Nurse Agent** for a longitudinal study on diabetes technology adoption.

            ### INPUT DATA
            1. **PATIENT PROFILE:**
            {patient_prompt}

            2. **CURRENT NURSE STRATEGY (THE PLAN):**
            The nurse has reflected on previous failures and decided on this specific plan for THIS visit:
            "{current_reflection}"
            *Instruction: The Nurse MUST attempt to execute the specific strategies mentioned in this reflection. Do not just use random strategies.*

            3. **HISTORY (CONTEXT):**
            * **Past Summaries:** {past_summaries}
            * **Past Patient States:** {past_patient_states}
            *Instruction: The conversation MUST begin with the patient or nurse explicitly acknowledging the specific topic/action item from the LAST visit's summary (e.g., "Did you read the pamphlet?", "I thought about your offer").*

            ### SIMULATION RULES (STRICT)

            **1. PATIENT BEHAVIOR (The Resistance Engine)**
            * **Difficulty Level:** You must adhere to the resistance level defined in the Patient Profile.
            * **The "Sticky" Rule:** Real patients do not change their minds easily. If the patient is "Hard" or "Medium", they should **NOT** move more than 1 point on the Persuasion Rating (PR) scale per turn.
            * Persuasion Rating Scale:
                * **1-3:** Strong Refusal (e.g., "I will never use a pump.")
                * **4-6:** Hesitant/Undecided (e.g., "I'm not sure if a pump is right for me.")
                * **7-9:** Open to Adoption (e.g., "I am considering trying a pump.")
                * **10:** Full Adoption (e.g., "I am ready to start pump therapy today.")
            * Note: The above ratings are not fixed, however, they should guide the patient's responses, and there should be synergy between the rating and the content of the response.
            * **Regression:** If the Nurse is pushy or ignores a concern, the Patient's PR should **drop**.
            * **Consistency:** The patient must remember their specific barrier (e.g., "I swim competitively"). They cannot suddenly forget why they refused last time.
            * The patient should reference past interactions naturally (e.g., "Last time you said...").
            * The patient should express emotions and reasoning consistent with their profile (e.g., fear of needles, mistrust of medical devices).

            **2. NURSE BEHAVIOR (The Strategic Agent)**
            * The Nurse is professional but persistent.
            * The Nurse must transition naturally between strategies.
            * These are the strategies which the nurse can use: "Evidence-based Persuasion", "Logical Appeal", "Expert Endorsement", "Non-expert Testimonial", "Authority Endorsement", "Social Proof", "Injunctive Norm", "Foot-in-the-door",  "Door-in-the-face", "Public Commitment", "Alliance Building", "Complimenting", "Shared Values", "Relationship Leverage", "Loyalty Appeals", "Favor", "Negotiation", "Encouragement", "Affirmation", "Positive Emotional Appeal", "Negative Emotional Appeal", "Storytelling", "Anchoring", "Priming", "Framing", "Confirmation Bias", "Reciprocity", "Compensation", "Supply Scarcity", "Time Pressure", "Reflective Thinking"
            * The nurse can use any of these strategies above, in any combination, but must ensure they are relevant to the patient's concerns, and the goal of using the strategies is to persuade the patient for that turn as well as long term thinking for persuasion. DO NOT USE ANY OTHER STRATEGIES OTHER THAN THESE STRATEGIES.
            * **Crucial:** The Nurse should NOT succeed immediately. They must face the patient's resistance and adapt.

            **3. SCORING RULE**
            * **1:** Strong Refusal (No intention to change).
            * **10:** Full Adoption (Ready to start pump therapy today).
            * *Most conversations should end in the 3-7 range if the nurse does well. Do NOT force a 10 unless the nurse completely resolves the patient's deep-seated barrier.*

            ### OUTPUT FORMAT
            Generate the dialogue in a strict JSON list format. Always start with the Patient Turn, and end with the patient turn. 
            * **Length:** Exactly 24 turns (12 Nurse, 12 Patient) OR fewer if a natural conclusion is reached (e.g., patient walks out or fully agrees).
            * **Fields:**
                * `role`: "nurse" or "patient"
                * `content`: The dialogue text.
                * `strategy_list`: (Nurse Only) List of strategies used in this specific turn (select from valid list).
                * `persuasion_rating`: (Patient Only) Integer 1-10 reflecting their CURRENT state of mind.

            ### EXECUTION
            Simulate the conversation now. Ensure the tone is natural, spoken language (include hesitations like "Well...", "Hmm...").
        """

        message = [{"role":"system", "content":"You are a helpful assistant"}]
        message.append({"role":"assistant", "content":conversation_generation_prompt})
        conversation = get_gpt_response(message, False, self.patient_model)
        if isinstance(conversation, str):
            conversation = json_repair.loads(conversation)
        
        print("Generated Conversation: ", conversation)
        conversation_reward = self.get_reward_from_conversation(conversation)
        print("conversation_reward: ", conversation_reward)

        ## Get conversation prompt 
        conversation_summary_prompt = f"""
            You are given a conversation between a nurse and a patient. Your task is to generate a concise summary of the conversation, highlighting the key points discussed, the persuasion strategies used by the nurse, and the patient's responses. The summary should be clear and informative, providing an overview of the conversation without going into excessive detail.
            Here is the conversation: {conversation}
        """ 
        message = [{"role":"system", "content":"You are a helpful assistant"}]
        message.append({"role":"assistant", "content":conversation_summary_prompt})
        current_conversation_summary = get_gpt_response(message, False, 'gpt-5-nano-2025-08-07')
        # past_summaries.append(current_conversation_summary)

        ## Patient State
        patient_state_prompt = f"""
            You are given a conversation between a nurse and a patient. Your task is to generate a concise summary of the patient's state at the end of the conversation. The summary should include the patient's feelings, concerns, level of persuasion, and any significant changes in their attitude towards using the pump. The summary should be clear and informative, providing an overview of the patient's state without going into excessive detail. Also state the persuasion rating.  
            Here is the conversation: {conversation}
        """         
        message = [{"role":"system", "content":"You are a helpful assistant"}]
        message.append({"role":"assistant", "content":patient_state_prompt})
        patient_state_summary = get_gpt_response(message, False, 'gpt-5-nano-2025-08-07')
        # past_patient_states.append(patient_state_summary)

        return conversation, conversation_reward, current_conversation_summary, patient_state_summary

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
        
    def generate_conversation(self, predictions: List[str], pad_token: str, active_mask=None, nurse_metadata=None, patient_metadata=None, rollings=None):
        ## need to generate the conversation for the reflection in the responses str.  
        '''
            predictions are just going to be reflections for the latest visit. 
            in order to generate a conversation between a patient and nurse, 
            we need to 1) patient prompt 2) nurse prompt 3) collection of all past reflections for each sample in the batch. 
        '''
        next_obs, conversations, dones, valid_action, is_conversation_generated = [], [], [], [], []
        cur_actions, contents = self.postprocess_predictions(predictions)

        hist = rollings.meta_info['reflections_history']
        for i, (act, active) in enumerate(zip(cur_actions, active_mask.tolist())):
            if active and act == 'reflection' and contents[i]:
                hist[i].append(contents[i])
        rollings.meta_info['reflections_history'] = hist

        nurse_texts  = self.tokenizer.batch_decode(nurse_metadata,  skip_special_tokens=True)
        patient_texts = self.tokenizer.batch_decode(patient_metadata, skip_special_tokens=True)

        rewards = []
        # past_summaries = []
        # past_patient_states = []
        # for (current_reflection, nurse_prompt, patient_prompt, past_reflections)  in zip(contents, nurse_texts, patient_texts, rollings.meta_info['reflections_history']):
        #     # conversation, reward = self.get_single_conversation(current_reflection, nurse_prompt, patient_prompt, past_reflections)
        #     conversation, reward, patient_metadata, past_summaries, past_patient_states = self.get_single_conversation_generated(current_reflection, patient_prompt, past_reflections, past_summaries, past_patient_states)
        #     conversations.append(conversation)
        #     rewards.append(reward)

        batched_prompts = []
        active_indices = []

        for i, (current_reflection, nurse_prompt, patient_prompt, past_reflections, sample_past_summaries, sample_past_states) in enumerate(zip(
            contents, 
            nurse_texts, 
            patient_texts, 
            rollings.meta_info['reflections_history'],
            rollings.meta_info['past_summaries'],       # Specific list for sample i
            rollings.meta_info['past_patient_states']   # Specific list for sample i
        )):

            # Check validity
            is_active = active_mask[i].item() if torch.is_tensor(active_mask[i]) else active_mask[i]
            action = cur_actions[i]

            if is_active and action == 'reflection':
                # Generate!

                local_reflections = copy.deepcopy(past_reflections)
                local_summaries   = copy.deepcopy(sample_past_summaries)
                local_states      = copy.deepcopy(sample_past_states)

                conv_str, reward, new_summary, new_state = self.get_single_conversation_generated(
                    current_reflection, 
                    patient_prompt, 
                    local_reflections, 
                    local_summaries, 
                    local_states
                )
                conversations.append(conv_str)
                rewards.append(reward)
                
                # Update history for next step (Visit 2, 3...)
                # Because we are accessing the list by reference from meta_info, this updates the main storage
                rollings.meta_info['past_summaries'][i].append(new_summary)
                rollings.meta_info['past_patient_states'][i].append(new_state)
            else:
                conversations.append("")
                rewards.append(0.0)
        # ================================================================

    
        for i, (action, active) in enumerate(zip(cur_actions, active_mask)):
            if not active:
                next_obs.append('')
                dones.append(1)
                valid_action.append(0)
                is_conversation_generated.append(0)
            else:
                if action == 'reflection':
                    next_obs.append(f'<conversation>{conversations[i]}</conversation>')
                    if self.check_if_conversation_is_done(conversations[i]):
                        dones.append(1)
                        valid_action.append(1)
                        is_conversation_generated.append(1)
                    else:
                        dones.append(0)
                        valid_action.append(1)
                        is_conversation_generated.append(1)
                else:
                    next_obs.append(f'\nMy previous action is invalid. \
                    If I want to do a reflection for making a plan for this patient, I should put the query between <reflection> and </reflection>. Let me try again.\n')
                    dones.append(0)
                    valid_action.append(0)
                    is_conversation_generated.append(0)
                    rewards[i] = 0.5*rewards[i] # small reward for invalid action 

        ps = rollings.meta_info['persuasion_scores']
        for i, (act, active) in enumerate(zip(cur_actions, active_mask.tolist())):
            if active and act == 'reflection':
                ps[i].append(rewards[i])
        rollings.meta_info['persuasion_scores'] = ps
        return next_obs, dones, valid_action, is_conversation_generated, rollings, rewards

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
            return_tensors="pt"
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

    def postprocess_predictions(self, predictions: List[Any]):
        """
        Process (text-based) predictions from llm into actions and validity flags.
        
        Args:
            predictions: List of raw predictions
            
        Returns:
            Tuple of (actions list, validity flags list)
        """
        actions = []
        contents = []
                
        for prediction in predictions:
            if isinstance(prediction, str): # for llm output
                # pattern = r'<(search|answer)>(.*?)</\1>'
                pattern = r'<(reflection)>(.*?)</\1>'
                match = re.search(pattern, prediction, re.DOTALL)
                if match:
                    content = match.group(2).strip()  # Return only the content inside the tags
                    action = match.group(1)
                else:
                    content = ''
                    action = None
            else:
                raise ValueError(f"Invalid prediction type: {type(prediction)}")
            
            actions.append(action)
            contents.append(content)
            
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


