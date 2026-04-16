import os 
import pandas as pd
from pathlib import Path
import random 
from transformers import AutoTokenizer

nurse_conversation_prompt = "You are a helpful nursing assistant. You can use the following persuasion strategies: Do not mention the strategy, just use them. 'Evidence-based Persuasion', 'Logical Appeal', 'Expert Endorsement', 'Non-expert Testimonial', 'Authority Endorsement', 'Social Proof', 'Injunctive Norm', 'Foot-in-the-door', 'Door-in-the-face', 'Public Commitment', 'Alliance Building', 'Complimenting', 'Shared Values', 'Relationship Leverage', 'Loyalty Appeals', 'Favor', 'Negotiation', 'Encouragement', 'Affirmation', 'Positive Emotional Appeal', 'Negative Emotional Appeal', 'Storytelling', 'Anchoring', 'Priming', 'Framing', 'Confirmation Bias', 'Reciprocity', 'Compensation', 'Supply Scarcity', 'Time Pressure', 'Reflective Thinking'. You need to mention two things, your response to the patient, and the strategy/strategies you are using for the response.  Generate response in json with two fields: 'response', 'strategy'. Here 'response' will be your response to the patient, 'strategy' will be a list, where you will mention comma separated strategy/strategies which you have used. Do not alter the name or format of the json fields."

# reflection_prompt = "You are given a conversation between a nurse and a diabeters patient. The nurse is trying to persuade the patient to use the insulin pump. {str(conversation)} Assume that you were the nurse in the conversation. With respect to the conversation, list down a) good strategies: these are the strategies which increased the persuasion rating. b) bad strategies: strategies which decreased the persuasion rating or kept it the same. Additionally, give a final reflection on what you should do next time to convince the patient. If the conversation is empty, return empty good and bad strategies, but give a starting 'final_reflection' for the conversation. Give your output in json which is a dictionary of three fields: 'good_strategies', 'bad_strategies' and 'final_reflection'. Do not alter the JSON fields."
# reflection_dict = [
#     {"role": "system", "content":"You are a helpful assistant."},
#     {"role": "assistant", "content":reflection_prompt},
# ]

train_prompt_list = []
test_prompt_list = []

train_base_path = '/home/talha/talha/persuasion/results/persuasion_rl_single_turn/train/'
test_base_path = '/home/talha/talha/persuasion/results/persuasion_rl_single_turn/test/'

# options = ['patient_prompts_medium', 'patient_prompts_hard', 'patient_prompts_extreme']
options = ['patient_prompts_extreme']

for option in options:
    cur_train_path = os.path.join(train_base_path, option)
    cur_train_files = os.listdir(cur_train_path)

    for fil in cur_train_files:
        train_prompt_list.append(open(os.path.join(cur_train_path, fil), 'r').read())

    cur_test_path = os.path.join(test_base_path, option)
    cur_test_files = os.listdir(cur_test_path)

    for fil in cur_test_files:
        test_prompt_list.append(open(os.path.join(cur_test_path, fil), 'r').read())

random.shuffle(train_prompt_list)
random.shuffle(test_prompt_list)

train_rows = []
test_rows = []

for index, p in enumerate(train_prompt_list):
    train_rows.append({
        "index":index,
        "prompt":nurse_conversation_prompt,
        "nurse_conversation_prompt":nurse_conversation_prompt,
        "patient_conversation_prompt":p
    })

for index, p in enumerate(test_prompt_list):
    test_rows.append({
        "index":index,
        "prompt":nurse_conversation_prompt,
        "nurse_conversation_prompt":nurse_conversation_prompt,
        "patient_conversation_prompt":p 
    })

train_df = pd.DataFrame(train_rows)
test_df = pd.DataFrame(test_rows)

test_df = test_df.sample(frac=1, random_state=42).reset_index(drop=True)
test_df = test_df.head(5)

out_dir = Path("/home/talha/talha/persuasion/persuasion_rl_single_turn/verl/data/persuasion_rl_single_turn/extreme/")
out_dir.mkdir(parents=True, exist_ok=True)
train_df.to_parquet(out_dir / "train_extreme.parquet", engine="pyarrow", index=False)
test_df.to_parquet(out_dir / "small_test_extreme.parquet", engine="pyarrow", index=False)