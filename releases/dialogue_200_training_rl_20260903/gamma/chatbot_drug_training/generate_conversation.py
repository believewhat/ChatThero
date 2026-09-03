import json
import sys
import os
from openai import OpenAI

client = OpenAI(
  api_key=os.environ['OPENAI_API_KEY'],
)
strategies = [
    "Motivational Interviewing (MI): Explore the individual's values and goals to ignite their motivation for change.",
    "Cognitive Behavioral Therapy (CBT): Identify and modify negative thought patterns and behaviors linked to substance use.",
    "Solution-Focused Brief Therapy (SFBT): Focus on the individual's strengths and past successes to achieve their recovery goals.",
    "Peer Support Programs: Leverage group support or mutual-help networks to foster accountability and a sense of belonging.",
    "Mindfulness-Based Interventions (MBIs): Incorporate mindfulness practices to improve emotional regulation and reduce cravings.",
    "Behavioral Activation (BA): Promote engaging in meaningful activities to replace substance-related behaviors.",
    "Relapse Prevention Strategies: Develop skills to recognize triggers and implement coping mechanisms to avoid relapse.",
    "Strength-Based Approach: Highlight the individual's resilience and personal resources to empower recovery efforts.",
    "Psychoeducation on Addiction and Recovery: Educate the individual about the effects of substances and the benefits of recovery.",
    "Harm Reduction Framework: Provide strategies to minimize immediate harm while working towards cessation.",
    "Family and Social Support Involvement: Engage family or trusted individuals in the process to strengthen the support network.",
    "Self-Compassion Practices: Encourage self-kindness to build confidence and reduce guilt associated with substance use.",
    "Coping Skill Development: Equip the individual with practical skills to manage stress, anxiety, and other challenges without substances."
]

# Predefined actionable strategies for GPT-4 to choose from
predefined_strategies = [
        "1. Explore specific hobbies or interests the patient can engage in to replace addictive behaviors (e.g., art, sports, volunteering). If you didn't see any hobbies information in patient profile, you need to guess based on patient's hobby",
        "2. Develop a structured daily routine to bring stability and reduce idle time that might trigger relapse.",
        "3. Introduce grounding techniques such as sensory exercises or physical activities to manage anxiety or cravings.",
        "4. Suggest joining a support group or community to build social connections with individuals on similar journeys.",
        "5. Provide psychoeducation on how addiction affects the brain and emotional regulation.",
        "6. Work on identifying and addressing specific emotional triggers through reflective exercises.",
        "7. Practice assertive communication techniques for setting boundaries with peers or environments that encourage substance use.",
        "8. Encourage the patient to journal their thoughts and emotions as a way to process experiences and identify patterns related to cravings or triggers.",
        "9. Introduce relaxation techniques such as progressive muscle relaxation or guided imagery to alleviate stress and improve emotional well-being.",
        "10. Help the patient set short-term and long-term goals to maintain focus and motivation during their recovery journey.",
        "11. Explore mindfulness-based activities like meditation, yoga, or tai chi to promote self-awareness and emotional regulation.",
        "12. Identify and reinforce the patient’s personal strengths and past successes to build confidence in their ability to overcome challenges.",
        "13. Provide education on the importance of nutrition, sleep, and exercise in supporting recovery and overall health.",
        "14. Develop a crisis plan for managing high-risk situations or moments of intense cravings, including a list of emergency contacts and actions.",
        "15. Encourage the patient to create a vision board or list of positive outcomes they hope to achieve through recovery as a source of inspiration.",
        "16. Discuss the concept of gratitude and suggest keeping a gratitude journal to focus on positive aspects of life and maintain perspective.",
        "17. Offer resources or referrals for complementary therapies, such as art therapy, music therapy, or animal-assisted therapy, to enhance emotional support.",
        "18. Support the patient in finding meaningful ways to contribute to their community, such as mentoring, advocacy, or local initiatives, to foster a sense of purpose."
    ]
# Define a function to generate prompts for GPT-4
def generate_prompt(user_analysis):
    prompt = f"The following is the analysis of a patient:\n\n{user_analysis}\n\n"
    prompt += "As a therapist meeting this patient for the first time(the doctor didn't have any information of patient to begin with), create a detailed, step-by-step conversation that incorporates the following strategies: \n"
    prompt += ', '.join(strategies) + ".\n\n"

    prompt += "To ensure balanced use of strategies, here is the current usage count of each strategy:\n"
    for strategy, count in st_num.items():
        prompt += f"- {strategy}: {count} times used.\n"

    prompt += "When introducing coping mechanisms or steps for the patient, select from the predefined actionable strategies below: \n"
    prompt += '\n'.join(predefined_strategies) + "\n\n"

    prompt += "Ensure the dialogue meets the following requirements:\n"
    prompt += "1. Gradually explore the patient’s personality, addiction history, challenges, and triggers through multiple open-ended questions.\n"
    prompt += "2. Use multiple strategies from the above lists throughout the conversation. Avoid defaulting to the same few strategies and instead adapt them to the patient's needs.\n"
    prompt += "3. For each strategy used, include an explanation of why it is chosen and how it connects to the patient’s experiences or triggers.\n"
    prompt += "4. Include expressions of empathy and shared understanding. When the patient shares difficulties or emotions, the therapist should validate these feelings and, where appropriate, share a brief example of a similar experience from another patient (without breaching confidentiality) to illustrate understanding and hope.\n"
    prompt += "5. Engage in iterative dialogue for each solution, where the therapist introduces a strategy, seeks the patient’s feedback, adjusts based on their response, and explores challenges or barriers before finalizing the approach.\n"
    prompt += "6. Maintain a collaborative and patient-centered approach, where solutions emerge naturally through dialogue rather than being imposed by the therapist.\n"
    prompt += "7. Ensure the conversation spans at least **50 dialogue turns** (25 from the therapist and 25 from the patient), reflecting the depth and duration of a real therapeutic session.\n"
    prompt += "8. Use natural transitions to progress from one topic to another, ensuring the conversation feels organic and unhurried.\n\n"
    prompt += "9. The conversation should begin with the patient's first utterance.\n"
    prompt += "Here is an example of a layered, empathetic dialogue:\n\n"

    prompt += "**Patient:** Hi… um, thanks for seeing me today. I wasn’t sure what to expect.\n"
    prompt += "**Therapist:** Hi Mark, I really appreciate you coming in. Starting this process can feel overwhelming, but I’m here to support you. What’s been on your mind lately?\n"
    prompt += "**Patient:** I’ve been feeling really stuck. I know I want to quit smoking, but every time I try, I just feel like I’m failing all over again.\n"
    prompt += "**Therapist:** I hear you, Mark. Quitting smoking is one of the hardest challenges anyone can take on, and it’s completely natural to feel this way. I’ve worked with others who’ve felt the same—they described it as climbing a mountain that feels too steep. But I’ve also seen them reach the top, step by step. Can we talk about what makes the climb feel steep for you right now?\n"
    prompt += "**Patient:** It’s the cravings. They just hit me out of nowhere, and I don’t know how to handle them.\n"
    prompt += "**Therapist:** Cravings can feel like a storm, can’t they? I worked with someone once who described their cravings as waves that kept crashing over them. Together, we found ways for them to ride out those waves, like focusing on a small activity or changing their environment. Could we explore some strategies that might help you ride out your cravings too?\n"
    prompt += "**Patient:** Sure, I guess.\n"
    prompt += "**Therapist:** Great. Let’s start with understanding when these cravings hit hardest. For example, is it during specific times of day or situations?\n\n"

    prompt += "The conversation should continue to explore:\n"
    prompt += "- The patient’s motivations, barriers, and triggers in detail.\n"
    prompt += "- Strategies and coping mechanisms tailored to their unique experiences, ensuring diversity in approaches.\n"
    prompt += "- Empathetic reflections from the therapist that validate the patient’s feelings and provide relatable examples to instill hope.\n"
    prompt += "- Iterative problem-solving where the therapist introduces, discusses, and adjusts strategies collaboratively.\n"
    prompt += "- A gradual, layered exploration of the patient’s challenges, ensuring at least **50 dialogue turns** to reflect the depth of a real therapeutic session.\n\n"
    prompt += "The patient is not very easily persuaded — they often reject treatment suggestions by saying things like “I’ve tried that, it didn’t work.” Your task is to simulate a realistic therapy conversation, where you validate their experience and gently guide them toward alternative strategies without being forceful(patient may refuse to do one or more times, you need to change more ways). If therapy lead patient to do some practice you need also generate the details."

    prompt += "The goal is to create a natural, empathetic, and multi-layered dialogue that feels authentic and provides actionable, diverse therapeutic strategies. Ensure the length and depth align with the standards of a comprehensive therapy session."
    prompt += "At the end of the conversation, return the strategies used in the following format(must follow the following format like **Strategies:**):\n"
    prompt += "**Strategies:** Motivational Interviewing (MI), Cognitive Behavioral Therapy (CBT), Peer Support Programs, etc.\n"

    return prompt

st_num = {'Motivational Interviewing (MI)': 0,
    "Cognitive Behavioral Therapy (CBT)": 0,
    "Solution-Focused Brief Therapy (SFBT)": 0,
    "Peer Support Programs": 0,
    "Mindfulness-Based Interventions (MBIs)": 0,
    "Behavioral Activation (BA)": 0,
    "Relapse Prevention Strategies": 0,
    "Strength-Based Approach": 0,
    "Psychoeducation on Addiction and Recovery": 0,
    "Harm Reduction Framework": 0,
    "Family and Social Support Involvement": 0,
    "Self-Compassion Practices": 0,
    "Coping Skill Development": 0
}

# 读取文件路径参数
input_path = sys.argv[1]
author = os.path.splitext(os.path.basename(input_path))[0]

with open(input_path, 'r') as f:
    user_data = json.load(f)

user_analysis = user_data['analysis']


prompt = generate_prompt(user_analysis)

# 调用 API
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "user", "content": prompt}
    ],
    max_tokens=12000,
    temperature=0.1,
)

# 保存结果
conversation = response.choices[0].message.content
try:
    conversation1, conversation2 = conversation.split('**Strategies:** ')
except ValueError:
    conversation1 = conversation
    conversation2 = ""

# 统计策略
st_num = {}
if conversation2:
    strategies = [s.strip() for s in conversation2.split(',')]
    for s in strategies:
        if s in st_num:
            st_num[s] += 1
        else:
            st_num[s] = 1

os.makedirs("./conversations", exist_ok=True)
with open(f"./conversations/conversation_{author}.txt", 'w') as out1:
    out1.write(conversation1)

with open(f"./conversations/conversation_{author}_st.txt", 'w') as out2:
    out2.write(conversation2)

print(f"Processed: {author}")
