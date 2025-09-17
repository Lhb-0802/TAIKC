import json
import re

from prompt import sub_qa_instruction, sub_qa_system_prompt, decompose_system_prompt, \
    summarize_instruction, summarize_system_prompt, qa_system_prompt, qa_instruction, confident_qa_instruction, direct_qa_instruction, \
    decompose_instruction_for_training

trigger_word_list = ["found", "mention", "provide", "contain", "have", "include", "give", "show", "state", "tell", "specified", "exist", "available", "present", "listed", "indicated", "reported", "disclosed", "revealed", "shown", "mentioned", "provided", "included", "given", "stated", "told"]

# Implement the function according to your own requirements.
def retrieval_and_rerank(question):
    """
        :param question:
        :return:
        """
    return ["This is an example.", "This is an example.", "This is an example.", "This is an example.", "This is an example."]

# Implement the function according to your own requirements.
# It is recommended to use the vLLM framework for deployment.
def call_model(messages):
    """
    :param messages:
    :return:
    """
    return "This is an example."

# check if the trigger word is in the text
def detect_trigger_word(text):
    for trigger_word in trigger_word_list:
        if "not" in text.lower() and trigger_word in text.lower():
            return True
    return False

def get_answer(data, query_key):
    for key, value in data.items():
        if key == query_key:
            return value.get("answer", "")
        if "children" in value:
            result = get_answer(value["children"], query_key)
            if result:
                return result
    return ""

def direct_question_answer(question):
    input_str = direct_qa_instruction.format(question)
    messages = [{"role": "user", "content": input_str}]
    response_text = call_model(messages)
    return response_text

# Sort the fields in the order: question, answer, children
def reorder_fields(data):
    if isinstance(data, dict):
        sorted_data = {}
        if 'answer' in data:
            if 'question' in data:
                sorted_data['question'] = data['question']
                sorted_data['answer'] = data['answer']
        if 'children' in data:
            sorted_data['children'] = {k: reorder_fields(v) for k, v in data['children'].items()}
        return sorted_data
    return data

def process_data(data, finished_data):
    for key, value in data.items():
        iteration = 0
        question = value["question"]

        # replace the reference queries with the corresponding answers
        matches = re.findall(r'#query(\d+)', question)
        if matches:
            for match in matches:
                reference_query = f"query{match}"
                reference_answer = get_answer(finished_data, reference_query)
                if reference_answer:
                    question = question.replace(f"#query{match}", reference_answer)
            value["question"] = question

        print(f"Question: {question}")
        # answer the question confidently
        input_str = confident_qa_instruction.format(question)
        messages = [{"role": "user", "content": input_str}]
        response_text = call_model(messages)
        iteration += 1
        print(f"Response: {response_text}")

        # answer the question based on the retrieved passages
        if response_text == "RAG_REQUIRED":
            retrieved_passages = retrieval_and_rerank(question)
            passages_str = ""
            for index, passage in enumerate(retrieved_passages):
                passages_str = passages_str + passage + '\n'
            input_str = sub_qa_instruction.format(passages_str, question)
            messages = [{"role": "system", "content": sub_qa_system_prompt},
                        {"role": "user", "content": input_str}]
            response_text = call_model(messages)
            iteration += 1
            print(f"Response: {response_text}")

        # answer the question directly if the trigger word is detected
        if detect_trigger_word(response_text):
            response_text, usage_token = direct_question_answer(question)
            iteration += 1

        # extract the answer from the response
        value["answer"] = response_text
        value["iteration"] = iteration

        if "children" in value:
            process_data(value["children"], finished_data)

def generate_func(user_query):
    print("="*50)
    print(f"Question:\n {user_query}")

    # Decompose the user query
    input_str = decompose_instruction_for_training.replace("{question}", user_query)
    messages = [{"role": "system", "content": decompose_system_prompt},
                {"role": "user", "content": input_str}]
    decomposed_user_query = call_model(messages)
    decomposed_user_query = decomposed_user_query.replace("```json", "").replace("```", "").strip()
    print("-"*25)
    print(f"Question Tree:\n {decomposed_user_query}")

    # Process the decomposed queries one by one
    print("-"*25)
    print("Sub-questions Question Answering:")
    tree_dict = json.loads(decomposed_user_query)
    process_data(tree_dict, tree_dict)

    # Summarize the processed tree
    summary = ""
    filtered_tree_dict = {k: reorder_fields(v) for k, v in tree_dict.items()}
    print("-"*25)
    print(f"Knowledge Tree:\n {filtered_tree_dict}")
    for key, value in filtered_tree_dict.items():
        input_str = summarize_instruction.format(str({key: value}))
        messages = [{"role": "system", "content": summarize_system_prompt},
                    {"role": "user", "content": input_str}]
        sub_summary = call_model(messages)
        summary += sub_summary + '\n'
    print("-"*25)
    print(f"Summary:\n {summary}")

    # Answer the user query based on the summarized tree
    input_str = qa_instruction.format(summary, user_query)
    messages = [{"role": "system", "content": qa_system_prompt},
                {"role": "user", "content": input_str}]
    response_text = call_model(messages)
    print("-"*25)
    print(f"Prediction: {response_text}")


if __name__ == "__main__":
    input_question = "Which film came out earlier, Watermark (Film) or Sofia'S Last Ambulance?"
    generate_func(input_question)

