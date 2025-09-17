import json
import re
import statistics
import string
from collections import Counter
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

import math
import requests
from openai import OpenAI

trigger_word_list = ["found", "mention", "provide", "contain", "have", "include", "give", "show", "state", "tell", "specified", "exist", "available", "present", "listed", "indicated", "reported", "disclosed", "revealed", "shown", "mentioned", "provided", "included", "given", "stated", "told"]

GPT_API_KEY = ""
GPT_URL = ""
GPT_MODEL = ''

# check if the trigger word is in the text
def detect_trigger_word(text):
    for trigger_word in trigger_word_list:
        if "not" in text.lower() and trigger_word in text.lower():
            return True
    return False

# analyze the lengths of the length list
def analyze_lengths(length_list):
    avg_length = statistics.mean(length_list)
    max_length = max(length_list)
    min_length = min(length_list)
    median_length = statistics.median(length_list)
    mode_length = statistics.mode(length_list)
    number_of_1 = length_list.count(1)

    print(f"Length Analysis:")
    print(f"Total: {len(length_list)}")
    print(f"Average: {avg_length}")
    print(f"Max: {max_length}")
    print(f"Min: {min_length}")
    print(f"Median: {median_length}")
    print(f"Mode: {mode_length}")
    print(f"Number of 1: {number_of_1}")


# count the elements in the list
def count_elements(lst):
    element_count = {}
    for element in lst:
        if element in element_count:
            element_count[element] += 1
        else:
            element_count[element] = 1
    element_count = dict(sorted(element_count.items(), key=lambda item: item[0]))
    print(f"Elements distribution: {element_count}")

    element_count = {}
    for element in lst:
        element_count[element] = element_count.get(element, 0) + 1
    total_elements = len(lst)
    element_distribution = {k: f"{(v / total_elements * 100):.2f}%" for k, v in sorted(element_count.items())}
    print(f"Elements distribution: {element_distribution}")


# call the model
def call_model(question_answer_url, messages, temperature=0.1):
    request_data = {
        "messages": messages,
        "temperature": temperature
    }
    headers = {"Content-Type": "application/json", 'Connection': 'close'}
    response = requests.post(question_answer_url, data=json.dumps(request_data), headers=headers)
    response_text = response.json()["response"]
    return response_text


def call_vllm_model(question_answer_url, messages, temperature=0.1):
    client = OpenAI(
        api_key="EMPTY",
        base_url=question_answer_url,
    )
    chat_response = client.chat.completions.create(
        model=" ",
        # model="Llama-3.1-8B",
        messages=messages,
        temperature=temperature,
    )
    return chat_response.choices[0].message.content


def get_response_gpt4(question_answer_url, messages, temperature=0.1, max_new_tokens=512, stop=None):
    tries = 0
    while tries < 10:
        tries += 1
        try:
            headers = {
                'Authorization': "Bearer {}".format(GPT_API_KEY),
            }
            messages = messages
            resp = requests.post(GPT_URL, json={
                "model": GPT_MODEL,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_new_tokens,
                "stop": stop,
            }, headers=headers, timeout=600)
            if resp.status_code != 200:
                raise Exception(resp.text)
            resp = resp.json()
            break
        except KeyboardInterrupt as e:
            raise e
        except Exception as e:
            if "maximum context length" in str(e):
                raise e
            elif "triggering" in str(e):
                return 'Trigger OpenAI\'s content management policy'
            print("Error Occurs: \"%s\"        Retry ..."%(str(e)))
    else:
        print("Max tries. Failed.")
        return "Max tries. Failed."
    try:
        return resp["choices"][0]["message"]["content"]
    except:
        return ''


def get_response_gpt4_prob(messages, temperature=0, max_new_tokens=32, stop=".", top_p=0):
    tries = 0
    while tries < 10:
        tries += 1
        try:
            headers = {
                'Authorization': f"Bearer {GPT_API_KEY}",
            }
            result = requests.post(GPT_URL, json={
                "model": GPT_MODEL,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_new_tokens,
                "logprobs": True,
                "top_logprobs": 3,
                "stop": stop,
            }, headers=headers, timeout=600)
            result = result.json()
            response_text = result["choices"][0]["message"]["content"]
            flag = False
            for data in result["choices"][0]["logprobs"]["content"]:
                if math.exp(data["logprob"]) < 0.2:
                    print(data["logprob"], math.exp(data["logprob"]))
                    flag = True
                    break
            # print(response_text, flag)
            return response_text, flag
        except Exception as e:
            print(e)
    return " ", True


# normalize the answer
def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)

    def white_space_fix(text):
        return ' '.join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))


# calculate the f1 score
def calculate_f1_score(prediction_str: str, golden_str_list: list):
    max_precision, max_recall, max_f1_score = 0, 0, 0
    for golden_str in golden_str_list:
        prediction_tokens = normalize_answer(prediction_str).split()
        ground_truth_tokens = normalize_answer(golden_str).split()
        common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
        num_same = sum(common.values())
        if num_same == 0:
            continue
        precision = 1.0 * num_same / len(prediction_tokens)
        recall = 1.0 * num_same / len(ground_truth_tokens)
        f1 = (2 * precision * recall) / (precision + recall)

        if f1 > max_f1_score:
            max_precision, max_recall, max_f1_score = precision, recall, f1

    return max_precision, max_recall, max_f1_score


# calculate the exact match score
def exact_match(prediction: str, ground_truth: list[str]):
    for gt in ground_truth:
        if normalize_answer(gt) == normalize_answer(prediction):
            return 1
    return 0


# calculate the cover exact match score, namely accuracy
def cover_exact_match(prediction: str, ground_truth: list[str]):
    for gt in ground_truth:
        if normalize_answer(gt) in normalize_answer(prediction):
            return 1
    return 0


# call the retrieval and rerank api based on the user query
def retrieval_and_rerank(retrieval_url, user_query):
    data = {"query": user_query}
    headers = {"Content-Type": "application/json", 'Connection': 'close'}
    response = requests.post(retrieval_url, data=json.dumps(data), headers=headers)
    sorted_passages = response.json()["sorted_passages"]
    return sorted_passages

def retriever_search(user_query):
    if isinstance(user_query, str):
        result = []
        sorted_passages = retrieval_and_rerank(" ", user_query)
        for passage in sorted_passages[:5]:
            result.append({"contents": str("Null\n" + passage)})
        return result
    elif isinstance(user_query, list):
        result_list = []
        for query in user_query:
            sorted_passages = retrieval_and_rerank(" ", query)
            result = []
            for passage in sorted_passages[:5]:
                result.append({"contents": str("Null\n" + passage)})
            result_list.append(result)
        return result_list
    else:
        raise ValueError("user_query should be a string or a list of strings.")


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

