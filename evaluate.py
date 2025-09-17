import json
import argparse

from prompt import evaluate_instruction
from utils import calculate_f1_score, cover_exact_match, exact_match, call_vllm_model


def evaluate_func(args):
    input_file_path = args.input_file_path
    output_file_path = args.output_file_path
    result_list = []
    precision_list = []
    recall_list = []
    f1_score_list = []
    cover_exact_match_list = []
    exact_match_list = []
    semantic_accuracy_list = []

    with open(input_file_path, 'r', encoding='utf-8') as f:
        data_list = json.load(f)
    print(f"Input file path: {input_file_path}")
    print(f"Total number of data: {len(data_list)}")
    for data in data_list:
        if "answer" not in data or "prediction" not in data or "question" not in data:
            continue
        answer_list = data["answer"]
        prediction = data["prediction"]
        question = data["question"]

        assert len(answer_list) > 0, "Error: answer_list is empty."
        precision, recall, f1_score = calculate_f1_score(prediction, answer_list)
        precision_list.append(precision)
        recall_list.append(recall)
        f1_score_list.append(f1_score)
        cover_exact_match_score = cover_exact_match(prediction, answer_list)
        cover_exact_match_list.append(cover_exact_match_score)
        exact_match_score = exact_match(prediction, answer_list)
        exact_match_list.append(exact_match_score)

        response_text = "No"
        for answer in answer_list:
            input_str = evaluate_instruction.format(question, prediction, answer)
            messages = [{"role": "user", "content": input_str}]
            if "yes" in response_text.lower():
                break
        semantic_accuracy_score = 1 if "yes" in response_text.lower() else 0
        semantic_accuracy_list.append(semantic_accuracy_score)

        # data["precision"] = precision
        # data["recall"] = recall
        data["f1_score"] = f1_score
        data["cover_exact_match"] = cover_exact_match_score
        data["exact_match"] = exact_match_score
        data["semantic_accuracy"] = semantic_accuracy_score
        result_list.append(data)
    if output_file_path:
        with open(output_file_path, 'w', encoding='utf-8') as f:
            json.dump(result_list, f, ensure_ascii=False, indent=2)
    if len(f1_score_list) == len(cover_exact_match_list) and len(cover_exact_match_list) == len(exact_match_list) and len(exact_match_list) == len(semantic_accuracy_list):
        print(f"Length of scores list: {len(f1_score_list)}")
        print(f"F1 Score: {sum(f1_score_list) / len(data_list) * 100 :.2f}")
        print(f"Cover Exact Match: {sum(cover_exact_match_list) / len(data_list) * 100 :.2f}")
        print(f"Exact Match: {sum(exact_match_list) / len(data_list) * 100 :.2f}")
        print(f"Semantic Accuracy: {sum(semantic_accuracy_list) / len(data_list) * 100 :.2f}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_file_path', type=str, required=True, help="The path of input file.")
    parser.add_argument('--output_file_path', type=str, help="The path of output file.")
    args = parser.parse_args()
    evaluate_func(args)
