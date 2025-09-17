decompose_system_prompt = "You are an AI assistant adept at dissecting intricate queries into a series of straightforward, logically interlinked questions, and adeptly representing each of these as discrete objects within a JSON structure."
decompose_instruction = """Decompose the following complex question into smaller, logically connected queries. 

Rules:
1. If a query depends on the answer of another query, please use the format "#queryX" to indicate the reference, where the number corresponds to the referenced query's ID.
2. When decomposing a multi-hop question, only generate essential factual sub-questions needed to answer the main query, and avoid any comparison, intersection, or synthesis questions.

Examples:
{examples}

Decompose the following question without any additional explanation or words.
{question}
"""
# decompose_instruction_for_training = """Decompose the following complex question into smaller, logically connected queries.
#
# Rules:
# 1. If a query depends on the answer of another query, please use the format "#queryX" to indicate the reference, where the number corresponds to the referenced query's ID.
# 2. When decomposing a multi-hop question, only generate essential factual sub-questions needed to answer the main query, and avoid any comparison, intersection, or synthesis questions.
#
# Decompose the following question without any additional explanation or words.
# {question}
# """
decompose_instruction_for_training = """Decompose the following complex question into smaller, logically connected queries. Each query should be represented as a separate object in a JSON format. For questions that require further follow-up (e.g., sub-queries about the results), nest those queries under the parent query.

Rules:
1. Each question should be split into logical, simpler questions.
2. Use "query1," "query2," etc., for the main and sub-queries.
3. If a sub-query depends on the answer to a previous query, use a reference in the form of "#queryX" (e.g., "What is the birth year of #query1?") to indicate the dependency. The number should correspond to the query being referenced.
4. When decomposing a multi-hop question, only generate essential factual sub-questions needed to answer the main query, and avoid any comparison, intersection, or synthesis questions.

Decompose the following question without any additional explanation or words.
{question}
"""
direct_qa_instruction = """Next, I will provide a question. Please output only the exact answer to the question directly, without adding any additional explanations, guiding phrases, or background information.

Here is the question you need to handle:
{}

Please provide the answer directly and do not output any other words:
"""
confident_qa_instruction = """Next, I will provide a question. Please output only the exact answer to the question directly, without adding any additional explanations, guiding phrases, or background information.

If you are uncertain about the answer or unable to provide an exact answer directly, please respond with "RAG_REQUIRED" so that I can proceed with further information retrieval (RAG).

If there is any uncertainty about the correctness of your answer, even slightly, you must respond with "RAG_REQUIRED." Only provide an answer if you are absolutely certain it is correct.

Here is the question you need to handle:
{}

Please provide the answer directly and do not output any other words:
"""
less_confident_qa_instruction = """Next, I will provide a question. Please output only the exact answer to the question directly, without adding any additional explanations, guiding phrases, or background information.

If you are uncertain about the answer or unable to provide an exact answer directly, please respond with "RAG_REQUIRED" so that I can proceed with further information retrieval (RAG).

Here is the question you need to handle:
{}

Please provide the answer directly and do not output any other words:
"""
special_qa_system_prompt = "You are a helpful AI assistant."
special_qa_instruction = """You will receive a question and several documents.
The following are given documents:
{}

Question:
{}

If you cannot infer the answer to the question from the document, please respond with "Not found."
Please provide the answer directly and do not output any other words:
"""
sub_qa_system_prompt = """You are a helpful AI assistant."""
sub_qa_instruction = """You will receive a question and several documents.
The following are given documents:
{}

Question:
{}

Please provide the answer directly and do not output any other words:
"""
qa_system_prompt = """You are a helpful AI assistant."""
qa_instruction = """You will receive a question and several documents.
The following are given documents:
{}

Question:
{}

Please provide the answer directly and do not output any other words:
"""
summarize_system_prompt = "You are an AI model that summarizes the given text."
summarize_instruction = """Summarize the information provided in the json text, which consists of several query-and-answer pairs. Please do not omit any information in the question-and-answer pairs.

Summarize the following query-and-answer pairs into a sentence:
{}

Output your summary below:
"""
evaluate_instruction = """In the following task, you are given a Question, a model Prediction for the Question, and a Ground-truth Answer to the Question. You should decide whether the model Prediction implies the Ground-truth Answer. 

Question
{}

Prediction
{}

Ground-truth Answer
{}

Does the Prediction imply the Ground-truth Answer? Output Yes or No and do not output any other words:
"""
