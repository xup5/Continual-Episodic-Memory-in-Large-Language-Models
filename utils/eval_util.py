from lm_eval.models.huggingface import HFLM
import lm_eval
from lm_eval.tasks import TaskManager
import time
from datasets import load_dataset
import torch


def wiki_ppl(model, tokenizer):
    lm_obj = HFLM(pretrained=model, tokenizer=tokenizer, max_length=8000)
    task_manager = TaskManager()

    results = lm_eval.simple_evaluate(
        model=lm_obj,
        tasks=["wikitext"],
        num_fewshot=0,
        task_manager=task_manager,
        log_samples=True,
        model_args={},
        apply_chat_template=False,
        batch_size=1,
    )

    return results['results']['wikitext']['word_perplexity,none']


def format_prompt(example, subject):
        question = example['question']
        choices = [example['choices'][i] for i in range(4)]
        formatted_query = f"""<|start_header_id|>system<|end_header_id|>
    The following are multiple choice questions (with answers) about {subject}. Only respond with the letter of the correct answer.
    <|start_header_id|>user<|end_header_id|>Question: {question}

    Choose the correct answer from the following options:
    A) {choices[0]}
    B) {choices[1]}
    C) {choices[2]}
    D) {choices[3]}"""
        formatted_query_answer = f"""<|start_header_id|>system<|end_header_id|>
    The following are multiple choice questions (with answers) about {subject}. Only respond with the letter of the correct answer.
    <|start_header_id|>user<|end_header_id|>Question: {question}

    Choose the correct answer from the following options:
    A) {choices[0]}
    B) {choices[1]}
    C) {choices[2]}
    D) {choices[3]}
    <|eot_id|><|start_header_id|>assistant<|end_header_id|>

    The answer is"""
        return formatted_query, formatted_query_answer


def mmlu_eval(model, tokenizer, evaluation_function):
        subjects = ["abstract_algebra", "anatomy", "astronomy", "business_ethics"]
        results = {}

        for subject in subjects:
            while True:
                try:
                    dataset = load_dataset("cais/mmlu", subject, split="test")
                    break
                except Exception as e:
                    print(f"Error in MMLU evaluation: {e}")
                    time.sleep(10)
            correct_count = 0
            total_count = len(dataset)

            for example in dataset:
                if evaluation_function(example, subject, model, tokenizer):
                    correct_count += 1

            accuracy = correct_count / total_count
            results[subject] = accuracy

        return results


def MMLU_Full_evaluate_function(example, subject, model, tokenizer):
        # The first try is for autoregressive model (llama, using model.generate).
        # Masked diffusion models cannot use model.generate because it is not supported,
        # so the except branch uses inference.py instead.
        try:
            formated_query, formated_query_answer = format_prompt(example, subject)

            tokenized_query_answer = tokenizer(formated_query_answer, return_tensors="pt").to("cuda")

            gen_kwargs = {"max_new_tokens": 10, "temperature": 0.0, "do_sample": False, "pad_token_id": tokenizer.eos_token_id}
            with torch.no_grad():
                outputs = model.generate(
                    **gen_kwargs,
                    **tokenized_query_answer,
                )

            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=False)
            predicted_answer = generated_text.split("The answer is")[-1][:3]

            for letter in ['A', 'B', 'C', 'D']:
                if letter in predicted_answer[:2]:
                    predicted_idx = ord(letter) - ord('A')
                    break
            else:
                return False

            correct_idx = example['answer']
            return predicted_idx == correct_idx
        except Exception:
            from inference import generate
            formated_query, formated_query_answer = format_prompt(example, subject)
            tokenized_query_answer = tokenizer(formated_query_answer, return_tensors="pt").to("cuda")
            input_ids = tokenized_query_answer['input_ids']
            out = generate(model, input_ids, steps=10, gen_length=10, block_length=10, temperature=0., cfg_scale=0., remasking='low_confidence')
            generated_text = tokenizer.decode(out[0, input_ids.shape[1]:], skip_special_tokens=False)
            predicted_answer = generated_text.split("The answer is")[-1][:3]

            for letter in ['A', 'B', 'C', 'D']:
                if letter in predicted_answer[:2]:
                    predicted_idx = ord(letter) - ord('A')
                    break
            else:
                return False

            correct_idx = example['answer']
            return predicted_idx == correct_idx


def MMLU_Full_evaluation(model, tokenizer, step=0):
    results = mmlu_eval(model, tokenizer, MMLU_Full_evaluate_function)
    results['step'] = step
    return [results]
