"""
Level 2: Answer quality evaluation — calls real LLM, measures answer quality.
Metrics: keyword_coverage (expected keywords found in answer),
         llm_judge_score (GPT rates its own answer 1-5).
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import json
from agent import get_agent
from eval_dataset import EVAL_DATASET
from keywords import count_keyword_hits
from langchain_openai import ChatOpenAI
from config import settings


def judge_answer(llm: ChatOpenAI, question: str, answer: str) -> int:
    """Ask GPT to rate answer quality from 1 to 5, penalizing generic or hallucinated answers."""
    prompt = (
        f"Rate the following answer to the question on a scale of 1 to 5.\n\n"
        f"Scoring criteria:\n"
        f"1 = completely wrong, empty, or based on knowledge OUTSIDE the provided documents\n"
        f"2 = generic answer not referencing specific document content\n"
        f"3 = partially correct but missing key details from the documents\n"
        f"4 = mostly correct and references specific document content\n"
        f"5 = correct, complete, and cites specific details (names, numbers, architecture details) from the documents\n\n"
        f"IMPORTANT RULES:\n"
        f"- If the answer says 'typically', 'generally', 'commonly' without citing specifics — score maximum 2\n"
        f"- If the answer does not reference specific names, models, or facts from documents — score maximum 2\n"
        f"- If the answer mixes up content between documents (e.g. attributes SONICS dataset to Symbotunes) — score maximum 2\n"
        f"- If the answer admits it could not find information — score 1\n"
        f"- Reserve score 5 ONLY for answers that are complete AND cite specific details "
        f"(names, numbers, architecture details) from the documents\n"
        f"- A correct but incomplete answer is maximum 4\n\n"
        f"Question: {question}\n"
        f"Answer: {answer}\n\n"
        f"Respond with a single integer between 1 and 5."
    )
    response = llm.invoke(prompt)
    try:
        return int(response.content.strip())
    except ValueError:
        return 0

def evaluate_answers() -> dict:
    agent = get_agent()
    llm = ChatOpenAI(
        api_key=settings.OPENAI_API_KEY,
        model="gpt-4o-mini",
        temperature=0
    )
    results = []

    for entry in EVAL_DATASET:
        question = entry["question"]
        expected_keywords = entry["expected_keywords"]

        # Get agent answer
        response = agent.invoke({"messages": [("human", question)]})
        answer = response["messages"][-1].content

        # Keyword coverage
        keyword_hits = count_keyword_hits(expected_keywords, answer)
        keyword_coverage = keyword_hits / len(expected_keywords)

        # LLM-as-judge score
        judge_score = judge_answer(llm, question, answer)

        result = {
            "question": question,
            "answer_preview": answer,
            "keyword_coverage": round(keyword_coverage, 2),
            "llm_judge_score": judge_score,
        }
        results.append(result)
        print(f"Q: {question[:60]}...")
        print(f"   keyword_coverage={keyword_coverage:.2f} | judge_score={judge_score}/5")

    # Aggregate metrics
    avg_keyword_coverage = sum(r["keyword_coverage"] for r in results) / len(results)
    avg_judge_score = sum(r["llm_judge_score"] for r in results) / len(results)

    summary = {
        "num_questions": len(EVAL_DATASET),
        "avg_keyword_coverage": round(avg_keyword_coverage, 2),
        "avg_llm_judge_score": round(avg_judge_score, 2),
        "details": results,
    }

    # Save results to file
    output_path = os.path.join(os.path.dirname(__file__), "answer_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n--- Answer Evaluation Summary ---")
    print(f"Avg keyword coverage  : {avg_keyword_coverage:.2f}")
    print(f"Avg LLM judge score   : {avg_judge_score:.2f} / 5")
    print(f"Results saved to      : {output_path}")

    return summary

if __name__ == "__main__":
    evaluate_answers()