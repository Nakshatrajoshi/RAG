"""
Simple RAG Evaluation - No Dependencies!
Just test your RAG and save results
"""

import json
import sys
sys.path.insert(0, 'notebook')

from main import RAGPipelineWithGroq

def evaluate_project():
    """Test your RAG on sample questions"""
    
    print("\n" + "="*60)
    print("🚀 EVALUATING PROJECT 1 RAG SYSTEM")
    print("="*60 + "\n")
    
    # Initialize RAG
    print("Loading RAG Pipeline...")
    try:
        rag = RAGPipelineWithGroq()
        rag.build_pipeline("data/sample.txt")
        print("✅ RAG loaded successfully\n")
    except Exception as e:
        print(f"❌ Error loading RAG: {e}")
        return
    
    # Test questions
    test_questions = [
        "What is the main topic of this document?",
        "Can you provide a summary?",
        "What are the key concepts discussed?",
        "Explain the main idea",
        "What did you learn from this?"
    ]
    
    # Run tests
    print("="*60)
    print("TESTING RAG ON 5 QUESTIONS")
    print("="*60 + "\n")
    
    results = {
        "project": "Project 1 - Groq RAG",
        "total_questions": len(test_questions),
        "test_results": []
    }
    
    for i, question in enumerate(test_questions, 1):
        print(f"Question {i}: {question}")
        print("-" * 60)
        
        try:
            result = rag.answer(question)
            answer = result.get("answer", "No answer generated")
            
            # Store result
            results["test_results"].append({
                "question_number": i,
                "question": question,
                "answer": answer,
                "status": "success"
            })
            
            # Print answer (first 200 chars)
            print(f"Answer: {answer[:200]}...\n")
            
        except Exception as e:
            print(f"❌ Error: {str(e)}\n")
            results["test_results"].append({
                "question_number": i,
                "question": question,
                "status": "error",
                "error": str(e)
            })
    
    # Summary
    successful = len([r for r in results["test_results"] if r["status"] == "success"])
    
    print("\n" + "="*60)
    print("📊 EVALUATION SUMMARY")
    print("="*60)
    print(f"Total Questions Tested: {len(test_questions)}")
    print(f"Successful Answers: {successful}/{len(test_questions)}")
    print(f"Success Rate: {(successful/len(test_questions))*100:.1f}%")
    print("="*60 + "\n")
    
    # Save results
    with open("evaluation-results.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print("✅ Results saved to: evaluation-results.json")
    print("✅ Ready for GitHub push!\n")
    
    return results

if __name__ == "__main__":
    evaluate_project()