from src import add_to_vector_db, process_documents, ask_question, load_vector_database, get_rag_chains

def main():
    chunks = process_documents("data/")
    add_to_vector_db(chunks)
    question = "What is the main purpose of the documents?"
    answer = ask_question(question)
    print(f"Question: {question}\nAnswer: {answer}")

if __name__ == "__main__":
    main()