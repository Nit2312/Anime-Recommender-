from langchain_groq import ChatGroq
from src.prompt_template import get_anime_prompt
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

class AnimeRecommender:
    def __init__(self, retriever, api_key: str, model_name: str):
        self.llm = ChatGroq(api_key=api_key, model=model_name, temperature=0)
        self.prompt = get_anime_prompt()
        self.retriever = retriever

        # 1. Define the RAG Chain using LCEL
        self.rag_chain = (
            {"context": self.retriever, "question": RunnablePassthrough()}
            # 1.2. Pass the prepared dictionary to the prompt template
            | self.prompt
            # 1.3. Pass the resulting prompt (with context/query) to the LLM
            | self.llm
            # 1.4. Parse the LLM's output to a simple string
            | StrOutputParser()
        )

        # 2. Define a retrieval chain for source documents (optional, for the complete output structure)
        # This will run the query through the retriever to get the documents
        self.context_retriever_chain = (
             RunnablePassthrough()
             | self.retriever
        )

    def get_recommendation(self, query: str) -> str:
        try:
            # Use the RAG chain to generate a response
            return self.rag_chain.invoke(query)
        except Exception as e:
            raise Exception(f"Error generating recommendation: {str(e)}")