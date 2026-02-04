import json
import os
import sys
from llama_index.core import (
    Document,
    VectorStoreIndex,
    Settings,
    StorageContext,
    load_index_from_storage,
    QueryBundle
)
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.core.response_synthesizers import get_response_synthesizer
from llama_index.llms.huggingface import HuggingFaceLLM
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

PERSIST_DIR = "./storage_cache"
DATA_FILE = r"C:\Users\pc\PycharmProjects\LlamindexMedical\ctg-studies (1).json"
RELEVANCE_THRESHOLD = 0.2

Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

Settings.llm = HuggingFaceLLM(
    model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    tokenizer_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    context_window=2048,
    max_new_tokens=512,
    generate_kwargs={"do_sample": False, "repetition_penalty": 1.1},
    device_map="auto",
)


def get_index_and_docs():
    documents = []
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            data = json.load(f)
            for trial in data:
                p = trial.get('protocolSection', {})
                ident = p.get('identificationModule', {})
                status = p.get('statusModule', {})
                desc = p.get('descriptionModule', {})

                text = (
                    f"Title: {ident.get('officialTitle', 'Untitled')}\n"
                    f"NCT ID: {ident.get('nctId', 'Unknown')}\n"
                    f"Status: {status.get('overallStatus', 'Unknown')}\n"
                    f"Summary: {desc.get('briefSummary', 'None')}"
                )
                documents.append(Document(text=text))
    except FileNotFoundError:
        print(f"Error: {DATA_FILE} not found.")
        sys.exit(1)

    if os.path.exists(PERSIST_DIR):
        print("Loading Index from cache...")
        storage_context = StorageContext.from_defaults(persist_dir=PERSIST_DIR)
        index = load_index_from_storage(storage_context)
    else:
        print("Building Index...")
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist(persist_dir=PERSIST_DIR)

    return index, documents


class SemanticRAGPipeline:
    def __init__(self):
        index, documents = get_index_and_docs()

        self.vector_retriever = index.as_retriever(similarity_top_k=5)
        self.bm25_retriever = BM25Retriever.from_defaults(nodes=documents, similarity_top_k=5)

        self.fusion_retriever = QueryFusionRetriever(
            [self.vector_retriever, self.bm25_retriever],
            similarity_top_k=5,
            num_queries=1,
            mode="reciprocal_rerank",
        )

        self.reranker = SentenceTransformerRerank(
            model="cross-encoder/ms-marco-TinyBERT-L-2-v2", top_n=3
        )

        self.synthesizer = get_response_synthesizer(response_mode="compact")

    def run(self, query_text):
        query_bundle = QueryBundle(query_text)

        greetings = ['hello', 'hi', 'hey', 'how are you', 'good morning', 'hola']
        if any(greet in query_text.lower().strip() for greet in greetings):
            return "Hello! I am your Clinical Research Assistant. Ask me about medical trials.", []

        retrieved_nodes = self.fusion_retriever.retrieve(query_bundle)

        scored_nodes = self.reranker.postprocess_nodes(retrieved_nodes, query_bundle)

        top_score = scored_nodes[0].score if scored_nodes else 0.0

        if top_score < RELEVANCE_THRESHOLD:
            return self.run_general_chat(query_text), []
        else:
            response = self.synthesizer.synthesize(query_text, nodes=scored_nodes)
            return response, scored_nodes

    def run_general_chat(self, query_text):
        prompt = (
            f"<|system|>\n"
            "You are a helpful assistant. Keep your answer short and polite.\n</s>\n"
            f"<|user|>\n{query_text}\n</s>\n"
            "<|assistant|>\n"
        )
        return Settings.llm.complete(prompt)


if __name__ == "__main__":
    pipeline = SemanticRAGPipeline()

    print("SYSTEM READY")

    while True:
        try:
            q = input("Question (q to quit): ")
            if q.lower() in ['q', 'exit']: break

            print("Thinking...", end="", flush=True)

            response, sources = pipeline.run(q)

            print(f"\rAnswer: {str(response).strip()}\n")

            if sources:
                print("Evidence Used:")
                for i, node in enumerate(sources, 1):
                    print(f" {i}. Score {node.score:.4f}: {node.text[:80].replace(chr(10), ' ')}...")
                print("\n")

        except Exception as e:
            print(f"\nError: {e}")