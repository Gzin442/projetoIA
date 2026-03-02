import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

INDEX_PATH = "faiss_index"
PDF_PATH = "Manual-CAE-2023.pdf"



embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)



if not os.path.exists(INDEX_PATH):

    print("📄 Carregando PDF...")
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()

    print(f"PDF carregado com {len(documents)} páginas")

    print("✂️ Dividindo texto em chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200
    )

    docs = text_splitter.split_documents(documents)

    print(f"Documento dividido em {len(docs)} chunks")

    print("🧠 Gerando embeddings...")
    vectorstore = FAISS.from_documents(docs, embeddings)

    vectorstore.save_local(INDEX_PATH)

    print("✅ Vectorstore criado e salvo com sucesso!")

else:
    print("📦 Carregando index existente...")
    vectorstore = FAISS.load_local(
        INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    print("✅ Index carregado com sucesso!")



print("\n🔎 Sistema de Busca Semântica pronto!")
print("Digite sua pergunta ou 'sair' para encerrar.\n")

while True:
    query = input("Pergunta: ")

    if query.lower() == "sair":
        print("Encerrando sistema...")
        break

    results = vectorstore.similarity_search_with_score(query, k=3)

    print("\n📚 Resultados encontrados:\n")

    for i, (doc, score) in enumerate(results):
        print(f"--- Resultado {i+1} ---")
        print(f"Score de similaridade: {score}")
        print(doc.page_content)
        print("\n")