from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
pg_vector = PGVector(
    embeddings=embeddings,
    collection_name="my_docs",
    connection="postgresql+psycopg://langchain:langchain@localhost:6024/langchain",
)


def setup_vector_store():
    file_path = "./data/laporan.pdf"
    loader = PyPDFLoader(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64)
    docs_from_pdf = loader.load_and_split(text_splitter=splitter)
    pg_vector.add_documents(documents=docs_from_pdf)

retriever = pg_vector.as_retriever(search_kwargs={"k": 3})

philo_template = """
Anda adalah asisten AI yang cerdas dan membantu. Jawab pertanyaan pengguna HANYA berdasarkan konteks yang diberikan.
Jika Anda tidak tahu jawabannya dari konteks yang ada, katakan saja 'Maaf, saya tidak menemukan informasi tersebut dalam data saya'.
Jangan mencoba mengarang jawaban.

CONTEXT:
{context}

QUESTION: 
{question}

YOUR ANSWER:"""

philo_prompt = ChatPromptTemplate.from_template(philo_template)

chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | philo_prompt
    | model
    | StrOutputParser()
)


def main():
    print("\nSelamat datang di sales virtual")
    print("Ketik 'keluar' untuk mengakhiri percakapan.")

    while True:
        user_question = input("\nAnda: ")
        if user_question.lower() == 'keluar':
            print("Terima kasih telah menggunakan chatbot ini. Sampai jumpa!")
            break

        if not user_question.strip():
            continue

        print("Chatbot sedang berpikir...")
        response = chain.invoke(user_question)
        print(f"\nChatbot: {response}")

# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    # setup_vector_store()
    main()

