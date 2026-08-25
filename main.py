from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.vectorstores import Chroma

load_dotenv()

embedding_model=MistralAIEmbeddings(model="mistral-embed")

vectorstore=Chroma(
    persist_directory= "chroma_db",
    embedding_function=embedding_model
)

retriever=vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4,
                     "fetch_k":10,
                     "lambda_mult": 0.25}
    )

llm=ChatMistralAI(model="mistral-small-2506")

#prompt template
prompt=ChatPromptTemplate.from_messages(
    [
        ("system",""" 
                    you are a helpful AI assistant.
                    use only the provided context to answer the question.
                    
                    if the answer is not present in the context,
                    say :"Icould not find the answer in the documents."
                    """),
        ("human",""" 
                context:
                {context}
                
                Question:
                {question}
                """)
    ]
)


print("RAG system created")

print("press 0 to exit ")
chat_history = []
while True :
    query=input("you :")
    if query =="0":
        break
    docs =retriever.invoke(query)

    context="\n\n".join(
        [doc.page_content for doc in docs]
        )


    final_prompt=prompt.invoke(
        {
            "context":context,
            "question": query
        }
    )


    response=llm.invoke(final_prompt)

    print(f"\n AI:{response.content}")

    chat_history.append(("human", query))
    chat_history.append(("AI", response.content))