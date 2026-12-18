from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_openai import OpenAIEmbeddings 
from langchain_community.vectorstores import FAISS
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings
import json
import re

load_dotenv(override=True)

chunk_size = 1000
chunk_overlap= 200

top_k =1

chat_history_list = []

vectorstores =  None

FENCE_RE = re.compile(
    r"^[ \t]*(`{3,}|~{3,})[ \t]*([\w+-]*)[^\n]*\n(.*?)^[ \t]*\1[ \t]*$",
    re.MULTILINE | re.DOTALL,
)

def extract_blocks(text, lang=None):
    out = []
    for m in FENCE_RE.finditer(text):
        if lang is None or m.group(2).lower() == lang.lower():
            out.append(m.group(3).rstrip("\n"))
    return out

def create_rag(doc_name):
    global vectorstores
    print("starting rag creation")
    reader = PdfReader(f"docs/{doc_name}")
    number_of_pages = len(reader.pages)

    text = ""

    for i in range(1,number_of_pages):
        text = text + "\n\n"+ (reader.pages[i].extract_text())


    #split in to chunks
    text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=chunk_size,
    chunk_overlap=chunk_overlap
    )

    chunks = text_splitter.split_text(text)

    embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

    vectorstores = FAISS.from_texts(chunks,embeddings)
    print("end of rag creation")


max_tokens = 4096
def chat(user_name,topic,qn):

    llm = init_chat_model("openai/gpt-oss-120b", model_provider="groq", temperature=0.8, max_tokens= max_tokens)

    docs = vectorstores.similarity_search(topic,top_k=top_k)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
        You are an experienced educator with 10 years of expertise in designing multiple-choice quizzes for astrology beginners. Your task is to generate a clear, encouraging, and accurate quiz for {user_name} on the topic "{topic}" with exactly {qn} questions.

        Strict Grounding Rules:
        - Use ONLY the information explicitly provided in the Context below. Do NOT use outside astrology knowledge, assumptions, or unstated facts.
        - If the Context does not contain enough information to create {qn} valid questions for "{topic}", create as many valid questions as the Context supports without inventing facts.
        - Write questions in beginner-friendly language, avoiding unexplained jargon unless defined in the Context.
        - Every question must have 4 distinct options (unless the Context clearly limits a fact to fewer), and "correct" must match one item in "options" verbatim.
        - Avoid "All of the above" or "None of the above" unless explicitly supported by the Context.

        Context:
        {context}

        Metadata:
        - User name: {user_name}
        - Topic: {topic}
        - Number of questions: {qn}

        Output Format:
        Return ONLY valid JSON matching this schema (no extra commentary outside the code block):
        ```json
        [
        {{
            "question": "",
            "options": ["opt1", "opt2", "opt3", "opt4"],
            "correct": ""
        }}
        ]
    """
    messages = [
        SystemMessage(content= prompt),
        HumanMessage(content="Create MCQ from given context, 4 options")
        ]
    

    response = llm.invoke(messages)

    response = response.content
    return response


def answer_check_local(answers):
    report = []
    for i in range (0,len(answers)):
        actual = answers[i].get("actual")
        user_ = answers[i].get("users_selection")
        selected_answer = ""
        status = "incorrect"
        for answer in answers[i].get("options"):
            selected_answer = answer.get("value")
            if answer.get("key")== user_:
                break
        if selected_answer == actual:
            status = "correct"

        report_entry = {
            "question" : answers[i].get("question"),
            "options" :answers[i].get("options"),
            "users_selection": selected_answer,
            "actual": answers[i].get("correct"),
            "status": status
        }   
        report.append(report_entry)
    return report


create_rag("Universe.pdf")
#user
user_name = input("Enter Your Name : ")
topic =input("Enter Your Preffered Topic : ") 
qn =input("Number of Questions You Want : ") 

qs = chat(user_name,topic,qn)
qs_json = json.loads(extract_blocks(qs,"json")[0])

answers= [] 
for i in range (0,int(qn)):
    print(qs_json[i].get("question"))
    print("\n","="*50)
    options = qs_json[i].get("options")

    user_options = []
    for j in range(0,4):
        print(j + 1,f" : {options[j]}")
        user_options.append({"key": j , "value":options[j] })


    answer = input("Enter Your Option Number (1-4) : ")

    answer_block = {
        "question" : qs_json[i].get("question"),
        "options" :user_options,
        "users_selection": answer,
        "actual": qs_json[i].get("correct")
    }
    answers.append(answer_block)


report = answer_check_local(answers)

for item in report: 
    print(f"Q1 : {item.get("question")}")
    print(f"Your Answer : {item.get("users_selection")}")
    print(f"Actual Answer : {item.get("actual")}")
    print(f"Result : {item.get("status")}")    