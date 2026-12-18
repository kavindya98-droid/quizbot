from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import os
import json
load_dotenv()

import re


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

    
llm = init_chat_model("openai/gpt-oss-120b", model_provider="groq", temperature=0, max_tokens= 1024)
response = llm.invoke("what is mach 14, give your reasoing as well, give your output in json format as key values, answer, reason use those 2 keys")

# resp = response.content
# rsp_json = extract_blocks(resp,"json")
# rsp_json = json.loads(rsp_json[0])

# print("answer", rsp_json.get("answer"))
# print("reason",rsp_json.get("reason"))


def write_file(path, text):
    with open(path, "w",encoding="utf-8") as f:  # w and a | w as a new file.   | a add to exsisting 
        f.write(text)

path = "output"

if not os.path.exists(path):
    os.makedirs(path)
# write_file("output/hello.md", resp)


llm = init_chat_model("openai/gpt-oss-120b", model_provider="groq", temperature=0)
response = llm.invoke("design a html css webpage for a student report card, use inline css, give the code inside ```html ``` format, also give me the same in markdown format in a seprate blocl ```markdown ``` and give me another block of markdown give a markings, this shuld also be in ```markdown ``` block ")
resp = response.content

resp_html = extract_blocks(resp,"html")[0]
write_file(f"{path}/index.html",resp_html)

resp_html = extract_blocks(resp,"markdown")[0]
write_file(f"{path}/index.md",resp_html)

resp_html = extract_blocks(resp,"markdown")[1]
write_file(f"{path}/index2.md",resp_html)