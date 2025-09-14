import requests
import json
import os
import time
import rospy
from openai import OpenAI  # tqf_add
from mistralai import Mistral

from dummy_vlm.vla.logger import log_llm_info, log_llm_warn

log_info = log_llm_info
log_warn = log_llm_warn

doubao_api_key = "82576321-33d6-4b3d-bd90-2d9166795fc0"   # my_key
class QueryVLM:
    def __init__(self, model_name):
        self.model_name = model_name

    def query_gemini(self, query):
        api_key="Your API Key: DO NOT USE"
        url = f'https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash-latest:generateContent?key={api_key}'
        headers = {
            'Content-Type': 'application/json'
        }
        data = {
            "contents": [
                {
                    "parts": [
                        {
                            "text": query
                        }
                    ]
                },
            ],
        }
        response = requests.post(url, headers=headers, data=json.dumps(data))
        if response.status_code == 200:
            result = response.json()
            return result['candidates'][0]['content']['parts'][0]['text']
        else:
            log_warn(f"Error: {response.status_code} - {response.text}")
            return None

    def query_chatgpt(self, query):
        api_key = "your_chatgpt_api_key"
        url = f'https://api.openai.com/v1/chat/completions'
        headers = {
            'Content-Type': 'application/json',
            'Authorization': f'Bearer {api_key}',
        }
        data = {
            "model": "gpt-4",
            "messages": [{"role": "user", "content": query}],
            "temperature": 0.7
        }
        response = requests.post(url, headers=headers, data=json.dumps(data))
        if response.status_code == 200:
            result = response.json()
            return result['choices'][0]['message']['content']
        else:
            log_warn(f"Error: {response.status_code} - {response.text}")
            return None

    def query_mistral(self, query):
        time.sleep(2)
        api_key="Your API Key: USE THIS"
        model = "mistral-large-latest"

        client = Mistral(api_key=api_key)

        chat_response = client.chat.complete(
            model= model,
            messages = [
                {
                    "role": "user",
                    "content": query,
                },
            ]
        )
        log_info(chat_response.choices[0].message.content)
        return chat_response.choices[0].message.content


    def query_doubao(self, query):
        time.sleep(1)
        client = OpenAI(
            base_url="https://ark.cn-beijing.volces.com/api/v3",   # 此为默认路径，您可根据业务所在地域进行配置
            api_key=doubao_api_key,       
        )
        tries = 3
        while tries > 0:
            try:
                chat_response = client.chat.completions.create(
                    model = "doubao-1-5-pro-32k-250115",   # 模型选择：在这里指定模型名称
                    messages = [
                        {
                            "role": "user",
                            "content": query,  # 我们案例的提示词
                        }
                    ]
                )
                tries = 0
                # log_info(f"model output", {chat_response})
            except Exception as e:
                log_warn("Retrying")
                tries -= 1
                time.sleep(2)

        response = chat_response.choices[0].message.content 
        return response
    
    def query(self, query):
        
        if self.model_name == "gemini":
            return self.query_gemini(query)
        elif self.model_name == "chatgpt":
            return self.query_chatgpt(query)
        elif self.model_name == "mistral":
            return self.query_mistral(query)
        elif self.model_name == "doubao":
            return self.query_doubao(query)
        else:
            log_warn("Model not supported")
            return None


    def filter_objects(self, query_list, semantic_dict, prompt):
        prompt_obj_dict = {obj_id:obj_info["name"] for obj_id, obj_info in semantic_dict.items()}

        prompt_suffix = f'''Targets={query_list} \n Scene objects={prompt_obj_dict} \n Output:\n'''
        prompt += prompt_suffix

        time.sleep(1)
        
        client = OpenAI(
            base_url="https://ark.cn-beijing.volces.com/api/v3",   # 此为默认路径，您可根据业务所在地域进行配置
            api_key=doubao_api_key,     
        )
        tries = 3
        while tries > 0:
            try:
                chat_response = client.chat.completions.create(
                    model = "doubao-1-5-pro-32k-250115",   # 模型选择：在这里指定模型名称
                    messages = [
                        {
                            "role": "system",
                            "content": prompt,  # 拼接后的提示词
                        },
                        {
                            "role": "user",
                            "content": prompt_suffix,  # 我们案例的提示词
                        }
                    ]
                )
                tries = 0
                # log_info(f"model output", {chat_response})
            except Exception as e:
                log_warn("Retrying")
                tries -= 1
                time.sleep(2)

        response = chat_response.choices[0].message.content 
        return eval(response)

