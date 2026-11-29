
from ollama import Client
import torch.utils.collect_env as collect_env


def print_torch_env():
    info = collect_env.get_pretty_env_info()
    print(info)


class OllamaWrapper:

    def __init__(self, model: str = "Llama3.2:latest", port: int = 11434):
    

        self.model = model 
        self.ollama_url = f"http://localhost:{port}"
        self.client = Client()

    def send_msg(self, msg: str):

        message = [{
                    "role": "user",
                    "content": msg 
                    }]

        for part in self.client.chat(model=self.model, messages=message, stream=True):
            print(part.message.content, end='', flush=True)


