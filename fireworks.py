"""Hosted generation on Fireworks serverless, returning the same reply as the local worker."""
import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from local_model import BASE_GUIDE, INSTRUCTION, MAX_TOKENS

URL = 'https://api.fireworks.ai/inference/v1/chat/completions'
MODEL = 'accounts/fireworks/models/glm-5p3-flash'


class FireworksModel:
    name = 'Fireworks GLM 5.3 Flash'
    settings = dict(model=MODEL, max_tokens=MAX_TOKENS)

    @staticmethod
    def request(prompt):
        return dict(model=MODEL, max_tokens=MAX_TOKENS, temperature=0, messages=[
            {'role': 'system', 'content': INSTRUCTION + BASE_GUIDE},
            {'role': 'user', 'content': prompt},
        ])

    def generate(self, prompt):
        key = os.environ.get('FIREWORKS_API_KEY')
        if not key:
            raise RuntimeError('FIREWORKS_API_KEY is not set. Put it in .env next to Jamit.command and relaunch.')
        request = Request(URL, data=json.dumps(self.request(prompt)).encode(), method='POST',
                          headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
        try:
            with urlopen(request, timeout=600) as response:
                reply = json.load(response)
        except HTTPError as error:
            raise RuntimeError(f'Fireworks {error.code}: {error.read().decode(errors="replace")[:800]}') from None
        except OSError as error:
            raise RuntimeError(f'Fireworks request failed: {error}') from None
        choice = reply['choices'][0]
        return dict(source=choice['message']['content'], tokens=reply['usage']['completion_tokens'],
                    truncated=choice['finish_reason'] == 'length')

    def close(self):
        pass
