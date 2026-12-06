from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import httpx

from agentgym.agents.llm import ModelResponseError, OpenAICompatibleBackend


class CompletionResponseTests(IsolatedAsyncioTestCase):
    async def test_connect_failure_retries_and_malformed_body_fails(self) -> None:
        attempts = 0

        def respond(request: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise httpx.ConnectError("unavailable", request=request)
            return httpx.Response(200, json={"choices": []})

        client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
        with patch("httpx.AsyncClient", return_value=client), self.assertRaises(ModelResponseError):
            await OpenAICompatibleBackend().generate([])
        self.assertEqual(attempts, 2)
