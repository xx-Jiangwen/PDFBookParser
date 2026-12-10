"""Offline tests for the bounded retrieval agent and citation checker."""

import json
import tempfile
import unittest
from pathlib import Path

from pdfbookparser.config import Config
from pdfbookparser.llm import ModelGateway
from pdfbookparser.retrieval.agent import RetrievalAgent, verify_citation
from pdfbookparser.retrieval.backend import SqliteBackend
from pdfbookparser.retrieval.indexer import index_document

_FIXTURE = Path(__file__).parent / "fixtures" / "retrieval" / "synthetic.json"


class FakeAgentGateway:
    def __init__(self, config, native_actions=None, json_actions=None):
        self.config = config
        self.native_actions = list(native_actions or [])
        self.json_actions = list(json_actions or [])
        self.embedding_available = True
        self.calls = {"llm": 0, "vlm": 0, "embedding": 0}
        self.call_records = []

    def embed(self, texts):
        self.calls["embedding"] += 1
        return [[1.0, 0.0, 0.0] for _ in texts]

    def chat_with_tools(self, messages, tools, model=None):
        if not self.native_actions:
            return None
        self.calls["llm"] += 1
        action, args = self.native_actions.pop(0)
        return {
            "message": {},
            "content": "",
            "tool_calls": [
                {
                    "id": "call-%d" % self.calls["llm"],
                    "function": {
                        "name": action,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                }
            ],
            "usage": {"prompt_tokens": 50},
        }

    def _chat_json(self, messages, model, purpose, **kwargs):
        self.calls["llm"] += 1
        action, args = self.json_actions.pop(0)
        return {"thought": "test", "action": action, "args": args}


class AgentTestBase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.db = str(Path(self.temporary.name) / "library.db")
        document = json.loads(_FIXTURE.read_text(encoding="utf-8"))
        index_document(
            document,
            source_json=str(_FIXTURE),
            db_path=self.db,
            book_id="synthetic",
            no_embed=True,
        )
        self.backend = SqliteBackend(self.db, create=False)
        self.node = next(
            node
            for node in self.backend.get_all_nodes(["synthetic"]).values()
            if node["title"] == "第一节 牛顿定律"
        )
        self.chunks = self.backend.get_section_chunks(self.node["node_id"])
        self.quote = self.chunks[0]["text"][:30]

    def tearDown(self):
        self.backend.close()
        self.temporary.cleanup()

    def finish_action(self, *, answerable=True, quote=None):
        return (
            "finish",
            {
                "answer": "牛顿第二定律说明加速度与合外力及质量的关系。",
                "answerable": answerable,
                "citations": [
                    {
                        "node_id": self.node["node_id"],
                        "page_start": self.node["page_start"],
                        "page_end": self.node["page_end"],
                        "quote": quote or self.quote,
                    }
                ],
            },
        )


class AgentProtocolTest(AgentTestBase):
    def test_native_tools_complete_trajectory(self):
        config = Config(
            llm_model="fake",
            agent_max_steps=4,
            router_cache_dir=str(Path(self.temporary.name) / "router"),
        )
        gateway = FakeAgentGateway(
            config,
            native_actions=[
                ("search", {"query": "牛顿第二定律", "top_k": 3}),
                ("read_section", {"node_id": self.node["node_id"]}),
                self.finish_action(),
            ],
        )
        result = RetrievalAgent(
            db=self.db,
            backend=self.backend,
            gateway=gateway,
            config=config,
            protocol="tools",
            trace_dir=str(Path(self.temporary.name) / "traces"),
        ).ask("牛顿第二定律是什么", book_id="synthetic")
        self.assertTrue(result["answerable"])
        self.assertEqual(result["steps"], 2)
        self.assertEqual(result["citations"][0]["status"], "verified")
        self.assertTrue(Path(result["trace_path"]).exists())
        self.assertGreaterEqual(gateway.calls["llm"], 2)

    def test_json_action_trajectory(self):
        config = Config(
            llm_model="fake",
            agent_max_steps=3,
        )
        gateway = FakeAgentGateway(
            config,
            json_actions=[
                ("search", {"query": "牛顿第二定律", "top_k": 2}),
                self.finish_action(),
            ],
        )
        result = RetrievalAgent(
            db=self.db,
            backend=self.backend,
            gateway=gateway,
            config=config,
            protocol="json",
            trace_dir=str(Path(self.temporary.name) / "traces"),
        ).ask("牛顿第二定律", book_id="synthetic")
        self.assertTrue(result["answerable"])
        self.assertEqual(result["llm_calls"], 2)

    def test_auto_falls_back_from_native_tools_to_json(self):
        config = Config(llm_model="fake", agent_max_steps=3)
        gateway = FakeAgentGateway(
            config,
            json_actions=[
                ("search", {"query": "牛顿第二定律", "top_k": 2}),
                self.finish_action(),
            ],
        )
        result = RetrievalAgent(
            db=self.db,
            backend=self.backend,
            gateway=gateway,
            config=config,
            protocol="auto",
            trace_dir=str(Path(self.temporary.name) / "traces"),
        ).ask("牛顿第二定律", book_id="synthetic")
        self.assertTrue(result["answerable"])
        self.assertEqual(gateway.calls["llm"], 2)

    def test_budget_forces_finish(self):
        config = Config(
            llm_model="fake",
            agent_max_steps=1,
        )
        gateway = FakeAgentGateway(
            config,
            native_actions=[
                ("search", {"query": "牛顿第二定律", "top_k": 2}),
            ],
        )
        result = RetrievalAgent(
            db=self.db,
            backend=self.backend,
            gateway=gateway,
            config=config,
            protocol="tools",
            trace_dir=str(Path(self.temporary.name) / "traces"),
        ).ask("牛顿第二定律", book_id="synthetic")
        self.assertTrue(result["forced_finish"])
        self.assertEqual(result["finish_reason"], "达到最大步数")

    def test_duplicate_read_and_observation_truncation(self):
        config = Config(
            llm_model="fake",
            agent_max_steps=4,
            agent_observation_chars=200,
        )
        args = {"node_id": self.node["node_id"], "max_chars": 1200}
        gateway = FakeAgentGateway(
            config,
            native_actions=[
                ("read_section", args),
                ("read_section", args),
                self.finish_action(),
            ],
        )
        result = RetrievalAgent(
            db=self.db,
            backend=self.backend,
            gateway=gateway,
            config=config,
            protocol="tools",
            trace_dir=str(Path(self.temporary.name) / "traces"),
        ).ask("牛顿第二定律", book_id="synthetic")
        self.assertIn("已读", result["steps_detail"][1]["observation"])
        self.assertIn(
            "已截断",
            result["steps_detail"][0]["observation"],
        )

    def test_no_evidence_refuses_even_if_model_claims_answerable(self):
        config = Config(llm_model="fake", agent_max_steps=2)
        action = (
            "finish",
            {
                "answer": "凭空回答",
                "answerable": True,
                "citations": [],
            },
        )
        gateway = FakeAgentGateway(config, native_actions=[action])
        result = RetrievalAgent(
            db=self.db,
            backend=self.backend,
            gateway=gateway,
            config=config,
            protocol="tools",
            trace_dir=str(Path(self.temporary.name) / "traces"),
        ).ask("没有证据的问题", book_id="synthetic")
        self.assertFalse(result["answerable"])
        self.assertIn("没有检索到", result["answer"])


class CitationVerificationTest(AgentTestBase):
    def test_exact_partial_and_out_of_range(self):
        exact = verify_citation(
            {
                "node_id": self.node["node_id"],
                "page_start": self.node["page_start"],
                "page_end": self.node["page_end"],
                "quote": self.quote,
            },
            backend=self.backend,
        )
        self.assertEqual(exact["status"], "verified")
        partial = verify_citation(
            {
                "node_id": self.node["node_id"],
                "page_start": self.node["page_start"],
                "page_end": self.node["page_end"],
                "quote": self.quote[:-1] + "错错错",
            },
            backend=self.backend,
        )
        self.assertEqual(partial["status"], "partial")
        outside = verify_citation(
            {
                "node_id": self.node["node_id"],
                "page_start": 999,
                "page_end": 999,
                "quote": self.quote,
            },
            backend=self.backend,
        )
        self.assertFalse(outside["page_in_node"])
        self.assertEqual(outside["status"], "unverified")


class ChatWithToolsTest(unittest.TestCase):
    def test_openai_tools_payload_and_tool_call_parsing(self):
        config = Config(
            llm_base_url="https://example.invalid/v1",
            llm_api_key="secret",
            llm_model="fake-tools",
        )
        gateway = ModelGateway(config)
        payloads = []

        def fake_post(url, payload):
            payloads.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "search",
                                        "arguments": "{\"query\":\"牛顿\"}",
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 3},
            }

        gateway._post = fake_post
        result = gateway.chat_with_tools(
            [{"role": "user", "content": "问题"}],
            [
                {
                    "type": "function",
                    "function": {
                        "name": "search",
                        "parameters": {"type": "object"},
                    },
                }
            ],
        )
        self.assertEqual(payloads[0]["tool_choice"], "auto")
        self.assertIn("tools", payloads[0])
        self.assertEqual(
            result["tool_calls"][0]["function"]["name"],
            "search",
        )


if __name__ == "__main__":
    unittest.main()
