"""Offline tests for the bounded retrieval agent and citation checker."""

import json
import os
import tempfile
import unittest
import urllib.error
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from pdfbookparser.config import Config
from pdfbookparser.llm import ModelGateway
from pdfbookparser.retrieval.agent import RetrievalAgent, verify_citation
from pdfbookparser.retrieval.backend import SqliteBackend
from pdfbookparser.retrieval.indexer import index_document

_FIXTURE = Path(__file__).parent / "fixtures" / "retrieval" / "synthetic.json"


class FakeAgentGateway:
    def __init__(
        self,
        config,
        native_actions=None,
        json_actions=None,
        usage_tokens=50,
    ):
        self.config = config
        self.native_actions = list(native_actions or [])
        self.json_actions = list(json_actions or [])
        self.embedding_available = True
        self.calls = {"llm": 0, "vlm": 0, "embedding": 0}
        self.call_records = []
        self.tool_requests = []
        self.json_requests = []
        self.usage_tokens = usage_tokens

    def embed(self, texts):
        self.calls["embedding"] += 1
        return [[1.0, 0.0, 0.0] for _ in texts]

    def chat_with_tools(
        self,
        messages,
        tools,
        model=None,
        tool_choice="auto",
    ):
        self.tool_requests.append(
            (messages, tools, tool_choice)
        )
        if not self.native_actions:
            return None
        self.calls["llm"] += 1
        action, args = self.native_actions.pop(0)
        tool_call = {
            "id": "call-%d" % self.calls["llm"],
            "type": "function",
            "function": {
                "name": action,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        }
        return {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [tool_call],
            },
            "content": "",
            "tool_calls": [tool_call],
            "usage": {"prompt_tokens": self.usage_tokens},
        }

    def _chat_json(self, messages, model, purpose, **kwargs):
        self.json_requests.append((messages, purpose))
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
    def test_default_trace_directory_is_non_eval_location(self):
        config = Config(llm_model="fake")
        gateway = FakeAgentGateway(config)
        previous = os.getcwd()
        try:
            os.chdir(self.temporary.name)
            agent = RetrievalAgent(
                db=self.db,
                backend=self.backend,
                gateway=gateway,
                config=config,
            )
            agent._open_trace()
            agent._close_trace()
            self.assertIn(
                os.path.join("output", "traces", "agent"),
                agent.trace_path,
            )
        finally:
            os.chdir(previous)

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
        self.assertEqual(result["protocol"], "tools")
        self.assertTrue(Path(result["trace_path"]).exists())
        self.assertGreaterEqual(gateway.calls["llm"], 2)
        roles = {
            message.get("role")
            for messages, _tools, _choice in gateway.tool_requests
            for message in messages
        }
        self.assertIn("assistant", roles)
        self.assertIn("tool", roles)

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
        self.assertEqual(result["protocol"], "json")
        self.assertFalse(
            any(
                message.get("role") == "tool"
                for messages, _purpose in gateway.json_requests
                for message in messages
            )
        )

    def test_json_prompt_contains_full_finish_schema_and_toc_answer(self):
        config = Config(llm_model="fake", agent_max_steps=4)
        gateway = FakeAgentGateway(
            config,
            json_actions=[
                ("get_toc", {"book_id": "synthetic", "depth": 2}),
                (
                    "finish",
                    {
                        "answer": "本章包括第一节 牛顿定律。",
                        "reference": self.node["node_id"],
                    },
                ),
            ],
        )
        result = RetrievalAgent(
            db=self.db,
            backend=self.backend,
            gateway=gateway,
            config=config,
            protocol="json",
            trace_dir=str(Path(self.temporary.name) / "traces"),
        ).ask("第一章包括哪几节？", book_id="synthetic")
        prompt = gateway.json_requests[0][0][0]["content"]
        for fragment in (
            '"answer"',
            '"answerable"',
            '"citations"',
            '"node_id"',
            '"page_start"',
            '"page_end"',
            "结构题",
            "逐层展开相关子树",
            "缩进直接位于某节下一级的行就是它的直接子节",
        ):
            self.assertIn(fragment, prompt)
        self.assertTrue(result["answerable"])
        self.assertIn("本章包括", result["answer"])
        self.assertEqual(result["citations"][0]["status"], "verified")
        self.assertEqual(result["citations"][0]["reason"], "目录节点存在")
        self.assertTrue(result["finish_args_repaired"])
        trace = Path(result["trace_path"]).read_text(encoding="utf-8")
        self.assertIn('"finish_args_repaired": true', trace)

    def test_finish_reference_quote_repairs_citation_and_answerable(self):
        config = Config(llm_model="fake", agent_max_steps=4)
        gateway = FakeAgentGateway(
            config,
            json_actions=[
                ("read_section", {"node_id": self.node["node_id"]}),
                (
                    "finish",
                    {
                        "answer": "牛顿第二定律说明力、质量和加速度的关系。",
                        "reference": self.node["node_id"],
                        "quote": self.quote,
                    },
                ),
            ],
        )
        result = RetrievalAgent(
            db=self.db,
            backend=self.backend,
            gateway=gateway,
            config=config,
            protocol="json",
            trace_dir=str(Path(self.temporary.name) / "traces"),
        ).ask("牛顿第二定律是什么？", book_id="synthetic")
        self.assertTrue(result["answerable"])
        self.assertTrue(result["finish_args_repaired"])
        citation = result["citations"][0]
        self.assertEqual(citation["node_id"], self.node["node_id"])
        self.assertEqual(citation["page_start"], self.node["page_start"])
        self.assertEqual(citation["page_end"], self.node["page_end"])
        self.assertEqual(citation["status"], "verified")

    def test_search_aliases_and_evidence_nodes(self):
        config = Config(llm_model="fake", agent_max_steps=4)
        gateway = FakeAgentGateway(
            config,
            json_actions=[
                (
                    "search",
                    {
                        "keyword": "牛顿第二定律",
                        "book": "synthetic",
                        "top_k": 2,
                    },
                ),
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
        self.assertEqual(result["steps"], 1)
        self.assertIn(self.node["node_id"], result["evidence_nodes"])
        self.assertIn("hits", result["steps_detail"][0]["observation"])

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
        self.assertTrue(result["protocol_fallback"])
        self.assertTrue(result["warnings"])

    def test_budget_forces_finish(self):
        config = Config(
            llm_model="fake",
            agent_max_steps=1,
        )
        gateway = FakeAgentGateway(
            config,
            native_actions=[
                ("search", {"query": "牛顿第二定律", "top_k": 2}),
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
        self.assertTrue(result["forced_finish"])
        self.assertEqual(result["finish_reason"], "达到最大步数")
        self.assertTrue(result["answerable"])
        self.assertEqual(result["llm_calls"], 2)
        forced_tools = gateway.tool_requests[-1][1]
        self.assertEqual(len(forced_tools), 1)
        self.assertEqual(
            forced_tools[0]["function"]["name"],
            "finish",
        )
        self.assertEqual(
            gateway.tool_requests[-1][2]["function"]["name"],
            "finish",
        )
        self.assertEqual(len(gateway.tool_requests[-1][0]), 2)
        self.assertNotIn(
            "动作：",
            gateway.tool_requests[-1][0][1]["content"],
        )

    def test_failed_forced_finish_returns_refusal(self):
        config = Config(llm_model="fake", agent_max_steps=1)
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
        self.assertFalse(result["answerable"])
        self.assertEqual(result["llm_calls"], 2)

    def test_json_budget_calls_finish_action_once(self):
        config = Config(llm_model="fake", agent_max_steps=1)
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
        self.assertTrue(result["forced_finish"])
        self.assertTrue(result["answerable"])
        self.assertEqual(result["llm_calls"], 2)
        self.assertEqual(
            gateway.json_requests[-1][1],
            "检索 Agent（强制 finish）",
        )

    def test_forced_finish_receives_full_labeled_evidence(self):
        config = Config(
            llm_model="fake",
            agent_max_steps=1,
            agent_finish_evidence_chars=6000,
        )
        gateway = FakeAgentGateway(
            config,
            native_actions=[
                ("read_section", {"node_id": self.node["node_id"]}),
                self.finish_action(quote=self.chunks[1]["text"][:30]),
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
        evidence_prompt = gateway.tool_requests[-1][0][0]["content"]
        self.assertIn("node_id=%s" % self.node["node_id"], evidence_prompt)
        self.assertIn("[PDF 页", evidence_prompt)
        self.assertIn(self.chunks[1]["text"][:30], evidence_prompt)
        self.assertTrue(result["answerable"])

    def test_budget_projection_compresses_and_stays_within_cap(self):
        config = Config(
            llm_model="fake",
            agent_max_steps=4,
            agent_max_tokens=3500,
            agent_observation_chars=2500,
            agent_finish_evidence_chars=1000,
            router_cache_dir=str(Path(self.temporary.name) / "router"),
        )
        gateway = FakeAgentGateway(
            config,
            native_actions=[
                ("search", {"query": "牛顿第二定律", "top_k": 3}),
                ("read_section", {"node_id": self.node["node_id"]}),
                ("search", {"query": "加速度 方向", "top_k": 3}),
                ("read_section", {"node_id": self.node["node_id"]}),
                self.finish_action(),
            ],
            usage_tokens=100,
        )
        result = RetrievalAgent(
            db=self.db,
            backend=self.backend,
            gateway=gateway,
            config=config,
            protocol="tools",
            trace_dir=str(Path(self.temporary.name) / "traces"),
        ).ask("牛顿第二定律", book_id="synthetic")
        self.assertLessEqual(result["tokens"], config.agent_max_tokens)
        self.assertGreaterEqual(result["compressions"], 1)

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

    def test_page_marker_quote_is_ignored_during_verification(self):
        checked = verify_citation(
            {
                "node_id": self.node["node_id"],
                "page_start": self.node["page_start"],
                "page_end": self.node["page_end"],
                "quote": "[PDF 页 %s]\n%s"
                % (self.node["page_start"], self.quote),
            },
            backend=self.backend,
        )
        self.assertEqual(checked["status"], "verified")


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

    def test_http_403_marks_quota_exhausted(self):
        config = Config(
            llm_base_url="https://example.invalid/v1",
            llm_api_key="secret",
            llm_model="fake",
        )
        gateway = ModelGateway(config)
        error = urllib.error.HTTPError(
            "https://example.invalid/v1/chat/completions",
            403,
            "Forbidden",
            {},
            BytesIO(b'{"error":{"code":"insufficient_quota"}}'),
        )
        with patch.object(gateway, "_post", side_effect=error):
            self.assertIsNone(
                gateway._chat([], "fake", "quota test")
            )
        self.assertTrue(gateway.quota_exhausted)


if __name__ == "__main__":
    unittest.main()
