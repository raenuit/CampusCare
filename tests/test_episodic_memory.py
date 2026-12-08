"""长期情景记忆归档的生命周期与容错验证。"""
from contextlib import redirect_stdout
from copy import deepcopy
import io
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from campuscare.execution.executor import build_agent_messages
from campuscare.memory.episodic_memory import (
    build_episodic_context,
    clear_memory_episodes,
    prune_memory_episodes,
    search_memory_episodes,
    store_memory_episode,
)
from campuscare.memory.history_summary import update_memory
from campuscare.routing.session import AgentSession


class FakeCollection:
    def __init__(self):
        self.rows = {}
        self.queries = []

    def upsert(self, ids, documents, metadatas):
        self.rows.update(zip(ids, zip(documents, metadatas)))

    def count(self):
        return len(self.rows)

    def get(self, include):
        result = {"ids": list(self.rows)}
        if "metadatas" in include:
            result["metadatas"] = [value[1] for value in self.rows.values()]
        return result

    def delete(self, ids):
        for episode_id in ids:
            self.rows.pop(episode_id, None)

    def query(self, **kwargs):
        self.queries.append(kwargs)
        rows = list(self.rows.items())[:kwargs["n_results"]]
        return {
            "ids": [[key for key, _ in rows]],
            "documents": [[value[0] for _, value in rows]],
            "metadatas": [[value[1] for _, value in rows]],
        }


def conversation(turns=7):
    return [
        {"role": role, "content": f"{role}-{number}"}
        for number in range(turns)
        for role in ("user", "assistant")
    ]


class ArchiveTests(unittest.TestCase):
    def test_store_prunes_after_write_and_rejects_invalid_limit_before_write(self):
        collection = FakeCollection()
        collection.rows["oldest"] = ("old summary", {"created_at": "2020-01-01T00:00:00+00:00"})
        collection.rows["older"] = ("another summary", {"created_at": "2021-01-01T00:00:00+00:00"})
        store_memory_episode(collection, conversation(1), "new summary", max_episodes=2)
        self.assertEqual(collection.count(), 2)
        self.assertNotIn("oldest", collection.rows)
        self.assertIn("older", collection.rows)
        self.assertIn("new summary", [value[0] for value in collection.rows.values()])
        snapshot = deepcopy(collection.rows)
        for limit in (True, 0, -1, 1.5, "10"):
            with self.assertRaises(ValueError):
                store_memory_episode(collection, conversation(1), "must not save", max_episodes=limit)
        self.assertEqual(collection.rows, snapshot)

    def test_prune_removes_oldest_by_time_in_bounded_batches(self):
        collection = FakeCollection()
        for number in reversed(range(140)):
            collection.rows[str(number)] = ("summary", {"created_at": f"2026-11-06T00:{number // 60:02d}:{number % 60:02d}+00:00"})
        with patch.object(collection, "delete", wraps=collection.delete) as delete:
            self.assertEqual(prune_memory_episodes(collection, 10), 130)
            self.assertEqual([len(call.kwargs["ids"]) for call in delete.call_args_list], [64, 64, 2])
        self.assertEqual(set(collection.rows), {str(number) for number in range(130, 140)})
        self.assertEqual(prune_memory_episodes(collection, 10), 0)
        self.assertEqual(prune_memory_episodes(FakeCollection(), 10), 0)

    def test_prune_rejects_invalid_limit_without_deletion(self):
        collection = FakeCollection()
        collection.rows["keep"] = ("summary", {"created_at": "2026-11-06"})
        for limit in (True, 0, -1, 1.5, "10"):
            with self.assertRaises(ValueError):
                prune_memory_episodes(collection, limit)
        self.assertEqual(collection.count(), 1)

    def test_retry_overwrites_same_snapshot_without_storing_raw_dialogue(self):
        collection = FakeCollection()
        messages = conversation(1)
        store_memory_episode(collection, messages, "first summary", "older context")
        store_memory_episode(collection, messages, "retried summary", "older context")
        self.assertEqual(collection.count(), 1)
        content, metadata = next(iter(collection.rows.values()))
        self.assertEqual(content, "retried summary")
        self.assertEqual(set(metadata), {"created_at", "message_count"})
        store_memory_episode(collection, messages, "another episode", "different context")
        self.assertEqual(collection.count(), 2)

    def test_search_empty_limit_and_clear_do_not_touch_knowledge(self):
        collection = FakeCollection()
        knowledge = FakeCollection()
        knowledge.rows["document"] = ("knowledge", {})
        self.assertEqual(search_memory_episodes(collection, "login"), [])
        self.assertFalse(collection.queries)
        for index in range(4):
            store_memory_episode(collection, conversation(1), f"summary-{index}", str(index))
        self.assertEqual(search_memory_episodes(collection, "  "), [])
        matches = search_memory_episodes(collection, "login")
        self.assertEqual(len(matches), 3)
        self.assertEqual(collection.queries[-1]["query_texts"], ["login"])
        clear_memory_episodes(collection)
        self.assertEqual(collection.count(), 0)
        self.assertEqual(knowledge.count(), 1)

    def test_agent_receives_bounded_reference_context_without_changing_history(self):
        history = conversation(1)
        snapshot = deepcopy(history)
        matches = [{"content": f"episode-{i}", "created_at": "2026-11-06"} for i in range(4)]
        messages = build_agent_messages({
            "message": "continue login troubleshooting",
            "history": history,
            "memory_summary": "overall summary",
            "relevant_history": matches,
        })
        self.assertEqual(history, snapshot)
        self.assertEqual(len(messages), 3)
        self.assertIn("episode-0", messages[-1]["content"])
        self.assertNotIn("episode-3", messages[-1]["content"])
        self.assertIn("overall summary", messages[-1]["content"])
        self.assertEqual(build_episodic_context([]), "")


class MemoryFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_archive_is_segment_summary_and_precedes_history_trim(self):
        history = conversation()
        snapshot = deepcopy(history)
        collection = FakeCollection()

        def archive(messages, summary, previous_summary):
            self.assertEqual(history, snapshot)
            store_memory_episode(collection, messages, summary, previous_summary)

        with patch("campuscare.memory.history_summary.summarize_memory", new=AsyncMock(side_effect=["segment only", "merged overall"])) as summarize:
            summary = await update_memory(history, "older overall", None, "fake", memory_archiver=archive)
        self.assertEqual(summary, "merged overall")
        self.assertEqual(history, snapshot[-12:])
        self.assertEqual(next(iter(collection.rows.values()))[0], "segment only")
        self.assertEqual(summarize.await_args_list[0].args[:2], (snapshot[:2], ""))
        self.assertEqual(summarize.await_args_list[1].args[:2], (snapshot[:2], "older overall"))

    async def test_archive_or_summary_failure_preserves_history(self):
        for failure_stage in ("summary", "merge", "archive"):
            history = conversation()
            snapshot = deepcopy(history)
            archive = Mock(side_effect=OSError("storage unavailable") if failure_stage == "archive" else None)
            summaries = {
                "summary": [ValueError("invalid summary")],
                "merge": ["segment", ValueError("invalid merged summary")],
                "archive": ["segment", "merged"],
            }[failure_stage]
            with patch("campuscare.memory.history_summary.summarize_memory", new=AsyncMock(side_effect=summaries)):
                with self.assertRaises((ValueError, OSError)):
                    await update_memory(history, "previous", None, "fake", memory_archiver=archive)
            self.assertEqual(history, snapshot)
            if failure_stage != "archive":
                archive.assert_not_called()

    async def test_no_overflow_does_not_summarize_or_archive(self):
        history = conversation(6)
        archive = Mock()
        with patch("campuscare.memory.history_summary.summarize_memory", new=AsyncMock()) as summarize:
            self.assertEqual(await update_memory(history, "previous", None, "fake", memory_archiver=archive), "previous")
        summarize.assert_not_awaited()
        archive.assert_not_called()

    async def test_retrieval_failure_still_processes_question_and_does_not_write_history(self):
        orchestrator = SimpleNamespace(process_request=AsyncMock(return_value={"status": "success"}))
        history = conversation(1)
        snapshot = deepcopy(history)
        session = AgentSession(orchestrator, history, "summary", memory_retriever=Mock(side_effect=OSError("offline")))
        with redirect_stdout(io.StringIO()):
            await session.chat("login problem", [])
        request = orchestrator.process_request.await_args.args[0]
        self.assertEqual(request["relevant_history"], [])
        self.assertEqual(request["history"], snapshot)
        self.assertEqual(history, snapshot)

    async def test_archived_episode_is_given_to_agent_across_new_session(self):
        matches = [{"content": "Token refresh did not fix 401", "created_at": "2026-11-06"}]
        orchestrator = SimpleNamespace(process_request=AsyncMock(return_value={"status": "success"}))
        session = AgentSession(orchestrator, [], "", memory_retriever=Mock(return_value=matches))
        with redirect_stdout(io.StringIO()):
            await session.chat("login 401 again", [])
        request = orchestrator.process_request.await_args.args[0]
        self.assertEqual(request["relevant_history"], matches)
        self.assertIn("Token refresh did not fix 401", build_agent_messages(request)[-1]["content"])

    async def test_terminal_new_preserves_archive_and_forget_only_clears_archive(self):
        import main

        for command, should_clear in (("/new", False), ("/forget-history", True)):
            collection = FakeCollection()
            store_memory_episode(collection, conversation(1), "archived login episode")
            memory = {"history": conversation(1), "summary": "current summary"}
            original_memory = deepcopy(memory)
            model_client = SimpleNamespace(close=AsyncMock())
            with (
                patch.object(main, "load_model_config", return_value={"model": "fake"}),
                patch.object(main, "load_memory", return_value=memory),
                patch.object(main, "save_memory") as save,
                patch.object(main, "load_knowledge_documents", return_value=[]),
                patch.object(main, "split_knowledge_documents", return_value=[]),
                patch.object(main, "create_knowledge_client", return_value=object()),
                patch.object(main, "import_knowledge_chunks", return_value=object()),
                patch.object(main, "create_memory_collection", return_value=collection),
                patch.object(main, "create_profile_collection", return_value=object()),
                patch.object(main, "load_user_profile", return_value={}),
                patch.object(main, "update_user_profile", new=AsyncMock(return_value={})),
                patch.object(main, "load_skills", return_value=[]),
                patch.object(main, "create_model_client", return_value=model_client),
                patch.object(main, "read_message", side_effect=[command, "/quit"]),
                redirect_stdout(io.StringIO()),
            ):
                await main.run_chat()
            self.assertEqual(collection.count(), 0 if should_clear else 1)
            if should_clear:
                self.assertEqual(memory, original_memory)
                save.assert_not_called()
            else:
                save.assert_called_once()
                self.assertEqual(save.call_args.args[1:], ([], ""))
            model_client.close.assert_awaited_once()

    async def test_terminal_archives_seventh_turn_and_retrieves_after_new(self):
        import main

        collection = FakeCollection()
        process = AsyncMock(return_value={"content": "Token refresh did not work", "status": "success"})
        model_client = SimpleNamespace(close=AsyncMock())
        commands = [f"login question {index}" for index in range(7)] + ["/new", "login again", "/quit"]
        with (
            patch.object(main, "load_model_config", return_value={"model": "fake"}),
            patch.object(main, "load_memory", return_value={"history": [], "summary": ""}),
            patch.object(main, "save_memory"),
            patch.object(main, "load_knowledge_documents", return_value=[]),
            patch.object(main, "split_knowledge_documents", return_value=[]),
            patch.object(main, "create_knowledge_client", return_value=object()),
            patch.object(main, "import_knowledge_chunks", return_value=object()),
            patch.object(main, "create_memory_collection", return_value=collection),
            patch.object(main, "create_profile_collection", return_value=object()),
            patch.object(main, "load_user_profile", return_value={}),
            patch.object(main, "update_user_profile", new=AsyncMock(return_value={})),
            patch.object(main, "load_skills", return_value=[]),
            patch.object(main, "create_model_client", return_value=model_client),
            patch.object(main, "AgentOrchestrator", return_value=SimpleNamespace(process_request=process)),
            patch.object(main, "read_message", side_effect=commands),
            patch("campuscare.memory.history_summary.summarize_memory", new=AsyncMock(return_value="Archived login failure")),
            redirect_stdout(io.StringIO()),
        ):
            await main.run_chat()
        self.assertEqual(collection.count(), 1)
        self.assertEqual(process.await_count, 8)
        request = process.await_args.args[0]
        self.assertEqual(request["history"], [])
        self.assertEqual(request["memory_summary"], "")
        self.assertEqual(request["relevant_history"][0]["content"], "Archived login failure")
        self.assertIn("Archived login failure", build_agent_messages(request)[-1]["content"])


if __name__ == "__main__":
    unittest.main()
