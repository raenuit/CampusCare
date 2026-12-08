"""同学健康画像生命周期、过敏史证据核验、增量合并与退出补跑测试。"""
from contextlib import redirect_stdout
import io
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from campuscare.execution.executor import build_agent_messages
from campuscare.memory.user_profile import (
    apply_profile_operations,
    has_explicit_profile_preference,
    has_profile_preference_signal,
    parse_profile_operations,
)
import main


class ProfileStartupTests(unittest.IsolatedAsyncioTestCase):
    async def test_forget_profile_clears_session_and_failure_preserves_it(self):
        old_profile = {"preferences": ["希望分点简短回复"], "entities": {"过敏与禁忌": ["青霉素过敏"], "既往关注": []}}
        empty_profile = {"preferences": [], "entities": {"过敏与禁忌": [], "既往关注": []}}
        original_history = [
            {"role": "user", "content": "an earlier question"},
            {"role": "assistant", "content": "an earlier answer"},
        ]
        for clear_error in (None, OSError("simulated")):
            with self.subTest(clear_error=clear_error):
                profile_collection = object()
                model_client = SimpleNamespace(close=AsyncMock())
                process = AsyncMock(return_value={"content": "answer", "status": "success"})
                with (
                    patch.object(main, "load_model_config", return_value={"model": "fake"}),
                    patch.object(main, "load_memory", return_value={"history": list(original_history), "summary": "old summary"}),
                    patch.object(main, "save_memory") as save,
                    patch.multiple(
                        main,
                        load_knowledge_documents=lambda path: [],
                        split_knowledge_documents=lambda documents: [],
                        create_knowledge_client=lambda path: object(),
                        import_knowledge_chunks=lambda client, chunks: object(),
                    ),
                    patch.object(main, "create_memory_collection", return_value=SimpleNamespace(count=lambda: 0)),
                    patch.object(main, "create_profile_collection", return_value=profile_collection),
                    patch.object(main, "load_user_profile", side_effect=[old_profile, old_profile if clear_error else empty_profile]),
                    patch.object(main, "clear_user_profile", side_effect=clear_error) as clear,
                    patch.object(main, "update_user_profile", new=AsyncMock(return_value=old_profile)) as update,
                    patch.object(main, "load_skills", return_value=[]),
                    patch.object(main, "create_model_client", return_value=model_client),
                    patch.object(main, "AgentOrchestrator", return_value=SimpleNamespace(process_request=process)),
                    patch.object(main, "read_message", side_effect=["/forget-profile", "/profile", "ordinary question", "/quit"]),
                    patch.object(main, "monotonic", return_value=100.0),
                    patch("campuscare.memory.user_profile.monotonic", return_value=100.0),
                    redirect_stdout(io.StringIO()),
                ):
                    await main.run_chat()
                clear.assert_called_once_with(profile_collection, main.LOCAL_USER_ID)
                process.assert_awaited_once()
                request = process.await_args.args[0]
                self.assertEqual(request["user_profile"], old_profile if clear_error else {})
                self.assertEqual(request["history"], original_history)
                self.assertEqual(request["memory_summary"], "old summary")
                self.assertEqual(update.await_count, 1 if clear_error else 0)
                save.assert_called_once()
                model_client.close.assert_awaited_once()

    async def test_update_interval_allergy_bypass_and_failure_retry(self):
        self.assertTrue(has_explicit_profile_preference("我对青霉素过敏"))
        profile = {"preferences": [], "entities": {"过敏与禁忌": [], "既往关注": []}}
        for update_error in (None, TimeoutError("simulated")):
            with self.subTest(update_error=update_error):
                clock = [0.0]
                commands = iter([
                    (100.0, "first question"),
                    (110.0, "another ordinary question"),
                    (120.0, "我对青霉素过敏，以后用药请提醒我"),
                    (170.0, "ordinary question before interval"),
                    (180.0, "ordinary question at interval"),
                    (181.0, "/quit"),
                ])

                def read_message():
                    clock[0], message = next(commands)
                    return message

                process = AsyncMock(return_value={"content": "answer", "status": "success"})
                model_client = SimpleNamespace(close=AsyncMock())
                with (
                    patch.object(main, "load_model_config", return_value={"model": "fake"}),
                    patch.object(main, "load_memory", return_value={"history": [], "summary": ""}),
                    patch.object(main, "save_memory"),
                    patch.object(main, "load_knowledge_documents", return_value=[]),
                    patch.object(main, "split_knowledge_documents", return_value=[]),
                    patch.object(main, "create_knowledge_client", return_value=object()),
                    patch.object(main, "import_knowledge_chunks", return_value=object()),
                    patch.object(main, "create_memory_collection", return_value=SimpleNamespace(count=lambda: 0)),
                    patch.object(main, "create_profile_collection", return_value=object()),
                    patch.object(main, "load_user_profile", return_value=profile),
                    patch.object(main, "update_user_profile", new=AsyncMock(return_value=profile, side_effect=update_error)) as update,
                    patch.object(main, "load_skills", return_value=[]),
                    patch.object(main, "create_model_client", return_value=model_client),
                    patch.object(main, "AgentOrchestrator", return_value=SimpleNamespace(process_request=process)),
                    patch.object(main, "read_message", side_effect=read_message),
                    patch.object(main, "monotonic", side_effect=[100.0, 120.0, 180.0]),
                    patch("campuscare.memory.user_profile.monotonic", side_effect=lambda: clock[0]),
                    redirect_stdout(io.StringIO()),
                ):
                    await main.run_chat()
                self.assertEqual(process.await_count, 5)
                self.assertEqual(update.await_count, 5 if update_error else 3)

    async def test_success_updates_next_request_and_update_failure_keeps_old_profile(self):
        old_profile = {"preferences": ["old preference"], "entities": {"过敏与禁忌": [], "既往关注": []}}
        new_profile = {"preferences": ["new preference"], "entities": {"过敏与禁忌": [], "既往关注": []}}
        for update_error in (None, TimeoutError("simulated")):
            with self.subTest(update_error=update_error):
                profile_collection = object()
                model_client = SimpleNamespace(close=AsyncMock())
                process = AsyncMock(side_effect=[
                    {"content": "first answer", "status": "success"},
                    {"content": "second failed", "status": "failed"},
                ])
                with (
                    patch.object(main, "load_model_config", return_value={"model": "fake"}),
                    patch.object(main, "load_memory", return_value={"history": [], "summary": ""}),
                    patch.object(main, "save_memory") as save,
                    patch.object(main, "load_knowledge_documents", return_value=[]),
                    patch.object(main, "split_knowledge_documents", return_value=[]),
                    patch.object(main, "create_knowledge_client", return_value=object()),
                    patch.object(main, "import_knowledge_chunks", return_value=object()),
                    patch.object(main, "create_memory_collection", return_value=SimpleNamespace(count=lambda: 0)),
                    patch.object(main, "create_profile_collection", return_value=profile_collection),
                    patch.object(main, "load_user_profile", return_value=old_profile),
                    patch.object(main, "update_user_profile", new=AsyncMock(return_value=new_profile, side_effect=update_error)) as update,
                    patch.object(main, "load_skills", return_value=[]),
                    patch.object(main, "create_model_client", return_value=model_client),
                    patch.object(main, "AgentOrchestrator", return_value=SimpleNamespace(process_request=process)),
                    patch.object(main, "read_message", side_effect=["first question", "second question", "/quit"]),
                    redirect_stdout(io.StringIO()),
                ):
                    await main.run_chat()
                update.assert_awaited_once()
                self.assertIs(update.await_args.args[0], profile_collection)
                self.assertEqual(update.await_args.args[1], main.LOCAL_USER_ID)
                self.assertEqual(update.await_args.args[2], [
                    {"role": "user", "content": "first question"},
                    {"role": "assistant", "content": "first answer"},
                ])
                self.assertEqual(process.await_args_list[0].args[0]["user_profile"], old_profile)
                self.assertEqual(process.await_args_list[1].args[0]["user_profile"], old_profile if update_error else new_profile)
                save.assert_called_once()
                model_client.close.assert_awaited_once()

    async def test_startup_profile_reaches_model_messages_and_load_failure_is_optional(self):
        profile = {
            "preferences": ["step by step"],
            "entities": {"过敏与禁忌": ["海鲜过敏"], "既往关注": []},
        }
        for load_error in (None, ValueError("invalid stored profile")):
            with self.subTest(load_error=load_error):
                database = object()
                profile_collection = object()
                model_client = SimpleNamespace(close=AsyncMock())
                process = AsyncMock(return_value={"content": "simulated", "status": "failed"})
                output = io.StringIO()
                with (
                    patch.object(main, "load_model_config", return_value={"model": "fake"}),
                    patch.object(main, "load_memory", return_value={"history": [], "summary": ""}),
                    patch.object(main, "load_knowledge_documents", return_value=[]),
                    patch.object(main, "split_knowledge_documents", return_value=[]),
                    patch.object(main, "create_knowledge_client", return_value=database),
                    patch.object(main, "import_knowledge_chunks", return_value=object()),
                    patch.object(main, "create_memory_collection", return_value=SimpleNamespace(count=lambda: 0)),
                    patch.object(main, "create_profile_collection", return_value=profile_collection) as create_profile,
                    patch.object(main, "load_user_profile", return_value=profile, side_effect=load_error) as load,
                    patch.object(main, "load_skills", return_value=[]),
                    patch.object(main, "create_model_client", return_value=model_client),
                    patch.object(main, "AgentOrchestrator", return_value=SimpleNamespace(process_request=process)),
                    patch.object(main, "read_message", side_effect=["/profile", "explain this", "/quit"]),
                    redirect_stdout(output),
                ):
                    await main.run_chat()
                create_profile.assert_called_once_with(database)
                self.assertEqual(load.call_count, 1 if load_error else 2)
                load.assert_called_with(profile_collection, main.LOCAL_USER_ID)
                process.assert_awaited_once()
                if not load_error:
                    self.assertIn('"过敏与禁忌"', output.getvalue())
                    self.assertIn('"海鲜过敏"', output.getvalue())
                request = process.await_args.args[0]
                self.assertEqual(request["user_profile"], {} if load_error else profile)
                content = build_agent_messages(request)[-1]["content"]
                if load_error:
                    self.assertNotIn("海鲜过敏", content)
                else:
                    self.assertIn("海鲜过敏", content)
                model_client.close.assert_awaited_once()

    def test_incremental_operations_preserve_existing_and_verify_user_evidence(self):
        old_profile = {
            "preferences": ["偏好简洁分点", "宿舍没有体温计"],
            "entities": {"过敏与禁忌": ["青霉素过敏"], "既往关注": ["容易痛经"]},
        }
        history = [
            {"role": "user", "content": "我对海鲜过敏，另外我平时胃不好，而且现在买到体温计了。"},
            {"role": "assistant", "content": "好的，那也注意排查是否对阿司匹林过敏。"},
        ]
        model_text = (
            '{"operations": ['
            '{"action": "add", "field": "过敏与禁忌", "value": "海鲜过敏", "evidence": "我对海鲜过敏"},'
            '{"action": "add", "field": "既往关注", "value": "胃不好", "evidence": "我平时胃不好"},'
            '{"action": "add", "field": "过敏与禁忌", "value": "阿司匹林过敏", "evidence": "排查是否对阿司匹林过敏"},'
            '{"action": "remove", "field": "preferences", "value": "宿舍没有体温计", "evidence": "现在买到体温计了"},'
            '{"action": "remove", "field": "preferences", "value": "偏好简洁分点", "evidence": "不需要简洁"}'
            ']}'
        )
        ops = parse_profile_operations(model_text)
        merged = apply_profile_operations(old_profile, ops, history)

        self.assertEqual(merged["preferences"], ["偏好简洁分点"])
        self.assertEqual(merged["entities"]["过敏与禁忌"], ["青霉素过敏", "海鲜过敏"])
        self.assertEqual(merged["entities"]["既往关注"], ["容易痛经", "胃不好"])
        self.assertNotIn("阿司匹林过敏", merged["entities"]["过敏与禁忌"])

    async def test_cooldown_health_trait_is_flagged_and_flushed_on_quit(self):
        self.assertTrue(has_profile_preference_signal("我平时容易痛经而且胃不好"))
        profile = {"preferences": [], "entities": {"过敏与禁忌": [], "既往关注": []}}
        clock = [0.0]
        commands = iter([
            (100.0, "第一轮普通问题"),
            (110.0, "我平时容易痛经而且胃不好"),
            (115.0, "/quit"),
        ])

        def read_message():
            clock[0], msg = next(commands)
            return msg

        process = AsyncMock(return_value={"content": "好的，知道了。", "status": "success"})
        model_client = SimpleNamespace(close=AsyncMock())
        with (
            patch.object(main, "load_model_config", return_value={"model": "fake"}),
            patch.object(main, "load_memory", return_value={"history": [], "summary": ""}),
            patch.object(main, "save_memory"),
            patch.object(main, "load_knowledge_documents", return_value=[]),
            patch.object(main, "split_knowledge_documents", return_value=[]),
            patch.object(main, "create_knowledge_client", return_value=object()),
            patch.object(main, "import_knowledge_chunks", return_value=object()),
            patch.object(main, "create_memory_collection", return_value=SimpleNamespace(count=lambda: 0)),
            patch.object(main, "create_profile_collection", return_value=object()),
            patch.object(main, "load_user_profile", return_value=profile),
            patch.object(main, "update_user_profile", new=AsyncMock(return_value=profile)) as update,
            patch.object(main, "load_skills", return_value=[]),
            patch.object(main, "create_model_client", return_value=model_client),
            patch.object(main, "AgentOrchestrator", return_value=SimpleNamespace(process_request=process)),
            patch.object(main, "read_message", side_effect=read_message),
            patch.object(main, "monotonic", side_effect=[100.0, 115.0]),
            patch("campuscare.memory.user_profile.monotonic", side_effect=lambda: clock[0]),
            redirect_stdout(io.StringIO()),
        ):
            await main.run_chat()

        self.assertEqual(update.await_count, 2)
        flushed_messages = update.await_args_list[1].args[2]
        self.assertEqual(flushed_messages[0]["content"], "我平时容易痛经而且胃不好")


if __name__ == "__main__":
    unittest.main()
