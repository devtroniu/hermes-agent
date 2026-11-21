"""Gateway vision pre-process merges the analysis with the user text.

Also pins the describe-prompt language rule and the two failure notes: an attachment the platform
cannot render as an image is named by class, and no failure note leaks a host path or a tool name.
"""

import json
from unittest.mock import AsyncMock, patch

import pytest

# Imported at module scope, before the autouse home-I/O guard installs: gateway.run bootstraps
# update recovery on import, which stats the checkout's git dir.
from gateway.run import GatewayRunner, _build_document_context_note

READABLE_PREFIX = "[The user sent an image~ Here's what I can see:\n"
REPLY_POINTER = "[If you need a closer look, use vision_analyze with image_url: {path} ~]"
UNREADABLE_EXTENSIONS = (".dwg", ".dxf", ".zip", ".rar", ".7z", ".step", ".stp", ".iges", ".ifc", ".rvt")


def _runner():
    return GatewayRunner.__new__(GatewayRunner)


def _vision_returning(payload):
    return patch(
        "tools.vision_tools.vision_analyze_tool",
        new_callable=AsyncMock,
        return_value=json.dumps(payload),
    )


@pytest.mark.asyncio
async def test_enrich_message_with_vision_merges_analysis_without_output_cap():
    runner = _runner()

    with _vision_returning({"success": True, "analysis": "A cat on a chair."}) as mock_vision:
        result = await runner._enrich_message_with_vision(
            user_text="What is happening here?",
            image_paths=["/tmp/cat.png"],
        )

    assert "A cat on a chair." in result
    assert "What is happening here?" in result
    # No output cap is forwarded: per the max-tokens-knob policy the aux
    # client decides token handling; conciseness comes from the prompt.
    assert "max_tokens" not in mock_vision.await_args.kwargs


@pytest.mark.asyncio
async def test_describe_prompt_names_the_language_of_the_user_message():
    runner = _runner()

    with _vision_returning({"success": True, "analysis": "Un plan de etaj."}) as mock_vision:
        await runner._enrich_message_with_vision(
            user_text="Ce se vede în poză?",
            image_paths=["/tmp/plan.png"],
        )

    prompt = mock_vision.await_args.kwargs["user_prompt"]
    assert "language of the user's own message" in prompt
    assert "do not switch to another language" in prompt
    assert "Ce se vede în poză?" in prompt
    assert "Chinese characters" not in prompt
    assert "English words" not in prompt
    assert "2-4 sentences" in prompt


@pytest.mark.asyncio
async def test_describe_prompt_falls_back_to_conversation_language():
    runner = _runner()

    with _vision_returning({"success": True, "analysis": "A cat."}) as mock_vision:
        await runner._enrich_message_with_vision(user_text="", image_paths=["/tmp/cat.png"])

    prompt = mock_vision.await_args.kwargs["user_prompt"]
    assert "language of the conversation" in prompt
    assert "Chinese characters" not in prompt
    assert "English words" not in prompt


@pytest.mark.parametrize("suffix", UNREADABLE_EXTENSIONS)
@pytest.mark.asyncio
async def test_unreadable_attachment_is_declared_by_class_without_path_or_tool_name(suffix):
    runner = _runner()

    with _vision_returning({"success": True, "analysis": "should not be reached"}) as mock_vision:
        result = await runner._enrich_message_with_vision(
            user_text="uite planul",
            image_paths=[f"/srv/hermes/cache/2026/plan-etaj{suffix}"],
        )

    mock_vision.assert_not_awaited()
    assert "plan-etaj" + suffix in result
    assert "the platform cannot read as an image" in result
    assert "uite planul" in result
    for leaked in ("/srv/", "/home/", "/root/", "cache/", "vision_analyze"):
        assert leaked not in result


@pytest.mark.asyncio
async def test_cad_attachment_names_its_class():
    runner = _runner()

    with _vision_returning({"success": True, "analysis": "should not be reached"}):
        result = await runner._enrich_message_with_vision(
            user_text="", image_paths=["/Users/someone/Downloads/plan-etaj.dwg"],
        )

    assert "plan-etaj.dwg" in result
    assert "drawing/CAD file" in result
    assert "vision_analyze" not in result
    assert "/Users/someone" not in result


@pytest.mark.asyncio
async def test_vision_failure_note_carries_no_path_and_no_tool_name():
    runner = _runner()

    with _vision_returning({"success": False, "error": "unsupported image"}):
        result = await runner._enrich_message_with_vision(
            user_text="ce e în imagine?",
            image_paths=["/root/.hermes/cache/images/att_1.png"],
        )

    assert "The platform could not read the image." in result
    assert "The operator has been told." in result
    assert "ce e în imagine?" in result
    for leaked in ("/root/", ".hermes", "cache/", "vision_analyze", "image_url"):
        assert leaked not in result


@pytest.mark.asyncio
async def test_vision_exception_note_carries_no_path_and_no_tool_name():
    runner = _runner()

    with patch(
        "tools.vision_tools.vision_analyze_tool",
        new_callable=AsyncMock,
        side_effect=RuntimeError("boom"),
    ):
        result = await runner._enrich_message_with_vision(
            user_text="ce e în imagine?",
            image_paths=["/home/operator/.cache/hermes/pic.png"],
        )

    assert "The platform could not read the image." in result
    assert "The operator has been told." in result
    for leaked in ("/home/", ".cache", "vision_analyze", "image_url"):
        assert leaked not in result


@pytest.mark.asyncio
async def test_readable_arm_keeps_the_canon_prefix_and_reply_pointer():
    runner = _runner()

    with _vision_returning({"success": True, "analysis": "A cat on a chair."}):
        result = await runner._enrich_message_with_vision(
            user_text="What is happening here?", image_paths=["/tmp/cat.png"],
        )

    assert result.startswith(READABLE_PREFIX + "A cat on a chair.]\n")
    assert REPLY_POINTER.format(path="/tmp/cat.png") in result


def test_document_notice_shape_is_unchanged():
    assert _build_document_context_note("a.pdf", "/tmp/a.pdf", "application/pdf") == (
        "[The user sent a document: 'a.pdf'. It is saved at: /tmp/a.pdf. "
        "Its text is not inlined here (it's a binary format such as PDF or DOCX). "
        "To read it, extract the document's text yourself — for example with the "
        "terminal tool or the ocr-and-documents skill — before answering, instead "
        "of asking the user to paste the contents.]"
    )
