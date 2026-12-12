"""`structuredContent` is additive and can never disagree with the text block.

Three properties hold for every result:
  1. a text-only client sees the same text bytes it always saw;
  2. a successful call's structured content equals the parsed text payload;
  3. a failed call carries the uniform {success, error, fix, detail} envelope,
     and that envelope validates against the schemas strict clients enforce.

`outputSchema` is declared only where the shape is stable for every success
path and for the error envelope, so those schemas are validated here too.
"""

import asyncio
import json

import jsonschema

import server


def test_output_schema_only_on_stable_envelopes():
    listed = asyncio.run(server.handle_list_tools(None, None))
    schemas = {t.name: t.output_schema for t in listed.tools}
    assert schemas["doctor"] is not None
    assert schemas["ping"] is not None
    # Wide, per-release shapes must not claim a schema they cannot enforce.
    assert schemas["search"] is None
    assert schemas["fetch"] is None


def test_success_structured_content_mirrors_the_text_payload():
    payload = {"success": True, "all_reachable": True,
               "connectivity": {"cloudflare": {"reachable": True, "status": 200}}}
    result = server._result(payload, is_error=False)
    assert result.is_error is False
    assert json.loads(result.content[0].text) == payload
    assert result.structured_content == payload
    jsonschema.validate(result.structured_content, server._PING_OUTPUT_SCHEMA)


def test_error_envelope_is_uniform_and_leaves_text_untouched():
    payload = server._err_annotate({"error": "boom"})
    result = server._result(payload, is_error=True)
    assert result.is_error is True
    # The text block is exactly the annotated payload, before and after.
    assert json.loads(result.content[0].text) == payload
    structured = result.structured_content
    assert set(structured) == {"success", "error", "fix", "detail"}
    assert structured["success"] is False
    assert structured["error"] == "boom"
    assert isinstance(structured["fix"], str) and structured["fix"]
    assert structured["detail"] == payload
    jsonschema.validate(structured, server._PING_OUTPUT_SCHEMA)
    jsonschema.validate(structured, server._DOCTOR_OUTPUT_SCHEMA)


def test_list_fix_is_flattened_to_a_string():
    payload = {"success": False, "error": "bad window",
               "fix": ["use YYYY-MM-DD", "or a relative 7d"]}
    structured = server._result(payload, is_error=True).structured_content
    assert structured["fix"] == "use YYYY-MM-DD; or a relative 7d"


def test_unknown_tool_returns_a_structured_error():
    class Params:
        name = "no_such_tool"
        arguments = {}

    result = asyncio.run(server._dispatch_tool(None, Params()))
    assert result.is_error is True
    assert result.structured_content["success"] is False
    assert "Unknown tool" in result.structured_content["error"]
    assert json.loads(result.content[0].text)["error"] == result.structured_content["error"]
    jsonschema.validate(result.structured_content, server._PING_OUTPUT_SCHEMA)
