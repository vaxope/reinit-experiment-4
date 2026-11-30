"""Unit tests for src/slime_hooks.py. Run: python3 tests/run_all.py

slime is not installed locally, so small stand-in modules imitate the two pieces of slime the
hooks touch: slime.data.data_source (whose Dataset asserts list prompts when a processor exists,
as slime/utils/data.py does) and slime.rollout.sglang_rollout (whose generate receives the final
sampling params). The real thing is exercised on DeltaAI in gate G4.
"""
import asyncio
import importlib
import sys
import types
from types import SimpleNamespace

import src.slime_hooks as hooks

SAMPLING = hooks.config()["sampling"]
# slime's args as the hook reads them (router address, health-check timeout, top-p)
ARGS = SimpleNamespace(sglang_router_ip="127.0.0.1", sglang_router_port=3000,
                       rollout_health_check_timeout=30, rollout_top_p=SAMPLING["top_p"])


def _install_fake_slime(calls):
    ds = types.ModuleType("slime.data.data_source")
    ds.load_processor = lambda *a, **k: "an image processor"

    class Buffer:                       # imitates RolloutDataSourceWithBuffer's dataset build
        def __init__(self, args):
            processor = ds.load_processor(args.hf_checkpoint)
            prompts = ["<|im_start|>user\nQ<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<analysis>\n"]
            if processor:               # slime/utils/data.py: processor => prompt must be a list
                assert all(isinstance(p, list) for p in prompts), "prompt must be a list"
            self.dataset = SimpleNamespace(origin_samples=[SimpleNamespace(prompt=p) for p in prompts])
    ds.RolloutDataSourceWithBuffer = Buffer

    sr = types.ModuleType("slime.rollout.sglang_rollout")
    sr.load_processor = lambda *a, **k: "an image processor"

    async def generate(args, sample, sampling_params):
        # slime posts to http://{sglang_router_ip}:{sglang_router_port}/generate: record where
        calls.append(dict(sampling_params, _url=f"http://{args.sglang_router_ip}:{args.sglang_router_port}"))
        return sample
    sr.generate = generate

    sc = types.ModuleType("slime.backends.sglang_utils.server_control")

    async def get_live_router_workers(router_url, *, timeout):   # the router's /workers, unsorted
        assert router_url == "http://127.0.0.1:3000" and timeout == ARGS.rollout_health_check_timeout
        return [{"id": "b", "url": "http://127.0.0.1:15002"}, {"id": "a", "url": "http://127.0.0.1:15000"}]
    sc.get_live_router_workers = get_live_router_workers
    for name in ("slime", "slime.data", "slime.rollout", "slime.backends", "slime.backends.sglang_utils"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["slime.data.data_source"], sys.modules["slime.rollout.sglang_rollout"] = ds, sr
    sys.modules["slime.backends.sglang_utils.server_control"] = sc


def _remove_fake_slime():
    for name in ("slime.data.data_source", "slime.rollout.sglang_rollout", "slime.backends.sglang_utils.server_control",
                 "slime.backends.sglang_utils", "slime.backends", "slime.data", "slime.rollout", "slime"):
        sys.modules.pop(name, None)
    importlib.reload(hooks)


def slime_params(**over):
    p = {"temperature": SAMPLING["temperature"], "top_p": SAMPLING["top_p"], "top_k": SAMPLING["top_k"],
         "max_new_tokens": 32768, "no_stop_trim": True}
    p.update(over)
    return p


def test_the_three_missing_sampling_values_are_added():
    out = hooks.control_sampling_params(slime_params(), SAMPLING)
    assert out["presence_penalty"] == 1.5 and out["min_p"] == 0.0 and out["repetition_penalty"] == 1.0
    assert out["max_new_tokens"] == 32768 and out["no_stop_trim"] is True   # slime's own keys kept


def test_mismatching_sampling_is_refused():
    for bad in ({"temperature": 0.6}, {"top_p": 1.0}, {"top_k": -1}, {"presence_penalty": 0.0}):
        try:
            hooks.control_sampling_params(slime_params(**bad), SAMPLING)
        except ValueError:
            continue
        raise AssertionError(f"expected refusal for {bad}")


def test_input_params_are_not_modified():
    p = slime_params()
    hooks.control_sampling_params(p, SAMPLING)
    assert "presence_penalty" not in p


def test_generate_sends_control_sampling_and_marks_split():
    calls = []
    _install_fake_slime(calls)
    try:
        importlib.reload(hooks)
        s = SimpleNamespace(metadata={"qid": "syn"})
        asyncio.run(hooks.generate(ARGS, s, slime_params(), evaluation=True))
        assert calls[0]["presence_penalty"] == 1.5 and s.metadata["_split"] == "eval"
        asyncio.run(hooks.generate(ARGS, s, slime_params()))
        assert s.metadata["_split"] == "train"
    finally:
        _remove_fake_slime()


def test_text_only_data_source_keeps_plain_string_prompts():
    calls = []
    _install_fake_slime(calls)
    try:
        # without our data source, slime's dataset build rejects our string prompts
        try:
            sys.modules["slime.data.data_source"].RolloutDataSourceWithBuffer(SimpleNamespace(hf_checkpoint="x"))
            raise AssertionError("the stand-in should reject string prompts while a processor exists")
        except AssertionError as e:
            assert "must be a list" in str(e)
        importlib.reload(hooks)
        src = hooks.TextOnlyDataSource(SimpleNamespace(hf_checkpoint="x", apply_chat_template=False, multimodal_keys=None))
        assert src.dataset.origin_samples[0].prompt.endswith("<analysis>\n")
        assert sys.modules["slime.rollout.sglang_rollout"].load_processor() is None   # eval builder too
    finally:
        _remove_fake_slime()


def test_chat_template_or_images_are_refused():
    calls = []
    _install_fake_slime(calls)
    try:
        importlib.reload(hooks)
        for args in (SimpleNamespace(hf_checkpoint="x", apply_chat_template=True, multimodal_keys=None),
                     SimpleNamespace(hf_checkpoint="x", apply_chat_template=False, multimodal_keys={"image": "img"})):
            try:
                hooks.TextOnlyDataSource(args)
            except ValueError:
                continue
            raise AssertionError("expected refusal")
    finally:
        _remove_fake_slime()


def test_smoke_forces_full_length_only_for_the_first_answer_of_the_first_groups():
    """[smoke] force_max_len_groups via $GAR_SMOKE_FORCE_MAX_LEN_GROUPS: worst-case memory test."""
    import os
    calls = []
    _install_fake_slime(calls)
    old = os.environ.get(hooks.FORCE_ENV)
    try:
        importlib.reload(hooks)
        os.environ[hooks.FORCE_ENV] = "2"
        def s(g):
            return SimpleNamespace(metadata={}, group_index=g)
        for g in (0, 0, 1, 1, 2):               # two answers of groups 0 and 1, one of group 2
            asyncio.run(hooks.generate(ARGS, s(g), slime_params()))
        asyncio.run(hooks.generate(ARGS, s(5), slime_params(), evaluation=True))   # validation: never
        forced = [c.get("ignore_eos", False) for c in calls]
        assert forced == [True, False, True, False, False, False], forced
        assert all(c["max_new_tokens"] == 32768 for c in calls)
    finally:
        if old is None:
            os.environ.pop(hooks.FORCE_ENV, None)
        else:
            os.environ[hooks.FORCE_ENV] = old
        _remove_fake_slime()


def test_no_forcing_without_the_smoke_variable():
    import os
    assert os.environ.get(hooks.FORCE_ENV) is None
    importlib.reload(hooks)
    assert hooks.force_max_length(SimpleNamespace(group_index=0), evaluation=False) is False


def test_requests_go_straight_to_one_engine_per_question():
    """Smoke run 3692204r1129103434: upstream sglang-router 0.3.2 drops custom_params (and
    spaces_between_special_tokens), so the hook posts to the engines the router lists."""
    calls = []
    _install_fake_slime(calls)
    try:
        importlib.reload(hooks)
        for g in (0, 0, 1, 1, 2):
            asyncio.run(hooks.generate(ARGS, SimpleNamespace(metadata={}, group_index=g, response_length=0), slime_params()))
        urls = [c["_url"] for c in calls]
        assert urls == ["http://127.0.0.1:15000"] * 2 + ["http://127.0.0.1:15002"] * 2 + ["http://127.0.0.1:15000"], urls
        assert ARGS.sglang_router_port == 3000          # slime's own args are never changed
        # the sampling params reach slime's generate unchanged, custom_params included
        p = slime_params(custom_params={"return_top_p_token_ids": True})
        asyncio.run(hooks.generate(ARGS, SimpleNamespace(metadata={}, group_index=0, response_length=0), p))
        assert calls[-1]["custom_params"] == {"return_top_p_token_ids": True}
        # validation samples have no group: their index decides
        assert hooks.engine_for(["u0", "u1"], SimpleNamespace(group_index=None, index=3)) == "u1"
    finally:
        _remove_fake_slime()


def test_direct_args_needs_host_and_port():
    a = hooks.direct_args(ARGS, "http://127.0.0.1:15002")
    assert (a.sglang_router_ip, a.sglang_router_port) == ("127.0.0.1", 15002) and ARGS.sglang_router_port == 3000
    try:
        hooks.direct_args(ARGS, "http://127.0.0.1")
    except ValueError:
        return
    raise AssertionError("expected refusal")


def test_training_answer_without_top_p_set_stops_at_once():
    ok = SimpleNamespace(status=SimpleNamespace(value="completed"), response_length=5, rollout_top_p_token_ids=[1])
    missing = SimpleNamespace(status=SimpleNamespace(value="completed"), response_length=5, rollout_top_p_token_ids=None)
    aborted = SimpleNamespace(status=SimpleNamespace(value="aborted"), response_length=5, rollout_top_p_token_ids=None)
    empty = SimpleNamespace(status=SimpleNamespace(value="completed"), response_length=0, rollout_top_p_token_ids=None)
    hooks.check_top_p_replay(ARGS, ok)
    hooks.check_top_p_replay(ARGS, aborted)
    hooks.check_top_p_replay(ARGS, empty)
    hooks.check_top_p_replay(SimpleNamespace(rollout_top_p=1.0), missing)   # top-p 1: slime needs no set
    try:
        hooks.check_top_p_replay(ARGS, missing)
    except RuntimeError as e:
        assert "top-p token set" in str(e)
    else:
        raise AssertionError("expected RuntimeError")
    # through generate: a training answer without the set fails, a validation answer does not
    calls = []
    _install_fake_slime(calls)
    try:
        importlib.reload(hooks)
        def s():
            return SimpleNamespace(metadata={}, group_index=0, status=SimpleNamespace(value="completed"),
                                   response_length=5, rollout_top_p_token_ids=None)
        asyncio.run(hooks.generate(ARGS, s(), slime_params(), evaluation=True))
        try:
            asyncio.run(hooks.generate(ARGS, s(), slime_params()))
        except RuntimeError:
            pass
        else:
            raise AssertionError("expected RuntimeError")
    finally:
        _remove_fake_slime()
