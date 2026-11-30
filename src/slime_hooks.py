"""Plug-ins that make slime's rollouts match the control run. Loaded by slime by import path.

Purpose : two adjustments, through slime's documented extension points (no slime code edited):

  1. `generate` (--custom-generate-function-path src.slime_hooks.generate)
     slime sends only temperature, top_p and top_k to SGLang (slime/rollout/sglang_rollout.py,
     GenerateState.sampling_params). The control run also used min_p 0.0, presence_penalty 1.5
     and repetition_penalty 1.0. This wrapper adds those three from [sampling], checks the other
     three equal [sampling] too, marks the sample as train or eval (for the rollout log), then
     calls slime's own generate. Everything else (token-id prompt, logprobs, abort handling) is
     slime's unchanged code.
     It sends each request straight to one SGLang engine instead of through the router (smoke
     run 3692204r1129103434, 2026-11-29): our image has upstream sglang-router 0.3.2 (slime's
     own image uses an x86-only fork, configs/slime_container.toml). That router parses every
     /generate body into its own typed struct and forwards the re-serialized copy, which has no
     `custom_params` and no `spaces_between_special_tokens` (sglang_router-0.3.2
     src/protocols/sampling_params.rs; src/routers/http/router.rs). Without `custom_params`
     SGLang never returns the top-p token sets that slime needs whenever --rollout-top-p < 1
     (slime/data/batch_builder.py: `assert sample.rollout_top_p_token_ids is not None`), and
     without the second field the answers were decoded unlike the control run's (src/generate.py
     sends spaces_between_special_tokens=False). The engine list comes from the router's
     /workers (slime's own abort() uses the same list); all answers of one question go to the
     same engine (its prefix cache), questions alternate between engines.
     A training answer that still comes back without the top-p token set stops the run at once
     with the reason, instead of after the whole first rollout.

  2. `TextOnlyDataSource` (--data-source-path src.slime_hooks.TextOnlyDataSource)
     Qwen3.5-2B ships an image processor. When slime finds one it assumes prompts are chat-message
     lists (slime/utils/data.py Dataset: `if processor: assert isinstance(prompt, list)`), but our
     prompts are finished strings from src/prompts.build_text: the reinit prompt ends with
     "<analysis>\\n" after the assistant prefix, which a chat template cannot produce. Our prompts
     are text only, so this data source makes slime's processor lookup return None (in the data
     source and in the eval-dataset builder). slime then keeps each prompt string and tokenizes
     it with tokenizer.encode(text, add_special_tokens=False), exactly as src/generate.py did for
     the control run. It is otherwise slime's default RolloutDataSourceWithBuffer, unchanged.

Inputs  : the training config ($GAR_TRAIN_CONFIG, default configs/train_reinit.toml).
Pipeline: slime rollout -> [generate] -> SGLang /generate -> src/reward.py -> GRPO.
Testing : tests/test_slime_hooks.py (with stand-in slime modules; slime is not installed locally).
          On DeltaAI the first generate call prints the exact sampling params it sends (gate G4).
"""
from __future__ import annotations

import copy
import os
import sys
from urllib.parse import urlsplit

from src.train_args import DEFAULT_TRAIN_CONFIG, load_train_config

# Sent to SGLang by slime itself (from slime flags built out of [sampling]): checked here.
CHECKED_KEYS = ("temperature", "top_p", "top_k")
# Not sent by slime: added here from [sampling].
ADDED_KEYS = ("min_p", "presence_penalty", "repetition_penalty")

_CFG = None
_ANNOUNCED = False
_ENGINES = None   # SGLang engine URLs (from the router's /workers), fetched once
# Smoke run only (scripts/deltaai/smoke_train.sh sets it from [smoke] force_max_len_groups): the
# first answer of each of the first N training groups ignores the end-of-text token, so it runs to
# max_new_tokens and step 1 trains on full-length sequences (worst-case memory). Unset = never.
FORCE_ENV = "GAR_SMOKE_FORCE_MAX_LEN_GROUPS"
_FORCED_GROUPS: set = set()


def config() -> dict:
    global _CFG
    if _CFG is None:
        _CFG = load_train_config(os.environ.get("GAR_TRAIN_CONFIG", DEFAULT_TRAIN_CONFIG))
    return _CFG


def control_sampling_params(params: dict, sampling: dict) -> dict:
    """A copy of slime's sampling params with the control run's full sampling. Pure."""
    out = dict(params)
    for key in CHECKED_KEYS:
        if out.get(key) != sampling[key]:
            raise ValueError(f"slime sent {key}={out.get(key)!r}, but [sampling] {key}={sampling[key]!r}")
    for key in ADDED_KEYS:
        if key in out and out[key] != sampling[key]:
            raise ValueError(f"slime sent {key}={out[key]!r}, but [sampling] {key}={sampling[key]!r}")
        out[key] = sampling[key]
    return out


def force_max_length(sample, evaluation: bool) -> bool:
    """True for the first answer of each of the first $GAR_SMOKE_FORCE_MAX_LEN_GROUPS training groups
    (smoke run only); never for validation. One process runs all of slime's rollouts, so a module set works."""
    n = int(os.environ.get(FORCE_ENV, "0") or 0)
    group = getattr(sample, "group_index", None)
    if evaluation or n <= 0 or group is None or group in _FORCED_GROUPS or len(_FORCED_GROUPS) >= n:
        return False
    _FORCED_GROUPS.add(group)
    return True


async def generate(args, sample, sampling_params, evaluation=False):
    """slime's generate, with the control run's sampling. slime passes `evaluation` because
    this function's signature names it (slime/rollout/sglang_rollout.py generate_and_rm)."""
    global _ANNOUNCED
    params = control_sampling_params(sampling_params, config()["sampling"])
    if force_max_length(sample, evaluation):
        params["ignore_eos"] = True   # SGLang sampling param: keep generating to max_new_tokens
        print(f"[slime_hooks] smoke: group {sample.group_index} answer forced to max_new_tokens="
              f"{params.get('max_new_tokens')}", flush=True)
    meta = sample.metadata if isinstance(getattr(sample, "metadata", None), dict) else {}
    meta["_split"] = "eval" if evaluation else "train"   # read by src/reward.py's rollout log
    sample.metadata = meta
    if not _ANNOUNCED:
        shown = {k: params.get(k) for k in CHECKED_KEYS + ADDED_KEYS + ("max_new_tokens",)}
        print(f"[slime_hooks] sampling params sent to SGLang: {shown}", flush=True)
        _ANNOUNCED = True
    from slime.rollout.sglang_rollout import generate as slime_generate  # slime's own function
    url = engine_for(await engine_urls(args), sample)
    out = await slime_generate(direct_args(args, url), sample, params)
    if not evaluation:
        check_top_p_replay(args, out)
    return out


async def engine_urls(args) -> list[str]:
    """The SGLang engines' URLs, sorted, as the router lists them (fetched on the first call).
    slime's abort() reads the same list (get_live_router_workers), so requests and aborts agree."""
    global _ENGINES
    if _ENGINES is None:
        from slime.backends.sglang_utils.server_control import get_live_router_workers
        router = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
        workers = await get_live_router_workers(router, timeout=args.rollout_health_check_timeout)
        urls = sorted(w["url"] for w in workers)
        if not urls:
            raise RuntimeError(f"the router at {router} lists no live SGLang engine")
        _ENGINES = urls
        print(f"[slime_hooks] requests go straight to the SGLang engines {urls} (not through the "
              f"router, which drops custom_params)", flush=True)
    return _ENGINES


def engine_for(urls: list[str], sample) -> str:
    """One engine per question: every answer of a group shares its prompt (prefix cache), and
    consecutive groups alternate. Validation samples have no group: their index decides. Pure."""
    key = getattr(sample, "group_index", None)
    if key is None:
        key = getattr(sample, "index", None) or 0
    return urls[int(key) % len(urls)]


def direct_args(args, url: str):
    """A copy of slime's args whose 'router' address is the engine itself: slime's generate posts
    to http://{sglang_router_ip}:{sglang_router_port}/generate. slime's args are not changed."""
    parts = urlsplit(url)
    if parts.hostname is None or parts.port is None:
        raise ValueError(f"engine URL without host and port: {url!r}")
    out = copy.copy(args)
    out.sglang_router_ip, out.sglang_router_port = parts.hostname, parts.port
    return out


def check_top_p_replay(args, sample) -> None:
    """slime needs SGLang's top-p token set for every trained token whenever --rollout-top-p < 1
    (batch_builder.convert asserts it only after the whole rollout). Fail on the first answer
    instead, with the reason. Aborted or empty answers are never trained, so they are skipped."""
    if getattr(args, "rollout_top_p", 1.0) == 1.0 or isinstance(sample, list):
        return
    status = getattr(sample, "status", None)
    if str(getattr(status, "value", status)).lower() == "aborted" or not getattr(sample, "response_length", 0):
        return
    if getattr(sample, "rollout_top_p_token_ids", None) is None:
        raise RuntimeError(
            "SGLang returned no top-p token set for a training answer (--rollout-top-p "
            f"{args.rollout_top_p} needs it): the request lost custom_params.return_top_p_token_ids "
            "or the image's SGLang lacks slime's sglang-top_p.patch")


# ---------------------------------------------------------------- text-only data source
def _no_processor(*args, **kwargs):
    """Stand-in for slime's load_processor: our prompts never contain images."""
    return None


def use_text_only_prompts() -> list[str]:
    """Make slime's processor lookup return None where datasets and requests are built.
    Returns the module names patched (for the job log)."""
    patched = []
    for name in ("slime.data.data_source", "slime.rollout.sglang_rollout"):
        mod = sys.modules.get(name)
        if mod is None:
            try:
                __import__(name)
                mod = sys.modules[name]
            except ImportError:
                continue
        if hasattr(mod, "load_processor"):
            mod.load_processor = _no_processor
            patched.append(name)
    return patched


try:  # slime is only importable inside the slime container
    from slime.data.data_source import RolloutDataSourceWithBuffer as _Base
except ImportError:  # local tests: a placeholder that explains itself if ever used
    class _Base:  # type: ignore[no-redef]
        def __init__(self, args):
            raise ImportError("slime is not installed: TextOnlyDataSource only runs inside the slime container")


class TextOnlyDataSource(_Base):
    """slime's default data source, with plain-string prompts kept exactly as written."""

    def __init__(self, args):
        if getattr(args, "apply_chat_template", False) or getattr(args, "multimodal_keys", None):
            raise ValueError("TextOnlyDataSource needs plain-text prompts: no --apply-chat-template, "
                             "no --multimodal-keys")
        patched = use_text_only_prompts()
        print(f"[slime_hooks] text-only prompts: processor disabled in {patched}", flush=True)
        super().__init__(args)
        dataset = getattr(self, "dataset", None)
        if dataset is not None:
            bad = sum(not isinstance(s.prompt, str) for s in dataset.origin_samples)
            if bad:
                raise ValueError(f"{bad} prompts are not plain strings")
            print(f"[slime_hooks] {len(dataset.origin_samples)} training prompts loaded as plain text",
                  flush=True)
