"""Unit tests for src/prompts.py (component 2). Run: python3 tests/run_all.py"""
from src import prompts
from src.config import load_config

Q, CORRECT, WRONG = "Which is largest?", "5", ["2", "3", "1"]
SALT = "test-salt"


def test_think_prefix_is_open_block():
    t = prompts.build_text("think", Q, ["a", "b", "c", "d"])
    assert t.endswith("<|im_start|>assistant\n<think>\n")


def test_default_prefix_is_closed_empty_block():
    t = prompts.build_text("default", Q, ["a", "b", "c", "d"])
    assert t.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


def test_modes_differ_only_in_assistant_prefix():
    opts = ["a", "b", "c", "d"]
    think, default = prompts.build_text("think", Q, opts), prompts.build_text("default", Q, opts)
    common = "<|im_start|>user\n" + prompts.user_text(Q, opts) + "<|im_end|>\n<|im_start|>assistant\n"
    assert think == common + "<think>\n" and default == common + "<think>\n\n</think>\n\n"


def _filled(template_part):
    """A piece of a .format template as it appears in the built prompt ({{ -> {, }} -> })."""
    return template_part.replace("{{", "{").replace("}}", "}")


def test_user_text_layout():
    # Few-shot prompts (partner, final 2026-11-28, branch few_shot_examples @ 72134dc): task line,
    # the short-reasoning instruction, the examples, then the question block and the answer
    # instruction last, as before.
    u = prompts.user_text(Q, ["w", "x", "y", "z"])
    assert u == ("Answer the following multiple-choice question.\n\n"
                 "Briefly explain the key calculation or scientific principle in 1-2 lines before "
                 "giving your final answer. Do not respond with only a bare answer letter.\n\n"
                 "Use these examples as a guide to the expected concise reasoning and final-answer format.\n\n"
                 + _filled(prompts.FEW_SHOT_EXAMPLES)
                 + "Now answer the following question.\n\n"
                 "Question: Which is largest?\n\nA) w\nB) x\nC) y\nD) z\n\n"
                 'Please show your choice in the `answer` field with only the choice letter, '
                 'e.g., `"answer": "C"`.')


def test_every_few_shot_example_is_read_by_the_answer_extractor():
    """Each example ends in an answer the official rule (v3) reads, and in reinit after a closed
    </analysis>: the examples must show a format that scores, or they teach the wrong one."""
    from src import extract
    for mode, examples in (("default", prompts.FEW_SHOT_EXAMPLES), ("reinit", prompts.REINIT_FEW_SHOT_EXAMPLES)):
        blocks = [b for b in _filled(examples).split("\n\n") if b.strip()]
        assert len(blocks) == 3, mode
        for b in blocks:
            if mode == "reinit":
                assert b.count("</analysis>") == 1
                response = b[b.index("<analysis>\n") + len("<analysis>\n"):]   # what follows the prefix
            else:
                response = b.split("Example response:\n", 1)[1]
            got = extract.extract_answer(response, mode)
            assert got["letter"] in ("A", "B", "C", "D") and got["n_strict_fields"] == 1, (mode, b[:40])


def test_format_instruction_is_qwen_verbatim():
    # Model card README @ 15852e8c, line 983 (Best Practices 3, "Standardize Output Format").
    assert prompts.MCQ_FORMAT_INSTRUCTION == (
        'Please show your choice in the `answer` field with only the choice letter, e.g., `"answer": "C"`.')


def test_braces_in_question_are_kept():
    assert "\\frac{1}{2}" in prompts.user_text("Compute \\frac{1}{2}", ["a", "b", "c", "d"])


def test_shuffle_is_deterministic():
    a = prompts.shuffle_options("q1", 0, CORRECT, WRONG, SALT)
    assert a == prompts.shuffle_options("q1", 0, CORRECT, WRONG, SALT)


def test_gold_points_at_correct_answer_for_many_seeds():
    for i in range(200):
        opts, gold, order = prompts.shuffle_options(f"q{i}", i % 4, CORRECT, WRONG, SALT)
        assert opts["ABCD".index(gold)] == CORRECT
        assert sorted(order) == [0, 1, 2, 3] and opts[order.index(0)] == CORRECT


def test_gold_positions_are_roughly_uniform():
    # A biased shuffle would make "always answer A" a winning strategy.
    golds = [prompts.shuffle_options(f"q{i}", 0, CORRECT, WRONG, SALT)[1] for i in range(4000)]
    for L in "ABCD":
        assert 850 < golds.count(L) < 1150, (L, golds.count(L))


def test_salt_and_sample_change_the_shuffle():
    base = [prompts.shuffle_options(f"q{i}", 0, CORRECT, WRONG, SALT)[2] for i in range(50)]
    other_salt = [prompts.shuffle_options(f"q{i}", 0, CORRECT, WRONG, "x")[2] for i in range(50)]
    other_sample = [prompts.shuffle_options(f"q{i}", 1, CORRECT, WRONG, SALT)[2] for i in range(50)]
    assert base != other_salt and base != other_sample


def test_unknown_mode_rejected():
    try:
        prompts.build_text("nothink", Q, ["a", "b", "c", "d"])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_config_modes_match_module():
    assert tuple(load_config()["prompt"]["modes"]) == prompts.MODES


def test_template_parity_with_real_tokenizer():
    """Milestone 3. Skipped unless `transformers` is installed and the tokenizer files
    for the pinned revision can be loaded (local cache or network)."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return "SKIP: transformers not installed"
    cfg = load_config()
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])
    opts, _, _ = prompts.shuffle_options("q1", 0, CORRECT, WRONG, SALT)
    for mode in prompts.MODES:
        rep = prompts.check_against_tokenizer(tok, mode, Q, opts)
        assert rep["match"] and rep["ids_match"], rep


def test_reinit_prefix_is_thinking_off_plus_open_analysis():
    t = prompts.build_text("reinit", Q, ["a", "b", "c", "d"])
    assert t.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n<analysis>\n")
    assert prompts.official_suffix("reinit") == "<analysis>\n"
    assert prompts.official_suffix("think") == prompts.official_suffix("default") == ""
    assert prompts.enable_thinking("reinit") is False


def test_reinit_has_system_persona_and_others_do_not():
    opts = ["a", "b", "c", "d"]
    r = prompts.build_text("reinit", Q, opts)
    assert r.startswith("<|im_start|>system\n" + prompts.REINIT_SYSTEM_PROMPT + "<|im_end|>\n<|im_start|>user\n")
    for m in ("think", "default"):
        assert prompts.build_text(m, Q, opts).startswith("<|im_start|>user\n")
        assert prompts.system_text(m) is None
    assert [m["role"] for m in prompts.build_messages(Q, opts, "reinit")] == ["system", "user"]


def test_reinit_user_text_shares_question_block_and_answer_instruction():
    opts = ["w", "x", "y", "z"]
    shared = "Question: Which is largest?\n\nA) w\nB) x\nC) y\nD) z\n\n" + prompts.MCQ_FORMAT_INSTRUCTION
    assert prompts.user_text(Q, opts, "reinit").endswith(shared)
    assert prompts.user_text(Q, opts, "think").endswith(shared)
    u = prompts.user_text(Q, opts, "reinit")
    # the reworded reinit instructions (2026-11-27): continue the opened block, close it once,
    # answer only after it; then the reinit examples, then the shared question block
    assert "Continue writing inside the <analysis> block that has already been opened for you." in u
    assert "generate the closing tag </analysis> exactly once" in u
    assert "Put the final answer only after </analysis>." in u
    assert _filled(prompts.REINIT_FEW_SHOT_EXAMPLES) + "Now solve the following question.\n\n" + shared in u
    assert "\u201c" not in u and "\u201d" not in u  # no curly quotes anywhere


def test_tokens_through_finds_first_completion():
    # fake tokenizer: each id is one character of the text
    text = "abc</analysis>xyz</analysis>"
    ids = list(range(len(text)))
    decode = lambda xs: "".join(text[i] for i in xs)
    assert prompts.tokens_through(decode, ids, "</analysis>") == len("abc</analysis>")
    assert prompts.tokens_through(decode, ids[:5], "</analysis>") is None
    assert prompts.tokens_through(decode, [], "</analysis>") is None


def test_config_rejects_unknown_or_duplicate_modes():
    import tempfile
    from pathlib import Path
    from src.config import DEFAULT_CONFIG
    text = DEFAULT_CONFIG.read_text()
    line = 'modes = ["think", "default", "reinit"]'
    assert line in text
    for bad in ('modes = ["think", "nothink"]', 'modes = ["think", "think"]', "modes = []"):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.toml"
            p.write_text(text.replace(line, bad))
            try:
                load_config(p)
            except ValueError:
                continue
            raise AssertionError(f"accepted {bad}")
