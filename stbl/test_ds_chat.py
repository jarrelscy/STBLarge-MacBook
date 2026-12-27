"""DeepSeek-V4.1's chat format (models/deepseek_v41/chat.py, tools.py) against the checkpoint's own encoding/encoding.py: the
reasoning efforts as encode_messages renders them; the histories serve.py keeps a checkpoint at, each the start of its prompt and
of every later prompt of the conversation (as text, and as ids with the checkpoint's tokenizer.json); the tool calls of a growing
completion. Then serve.py on test_serve.py's stand-in library with this encoding: requests with each effort, Anthropic's
output_config.effort, a conversation resumed at its history checkpoints and at a message checkpoint, streamed tool calls.

No GPU, no weights, no port. Each check prints PASS / FAIL; a counter-example (the earlier code or a broken variant) must make its
check fail ("caught"). Exit status 0 only when every check passes and every counter-example is caught.
usage: test_ds_chat.py [CHECKPOINT_DIR]   (encoding/encoding.py, tokenizer.json; default STBL_DS or ~/models/DeepSeek-V4.1-Flash-1214)
"""

import contextlib
from array import array
import importlib.util
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_serve as T  # noqa: E402  (its stand-in library, say / caught)

say, caught = T.say, T.caught
CKPT = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(os.environ.get("STBL_DS", "~/models/DeepSeek-V4.1-Flash-1214"))


def load(name):
    spec = importlib.util.spec_from_file_location(f"ds_{name}", os.path.join(HERE, "models", "deepseek_v41", name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C, TL = load("chat"), load("tools")
chat = C.Chat(CKPT)
tools = TL.Tools(chat)
E = chat.E
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "the weather of a city",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}},
         {"type": "function", "function": {"name": "ns::lookup", "description": "a namespaced tool", "parameters": {"type": "object"}}}]
SYS = {"role": "system", "content": "You are a careful assistant. Answer briefly."}


def u(t):
    return {"role": "user", "content": t}


def a(t, r=None, calls=None):
    m = {"role": "assistant", "content": t}
    if r is not None:
        m["reasoning_content"] = r
    if calls:
        m["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(x)}} for i, (n, x) in enumerate(calls)]
    return m


def tool(i, t):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": t}


CALLS = [("get_weather", {"city": "Paris", "days": 3}), ("ns::lookup", {"q": "x"})]
CONVS = {
    "plain": [SYS, u("first question"), a("first answer", "thought one"), u("second"), a("second answer", "thought two"), u("third")],
    "no_system": [u("hello"), a("hi there", "greet"), u("and now?")],
    "tools": [{**SYS, "tools": TOOLS}, u("weather in Paris?"), a("Let me look.", "need the tool", CALLS), tool(0, "sunny"), tool(1, "found"),
              a("It is sunny.", "read the results"), u("tomorrow?")],
    "mid_system": [SYS, u("one"), a("ans one", "r1"), {"role": "system", "content": "be terse"}, u("two")],
}
MODES = ["chat", "thinking", "thinking:low", "thinking:high", "thinking:max", "thinking:60"]


def official(msgs, mode):
    """encode_messages with the mode's effort ("thinking:<effort>": reasoning_effort, digits as an integer)."""
    base, _, eff = mode.partition(":")
    eff = int(eff) if eff.isdigit() else eff or None
    return E.encode_messages(msgs, thinking_mode=base, **({"reasoning_effort": eff} if eff is not None else {}))


def prompts(conv):
    """The prompts of a conversation: its messages up to each user (or tool-result) message that an answer follows."""
    return [conv[:j + 1] for j, m in enumerate(conv) if m["role"] in ("user", "tool") and (j + 1 == len(conv) or conv[j + 1]["role"] == "assistant")]


def check_efforts():
    rows, bad = [], []
    for name, conv in CONVS.items():
        for mode in MODES:
            ok = all(chat.encode(p, mode) == official(p, mode) for p in prompts(conv))
            rows.append(f"{name} {mode}")
            bad += [] if ok else [f"{name} {mode}"]
    say("effort.as_official", not bad, f"{len(rows)} cases; differ: {bad}")
    p = CONVS["plain"]
    levels = {mode: chat.encode(p, mode).count(f"Reasoning Effort: {n} ") for mode, n in
              (("thinking", 75), ("thinking:low", 50), ("thinking:high", 75), ("thinking:max", 100), ("thinking:60", 60))}
    say("effort.rendered", all(v == 1 for v in levels.values()) and "Reasoning Effort" not in chat.encode(p, "chat")
        and chat.encode(p, "thinking") == E.encode_messages(p, thinking_mode="thinking"), f"{levels}")
    errs = {}
    for mode in ("thinking:medium", "thinking:0", "thinking:101", "thinking:", "chat:low", "thinking:-5", "nothing"):
        try:
            chat.encode(p, mode)
            errs[mode] = "rendered"
        except ValueError as e:
            errs[mode] = f"ValueError {str(e)[:40]}"
        except Exception as e:  # noqa: BLE001
            errs[mode] = type(e).__name__
    say("effort.bad_values", all(v.startswith("ValueError") for v in errs.values()), f"{errs}")
    try:  # the reproduction: the earlier chat.py passed the engine's "thinking:<effort>" to encode_messages as its thinking_mode
        E.encode_messages(p, thinking_mode="thinking:low")
        old = "rendered"
    except AssertionError as e:
        old = f"AssertionError {e}"
    caught("effort.earlier_passes_level_as_mode", old.startswith("AssertionError"), old)


def check_parse():
    done = "plan it" + E.thinking_end_token + "The answer." + E.eos_token
    same = {m: tools.parse(done, m) == tools.parse(done, "thinking") for m in ("thinking:low", "thinking:max", "thinking:60")}
    say("parse.levels_as_thinking", all(same.values()) and tools.parse(done, "thinking")["reasoning_content"] == "plan it", f"{same}")
    try:
        r = E.parse_message_from_completion_text(done, "thinking:low")  # counter-example: the level passed on as the mode
        old = r["reasoning_content"] == "plan it"
    except AssertionError:
        old = False
    caught("parse.earlier_level_as_mode", not old, "the encoder reads thinking:low as not thinking")


def ids_of():
    path = os.path.join(CKPT, "tokenizer.json")
    if not os.path.isfile(path):
        return None
    from tokenizers import Tokenizer
    t = Tokenizer.from_file(path)
    return lambda s: t.encode(s, add_special_tokens=True).ids


def check_history():
    ids = ids_of()
    rows, bad, bad_ids, none = 0, [], [], []
    for name, conv in CONVS.items():
        for mode in MODES:
            texts = [chat.encode(p, mode) for p in prompts(conv)]
            tids = [ids(t) for t in texts] if ids else None
            for j in range(1, len(conv) + 1):
                h = chat.history(conv[:j], mode)
                later = [k for k, p in enumerate(prompts(conv)) if len(p) >= j]
                if h is None:
                    none.append((name, mode, j)) if any(m["role"] == "user" for m in conv[:j]) else None
                    continue
                rows += 1
                if not all(texts[k].startswith(h) and len(texts[k]) > len(h) for k in later):
                    bad.append((name, mode, j))
                if ids and not (j < len(conv) and conv[j]["role"] == "tool" == conv[j - 1]["role"]):  # (within a run of tool results:
                    hi = ids(h)  # one user message to the encoder, the next result joined to it as text; serve takes no checkpoint there)
                    if not all(tids[k][:len(hi)] == hi for k in later):
                        bad_ids.append((name, mode, j))
    say("history.starts_every_later_prompt", rows > 0 and not bad and not none,
        f"{rows} histories (every boundary after a user message), not the start of a later prompt: {bad[:4]}; none: {none[:4]}")
    say("history.ids", ids is not None and not bad_ids, "no tokenizer.json" if ids is None else f"tokenized: not a prefix {bad_ids[:4]}")
    # counter-examples: the prompt itself (its generation prompt kept), and an answer's history as the encoder renders it
    # without a later message (the thinking mode keeps that answer's reasoning, which a later prompt drops)
    p = CONVS["plain"]
    gen = chat.encode(p[:2], "thinking")
    caught("history.with_generation_prompt", not chat.encode(p[:4], "thinking").startswith(gen), "the prompt's <think> is not in the next one")
    caught("history.answer_as_rendered_alone", not chat.encode(p[:4], "thinking").startswith(E.encode_messages(p[:3], thinking_mode="thinking")),
           "the answer's reasoning is dropped later")


# ---- a tool loop is one turn: tool results and the <system-reminder> text after them (Claude Code's)
def check_tool_loop():
    import serve
    ids = ids_of()
    say("loop.reminder_only", all(C.reminder_only(t) for t in ("<system-reminder>Keep going.</system-reminder>",
                                                               "  <system-reminder>\nŁódź\n</system-reminder>\n\n<system-reminder>b</system-reminder> "))
        and not any(C.reminder_only(t) for t in ("", "  \n", "What does it return?", "x <system-reminder>a</system-reminder>",
                                                 "<system-reminder>a</system-reminder> tail", "<system-reminder>unclosed",
                                                 "<system-reminder>a <system-reminder>b</system-reminder>", "</system-reminder>")),
        "reminder blocks and white space only; not blank, unclosed, nested or with other text")
    th = {"type": "enabled", "budget_tokens": 1000}
    base = [u("old question"), {"role": "assistant", "content": [{"type": "thinking", "thinking": "r0"}, {"type": "text", "text": "old answer"}]},
            u("list and read files")]
    t2 = base + [{"role": "assistant", "content": [{"type": "thinking", "thinking": "r1 call ls"}, {"type": "tool_use", "id": "toolu_1", "name": "ls", "input": {}}]},
                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "a.py\nb.py"},
                                              {"type": "text", "text": "<system-reminder>Keep going.</system-reminder>"}]}]
    t3 = t2 + [{"role": "assistant", "content": [{"type": "thinking", "thinking": "r2 inspect a.py"},
                                                 {"type": "tool_use", "id": "toolu_2", "name": "read", "input": {"path": "a.py"}}]},
               {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_2", "content": "print(1)"},
                                            {"type": "text", "text": "x-anthropic-billing-header: cc=1\n\n"},
                                            {"type": "text", "text": "<system-reminder>R1</system-reminder>\n\n<system-reminder>R2</system-reminder>"}]}]

    def enc(msgs, ch=chat, system=None):
        m, tl = serve.anthropic_messages({"messages": msgs, "thinking": th, **({"system": system} if system else {})})
        return ch.encode(m, "thinking")
    p1, p2, p3 = enc(base), enc(t2), enc(t3)
    U, A = E.USER_SP_TOKEN, E.ASSISTANT_SP_TOKEN
    cont = p2.startswith(p1) and p3.startswith(p2)
    cont_ids = ids is None or (lambda a, b, c: b[:len(a)] == a and c[:len(b)] == b)(*[chat.prompt_ids(p) for p in (p1, p2, p3)])
    say("loop.prefix_kept", cont and cont_ids and "r0" not in p3 and f"{A}<think>r1 call ls</think>" in p3 and f"{A}<think>r2 inspect a.py</think>" in p3,
        f"each prompt starts the next one (text {cont}, ids {cont_ids}); the tool calls' reasoning kept, the earlier turn's dropped")
    say("loop.one_user_block", f"{U}<tool_result>a.py\nb.py</tool_result>\n\n<system-reminder>Keep going.</system-reminder>{A}<think>" in p2
        and p2.count(U) == 3 and "billing" not in p3, "the results and the reminder in one <｜User｜> block, outside </tool_result>")
    # real text with the results (or a reminder alone, no results) starts a turn as the official encoder has it
    real = t2[:-1] + [{"role": "user", "content": t2[-1]["content"] + [{"type": "text", "text": "and what is in b.py?"}]}]
    alone = t2 + [{"role": "assistant", "content": [{"type": "thinking", "thinking": "r2"}, {"type": "text", "text": "done"}]},
                  u("<system-reminder>standalone</system-reminder>")]
    sp = sys.modules.pop("encoding", None)
    sys.path.insert(0, os.path.join(CKPT, "encoding"))
    try:
        import encoding as official_E  # the checkpoint's encoder as it is
    finally:
        sys.path.pop(0)
        if sp is not None:
            sys.modules["encoding"] = sp
    official_chat = type("OfficialChat", (), {"encode": lambda self, m, mode: official_E.encode_messages(m, thinking_mode=mode)})()
    same = [enc(x) == enc(x, official_chat) for x in (base, real, alone)]
    say("loop.real_text_new_turn", all(same) and "r1 call ls" not in enc(real), f"as the official encoder: {same}")
    # OpenAI form: tool messages, then a user message of reminders
    oai = [u("list files"), a("", "r1 openai", [("ls", {})]), tool(0, "a.py"), u("<system-reminder>Continue.</system-reminder>")]
    po = chat.encode(oai, "thinking")
    say("loop.openai_form", f"{A}<think>r1 openai</think>" in po and po.count(U) == 2, "the reminder joins the tool result's <｜User｜> block")
    # the billing header line is not in the prompt: two requests with another cch share their prompt
    sysb = lambda cch: [{"type": "text", "text": f"x-anthropic-billing-header: cc_version=2.1.0; cch={cch};"},  # noqa: E731
                        {"type": "text", "text": "You are Claude Code."}, {"type": "text", "text": "\nMore rules.\nx-anthropic-billing-header: k=v\nEnd."}]
    pa, pb = enc(base, system=sysb("aaaa")), enc(base, system=sysb("bbbb"))
    say("loop.billing_header", pa == pb and "billing" not in pa and "You are Claude Code.\nMore rules.\nEnd." in pa
        and serve.strip_billing("a\r\nb\r\n") == "a\r\nb\r\n" and serve.strip_billing("x-anthropic-billing-header: k\nReal") == "Real",
        "stripped from the system prompt; other lines as they are")
    # counter-examples: the official turn rule drops r1 (the prompt no longer starts with the one before)
    o1, o2 = enc(base, official_chat), enc(t2, official_chat)
    caught("loop.official_rule_breaks_prefix", not o2.startswith(o1) and "r1 call ls" not in o2, "the reminder counted as the user's turn")
    keep = serve.without_billing
    serve.without_billing = lambda c: c
    try:
        caught("loop.billing_kept_differs", enc(base, system=sysb("aaaa")) != enc(base, system=sysb("bbbb")), "the cch value in the prompt")
    finally:
        serve.without_billing = keep


# ---- a growing completion's tool calls: what serve.Streamer sends of them is the start of the final message's arguments
def targets(calls):
    """serve.Streamer.tool_deltas's text of each call so far."""
    out = []
    for c in calls or []:
        items = [f"{json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}" for k, v in c["params"]]
        if c.get("open"):
            items.append(f"{json.dumps(c['open'][0], ensure_ascii=False)}: {json.dumps(c['open'][1], ensure_ascii=False)[:-1]}")
        out.append((c["name"], ("{" + ", ".join(items) if items else "") + ("}" if c["closed"] and items else "{}" if c["closed"] else "")))
    return out


def completion(mode, msg):
    """The model's text for an answer msg: the encoder's own rendering of it."""
    return E.render_message(1, [u("q"), msg], thinking_mode=mode, drop_thinking=False)


VALUES = {"city": "Paris 中文\nnext \"line\"", "n": 3, "x": 2.5, "ok": True, "none": None, "list": [1, "a", {"b": False}], "obj": {"k": [1, 2]}}


def stream_rows(st, text):
    """(each call's streamed text is the start of the final one, the final calls were streamed whole, prefixes that streamed)"""
    final = tools.parse(text, "thinking" if E.thinking_end_token in text else "chat")["tool_calls"]
    want = [(c["function"]["name"], c["function"]["arguments"]) for c in final]
    ok, grew, last = True, 0, None
    for n in range(1, len(text) + 1):
        got = targets(st(text[:n]))
        ok &= len(got) <= len(want) and all(w[0] == g[0] and w[1].startswith(g[1]) for g, w in zip(got, want))
        grew += got != last
        last = got
    return ok, last == want, grew, want


def check_stream():
    cases = {"one_call": a("Let me check.", "need it", [("get_weather", VALUES)]),
             "two_calls": a("", "both", CALLS + [("get_weather", {})]),
             "no_content": a("", None, [("get_weather", {"city": "Rome"})])}
    rows, bad = [], []
    for name, msg in cases.items():
        for mode in ("chat", "thinking"):
            text = completion(mode, msg)
            ok, whole, grew, want = stream_rows(tools.stream_calls, text)
            rows.append(f"{name} {mode} {len(want)} calls {grew} steps")
            bad += [] if ok and whole and grew > 2 * len(want) else [f"{name} {mode} ok {ok} whole {whole} steps {grew}"]
    say("stream.prefix_of_final", not bad, "; ".join(rows) + ("; BAD " + "; ".join(bad) if bad else ""))
    # a value not written as its JSON (no space after the colon): streamed up to it, the rest with the final message
    text = completion("chat", a("", None, [("get_weather", VALUES)]))
    odd = text.replace(json.dumps(VALUES["obj"], ensure_ascii=False), '{"k":[1,2]}')
    ok, whole, grew, want = stream_rows(tools.stream_calls, odd)
    got = targets(tools.stream_calls(odd))
    say("stream.as_written_only", odd != text and ok and not whole and '"obj"' not in got[0][1] and '{"k":[1,2]}' in want[0][1],
        f"streamed {got[0][1][-30:]!r}; final ends {want[0][1][-30:]!r}")

    class Same(str):  # counter-example: a value streamed as its JSON whatever was written
        def __ne__(self, o):
            return False
    real = TL.json.dumps
    TL.json.dumps = lambda *x, **k: Same("")
    try:
        bad_ok = stream_rows(tools.stream_calls, odd)[0]
    finally:
        TL.json.dumps = real
    caught("stream.json_whatever_written", not bad_ok, "the streamed text left the final one")
    # counter-example: a parameter the parser refuses (a duplicate name) streams nothing more
    dup = text.replace("</｜DSML｜ invoke>", '<｜DSML｜ parameter name="n" string="false">4</｜DSML｜ parameter>\n</｜DSML｜ invoke>', 1)
    sc = tools.stream_calls(dup)
    refused = T.run(lambda: tools.parse(dup, "chat"))
    say("stream.refused_stops", isinstance(refused, str) and sc and not sc[0]["closed"] and [k for k, _ in sc[0]["params"]].count("n") == 1,
        f"the parser: {refused if isinstance(refused, str) else 'took it'}; streamed {[k for k, _ in sc[0]['params']] if sc else sc}")


# ---- serve.py with this encoding (test_serve's stand-in library; the stand-in tokenizer with DeepSeek's special strings)
DS_SPECIALS = [E.bos_token, E.eos_token, E.USER_SP_TOKEN, E.ASSISTANT_SP_TOKEN, E.SYSTEM_SP_TOKEN, E.thinking_start_token, E.thinking_end_token,
               E.dsml_token, E.LATEST_REMINDER_SP_TOKEN]


def standin():
    d = os.path.join(tempfile.mkdtemp(prefix="stbl-test-ds-"), "deepseek_v41")
    os.makedirs(os.path.join(d, "encoding"))
    json.dump({"model_type": "deepseek_v41"}, open(os.path.join(d, "config.json"), "w"))
    shutil.copy(os.path.join(CKPT, "encoding", "encoding.py"), os.path.join(d, "encoding", "encoding.py"))
    sys.modules.pop("encoding", None)
    return d


def check_serve():
    import serve
    d = standin()
    with T.special_tokens(DS_SPECIALS, (1,)):
        e = T.make_engine(d)
        texts, real_enc = [], serve.Engine.enc
        serve.Engine.enc = lambda self, msgs, think: (lambda t: (texts.append(t), t)[1])(real_enc(self, msgs, think))
        res = {}
        try:
            for eff in (None, "low", "high", "max", "60", "medium"):
                texts.clear()
                req = {"messages": [SYS, u("count to three")], "max_tokens": 6, **({"reasoning_effort": eff} if eff else {"chat_template_kwargs": {"enable_thinking": True}})}
                r = T.run(lambda: T.chat(e, req))
                res[eff] = (r if isinstance(r, str) else "ok", next((t.split("Reasoning Effort: ")[1].split(" ")[0] for t in texts if "Reasoning Effort: " in t), None))
        finally:
            serve.Engine.enc = real_enc
        want = {None: ("ok", "75"), "low": ("ok", "50"), "high": ("ok", "75"), "max": ("ok", "100"), "60": ("ok", "60")}
        say("serve.reasoning_effort", all(res[k] == v for k, v in want.items()) and res["medium"][0].startswith("ValueError"), f"{res}")
        old = Earlier(e, True)  # the reproduction on serve: the earlier chat.py
        r = T.run(lambda: T.chat(e, {"messages": [SYS, u("count")], "max_tokens": 6, "reasoning_effort": "low"}))
        old.undo()
        caught("serve.earlier_effort_not_a_400", isinstance(r, str) and not r.startswith("ValueError"), f"{r[:80] if isinstance(r, str) else r}")
        # Anthropic's output_config.effort: the encoding's level of that name, else the next higher, else its highest
        got = [serve.anthropic_request(e, {"messages": [u("x")], "max_tokens": 4, "thinking": {"type": "adaptive"}, "output_config": {"effort": x}})[1]
               for x in serve.ANTHROPIC_EFFORTS]
        levels = tuple(sorted(E.REASONING_EFFORT_MAPPINGS, key=serve.ANTHROPIC_EFFORTS.index))
        say("serve.anthropic_effort", got == ["thinking:low", "thinking:high", "thinking:high", "thinking:max", "thinking:max"]
            and serve.TEMPLATE_EFFORTS["deepseek_v41"][0] == levels, f"{got}; the encoding's levels {levels}")
        check_resume(d)
        check_marks(d)
        check_streamer(d)
        check_control_tokens(d)
        check_anthropic_stream(d)
        check_prompt_end(d)


class Earlier:
    """Engine e's chat.py as before (a counter-example): no history(); encode (old_encode) passing the thinking_mode on as is."""

    def __init__(self, e, old_encode=False):
        self.e, self.c, self.old_encode = e, e.E.chat, old_encode
        e.E.chat = self

    def encode(self, msgs, thinking_mode="chat"):
        return self.c.E.encode_messages(msgs, thinking_mode=thinking_mode) if self.old_encode else self.c.encode(msgs, thinking_mode)

    def __getattr__(self, name):
        if name == "history":
            raise AttributeError(name)
        return getattr(self.c, name)

    def undo(self):
        self.e.E.chat = self.c


def converse(e, turns, sid):
    """A named conversation: each request the messages so far, the answers sent back as the parsed messages (reasoning
    included, which the encoder drops in the thinking mode). (how, held at the answer's start, out) per turn."""
    msgs, rows = [], []
    for text, extra, scr in turns:
        msgs = msgs + [u(text)]
        e.model.script = scr
        out, st, held, back = T.held_turn(e, {"messages": [SYS] + msgs, "max_tokens": 30, **extra}, sid)
        e.model.script = None
        rows.append((st["how"], held, out))
        msgs = msgs + [back]
    return rows


def check_resume(d):
    """Two conversations, each in one thinking mode (another effort renders another first turn: a new sequence): answers whole,
    cut by a stop string, cut in the reasoning by max_tokens."""
    tok = T.FakeTok()
    end = E.thinking_end_token
    hows, old_hows, same = [], [], True
    for mode in ("thinking", "thinking:max"):
        turns = [("hello there", {"thinking_mode": mode}, tok.encode("say hi" + end + "Fine, thanks.") + [1]),
                 ("count", {"thinking_mode": mode, "stop": ["two"]}, tok.encode("count up" + end + "one two three") + [1]),
                 ("count to ten", {"thinking_mode": mode, "max_tokens": 4}, None),
                 ("how many?", {"thinking_mode": mode}, tok.encode("plan" + end + "Three.") + [1]), ("bye", {"thinking_mode": mode}, None)]
        rows = converse(T.held_engine(d, ctx=16384), turns, "conv")
        e2 = T.held_engine(d, ctx=16384)
        old = Earlier(e2)
        old_rows = converse(e2, turns, "conv")
        old.undo()
        hows.append([r[0] for r in rows])
        old_hows.append([r[0] for r in old_rows])
        same &= [r[1:] for r in rows] == [r[1:] for r in old_rows]
    say("serve.history_checkpoints", all(h == "resumed at checkpoint" for x in hows for h in x[1:]), f"{hows}")
    say("serve.history_same_output", same, "the answers and the tokens held at each answer's start as without the checkpoints")
    caught("serve.earlier_no_history", not all(h.startswith("resumed") for x in old_hows for h in x[1:]), f"{old_hows}")


def check_marks(d):
    e = T.held_engine(d, ctx=16384, marks=True)
    msgs = [SYS, u("a first question")]
    for t in ("b", "c", "d", "e"):
        out, st, held, back = T.held_turn(e, {"messages": msgs, "max_tokens": 8, "thinking_mode": "thinking"}, "mk")
        msgs = msgs + [back, u(t)]
    s = e.store.get("mk")
    marks = [list(mk[0]) for mk in (s.marks if s else [])]
    j = 3  # the second user message written anew
    edit = msgs[:j] + [{**msgs[j], "content": "written anew"}] + msgs[j + 1:]
    out, st, held, _ = T.held_turn(e, {"messages": edit, "max_tokens": 8, "thinking_mode": "thinking"}, "mk")
    f = T.held_engine(d, ctx=16384)
    fo, _, fheld, _ = T.held_turn(f, {"messages": edit, "max_tokens": 8, "thinking_mode": "thinking"}, "new")
    say("serve.message_checkpoints", e.mark_on and len(marks) >= 2 and st["how"] == "resumed at message checkpoint" and held == fheld and out == fo,
        f"{len(marks)} marks; message {j} changed: {st['how']}, held and answer as a new request {held == fheld and out == fo}")


def check_streamer(d):
    import serve
    e = T.make_engine(d)
    msg = a("Checking.", None, [("get_weather", {"city": "Rome", "days": 2}), ("ns::lookup", {"q": "ab", "deep": {"k": [1, 2]}})])
    text = completion("chat", msg)
    out = T.FakeTok().encode(text)
    req_tools = TOOLS

    def stream(fmt_calls=True):
        sm = serve.Streamer(e, "chat", req_tools)
        if not fmt_calls:
            sm.eng = type("Eng", (), {"E": type("F", (), {"stream_calls": staticmethod(lambda *x: None), **{k: getattr(e.E, k) for k in
                                                                                                         ("tool_stops", "eos_token", "edges")}})(), "tok": e.tok})()
        early, n_early = [], 0
        for n in range(1, len(out)):
            ds = sm.tool_deltas(out[:n])
            early += ds
        m = e.parse(out, "chat", req_tools, True, None)
        late = sm.final_tool_deltas(m)
        args = {}
        for x in early + late:
            args[x["index"]] = args.get(x["index"], "") + x["function"].get("arguments", "")
        return early, args, [c["function"]["arguments"] for c in m["tool_calls"]]
    early, args, want = stream()
    say("serve.stream_tool_calls", len(early) > 4 and [args[i] for i in sorted(args)] == want,
        f"{len(early)} deltas before the end; arguments joined = the message's {[args[i] for i in sorted(args)] == want}")
    early, args, want = stream(False)
    caught("serve.earlier_arguments_at_the_end", not len(early) > 4, f"{len(early)} deltas before the end without stream_calls")


def check_control_tokens(d):
    """A tool call or </think> counts only where the model wrote its special token: the same text spelled out by ordinary tokens
    (code, docs about the format) is content, streamed and parsed as such."""
    import serve
    e = T.make_engine(d)
    tok = T.FakeTok()
    sp = lambda t: [T.BASE + ord(c) for c in t]  # noqa: E731  (ordinary tokens, one a character)
    D, END = E.dsml_token, E.thinking_end_token
    block = f"\n\n<{D} calls>\n<{D} invoke name=\"get_weather\">\n<{D} parameter name=\"city\" string=\"true\">Rome</{D} parameter>\n</{D} invoke>\n</{D} calls>"
    doc = "The format is:" + block  # (an answer that ends with the example: the old text search parses it as a call)
    plain = sp(doc) + [1]  # the whole answer in ordinary tokens, then the end
    real = tok.encode("Checking." + block) + [1]  # the tool call written with the special tokens

    def stream(out, think="chat"):
        sm = serve.Streamer(e, think, TOOLS, True, edges=True)
        text, calls = {"content": "", "reasoning_content": ""}, []
        for n in range(1, len(out) + 1):
            for k, v in sm.deltas(out[:n]):
                text[k] += v
            calls += sm.tool_deltas(out[:n])
        m = e.parse(out, think, TOOLS, True, None)
        return text, calls + sm.final_tool_deltas(m), m
    t1, c1, m1 = stream(plain)
    t2, c2, m2 = stream(real)
    say("control.spelled_tool_call_is_text", not m1["tool_calls"] and m1["content"] == doc and t1["content"] == doc and not c1,
        f"parsed calls {len(m1['tool_calls'])}, content as written {m1['content'] == doc}, streamed {t1['content'] == doc}, tool deltas {len(c1)}")
    say("control.real_tool_call", [c["function"]["name"] for c in m2["tool_calls"]] == ["get_weather"] and m2["content"] == "Checking."
        and t2["content"] == "Checking." and len(c2) >= 2, f"calls {[c['function'] for c in m2['tool_calls']]}, streamed content {t2['content']!r}")
    # </think> spelled out in the reasoning: the thinking goes on to the real one
    th = tok.encode("about the ") + sp(END) + tok.encode(" tag" + END + "Done.") + [1]
    t3, _, m3 = stream(th, "thinking")
    say("control.spelled_think_end", m3["reasoning_content"] == f"about the {END} tag" and m3["content"] == "Done."
        and t3["reasoning_content"] == f"about the {END} tag" and t3["content"] == "Done.", f"{m3['reasoning_content']!r} / {m3['content']!r}")
    # the real tokenizer: the DSML marker spelled in pieces decodes to its stand-in, the special token to itself
    path = os.path.join(CKPT, "tokenizer.json")
    if os.path.isfile(path):
        from run import Tok
        rt = Tok(CKPT)
        pieces = rt.encode("<｜DS", add_special_tokens=False) + rt.encode("ML｜ calls>", add_special_tokens=False)
        special = rt.encode(f"<{D} calls>", add_special_tokens=False)
        got = (tools.decode(pieces, rt), tools.decode(special, rt))
        say("control.real_tokenizer", got[0] != rt.decode(pieces) and tools.restore(got[0]) == rt.decode(pieces) == f"<{D} calls>"
            and got[1] == f"<{D} calls>" and pieces != special, f"spelled {got[0]!r}, special {got[1]!r}")
    # counter-example: the decoded text searched as before (no control ids): a phantom tool call
    keep = e.E.decode
    e.E.decode = lambda ids, t: t.decode(ids)
    try:
        m5 = e.parse(plain, "chat", TOOLS, True, None)
    finally:
        e.E.decode = keep
    caught("control.text_search_phantom_call", bool(m5["tool_calls"]), f"{len(m5['tool_calls'])} calls from the spelled-out block")


def check_anthropic_stream(d):
    """/v1/messages streamed: each tool call a tool_use block opened at its name, its arguments input_json_delta events as they are
    written (a string parameter piece by piece), joined the call's input; the text before it closed first."""
    import serve
    e = T.make_engine(d)
    tok = T.FakeTok()
    body = 'print("hi")\nif x < 2:\n    y = "</p>"  # a\tb\n'  # (ASCII: what the stand-in model draws from)
    text = completion("chat", a("Let me write it.", None, [("write", {"path": "a.py", "content": body}), ("get_weather", {"city": "Rome", "days": 2})]))
    ids = tok.encode(text)
    atools = [{"name": "write", "description": "write a file", "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}}},
              {"name": "get_weather", "description": "the weather", "input_schema": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}]
    req = {"model": "m", "messages": [u("write a.py, then the weather in Rome")], "max_tokens": 400, "tools": atools}

    def run_stream(extra=None):
        e.model.script = ids
        h = T.Http(e)
        try:
            c, raw = h.post("/v1/messages", {**req, "stream": True, **(extra or {})}, raw=True)
            c2, full = h.post("/v1/messages", {**req, **(extra or {})})
        finally:
            h.close()
            e.model.script = None
        evs = T.sse_events(raw)
        blocks, open_ = [], None
        for n, ev in evs:
            if n == "content_block_start":
                blocks.append({"type": ev["content_block"]["type"], "start": ev["content_block"], "deltas": [], "stopped": False})
                open_ = ev["index"]
            elif n == "content_block_delta":
                blocks[ev["index"]]["deltas"].append(ev["delta"])
            elif n == "content_block_stop":
                blocks[ev["index"]]["stopped"] = True
        return c, evs, blocks, full
    c, evs, blocks, full = run_stream()
    tus = [b for b in blocks if b["type"] == "tool_use"]
    inputs = [json.loads("".join(x["partial_json"] for x in b["deltas"])) for b in tus]
    want = [x["input"] for x in full["content"] if x["type"] == "tool_use"]
    order = [b["type"] for b in blocks]
    stop = next((ev["delta"]["stop_reason"] for n, ev in evs if n == "message_delta"), None)
    say("anthropic.stream_tool_use", c == 200 and order == ["text", "tool_use", "tool_use"] and all(b["stopped"] for b in blocks)
        and inputs == want == [{"path": "a.py", "content": body}, {"city": "Rome", "days": 2}] and stop == "tool_use"
        and [b["start"]["name"] for b in tus] == ["write", "get_weather"] and all(b["start"]["input"] == {} for b in tus)
        and len({b["start"]["id"] for b in tus}) == 2,
        f"blocks {order}, inputs joined = the message's {inputs == want}, stop_reason {stop}")
    n_write = len(tus[0]["deltas"]) if tus else 0
    say("anthropic.stream_arguments_as_written", n_write >= 5, f"{n_write} input_json_delta events for the write call's arguments")
    c, evs, blocks, _ = run_stream({"tool_choice": {"type": "auto", "disable_parallel_tool_use": True}})
    say("anthropic.stream_one_call", [b["type"] for b in blocks] == ["text", "tool_use"], f"{[b['type'] for b in blocks]}")
    keep = serve.Streamer.tool_deltas
    serve.Streamer.tool_deltas = lambda self, out: []  # counter-example: the calls only at the end, each in one piece
    try:
        c, evs, blocks, _ = run_stream()
    finally:
        serve.Streamer.tool_deltas = keep
    n_old = len([b for b in blocks if b["type"] == "tool_use"][0]["deltas"]) if blocks else 0
    caught("anthropic.calls_at_the_end", n_old < 5, f"{n_old} delta for the write call")


def check_prompt_end(d):
    """The prompt-end checkpoint: the same prompt again (a retry, a regenerate, a later choice of n) runs no layer and gives the
    first run's output (greedy, and sampled with the same seed); where later prompts start with the prompt (tools declared) it
    replaces the history checkpoint, else (thinking without tools: the next prompt renders the answer with </think>) both stay."""
    import serve
    e = T.held_engine(d, ctx=16384)
    tools_req = {"messages": [SYS, u("weather in Paris?")], "tools": TOOLS, "max_tokens": 12, "thinking_mode": "thinking"}
    rows = []
    for extra in ({}, {"temperature": 1.0, "seed": 7}, {"temperature": 0.7, "top_k": 20, "seed": 3, "logprobs": True, "top_logprobs": 2}):
        req = {**tools_req, **extra}
        o1, s1 = e.chat(req, f"a{len(rows)}", None, given=False)
        n_pf = len(e.held)
        o2, s2 = e.chat(req, f"b{len(rows)}", None, given=False)  # the same request again (not named: found by its tokens)
        o3, s3 = e.chat({**req, "_choice": 0}, f"c{len(rows)}", None, given=False)
        f = T.held_engine(d, ctx=16384)
        of, _ = f.chat(req, "fresh", None, given=False)
        rows.append((s2["how"], s2["prefill_tokens"], len(e.held) == n_pf, o2 == o1 == o3 == of, s2["cached_tokens"] == s1["prompt_tokens"]))
    say("prompt_end.same_prompt", all(r[0] == "resumed at prompt end" and r[1] == 0 and r[2] and r[3] and r[4] for r in rows),
        f"(how, prefilled, no prefill call, output = the first run's = a new engine's, all cached): {rows}")
    tops = {x.sid: x for x in e.sessions.values() if x.top is not None}
    say("prompt_end.replaces_history_ckpt", "a0" in tops and "a1" in tops and all(x.ckpt is None for x in tops.values())
        and tops["a0"].top.logits is None and tops["a1"].top.logits is not None,
        f"history checkpoints {[x.ckpt is not None for x in tops.values()]}; logits kept: greedy on a screened head "
        f"{tops['a0'].top.logits is not None if 'a0' in tops else '-'} (none needed), sampled "
        f"{tops['a1'].top.logits is not None if 'a1' in tops else '-'} (the third request found a1's: the same prompt)")
    # n choices: the later ones start at the first one's prompt end (no prefill), each with its own noise
    h = T.Http(e)
    try:
        c, r = h.post("/v1/chat/completions", {**tools_req, "n": 3, "temperature": 1.0, "seed": 5})
    finally:
        h.close()
    hows = [x["how"] for x in (r.get("stbl") or {}).get("choices", [])]
    say("prompt_end.n_choices", c == 200 and hows[1:] == ["resumed at prompt end"] * 2 and all(x["prefill_tokens"] == 0 for x in r["stbl"]["choices"][1:]),
        f"{c} {hows}")
    # the next turn goes on from the prompt-end checkpoint when the answer comes back other than the model's tokens
    o1, s1, _, back = T.held_turn(e, tools_req, "t1", given=False)
    nxt = {**tools_req, "messages": tools_req["messages"] + [{**back, "content": "Sunny."}, u("and tomorrow?")]}
    o2, s2, _, _ = T.held_turn(e, nxt, "t2", given=False)
    of, _, _, _ = T.held_turn(T.held_engine(d, ctx=16384), nxt, "fresh", given=False)
    say("prompt_end.next_turn", s2["how"] == "resumed at checkpoint" and s2["cached_tokens"] >= s1["prompt_tokens"] and o2 == of,
        f"{s2['how']}, cached {s2['cached_tokens']} of {s2['prompt_tokens']} (the first prompt {s1['prompt_tokens']}), output as a new engine's {o2 == of}")
    # thinking without tools: both checkpoints; the next turn (its answer's reasoning dropped) from the history one
    plain = {"messages": [SYS, u("count to three")], "max_tokens": 12, "thinking_mode": "thinking"}
    e2 = T.held_engine(d, ctx=16384)
    o1, s1, _, back = T.held_turn(e2, plain, "p1", given=False)
    o1b, s1b, _, _ = T.held_turn(e2, plain, "p1b", given=False)
    sp = next(x for x in e2.sessions.values() if x.top is not None)
    nxt = {**plain, "messages": plain["messages"] + [back, u("and to four?")]}
    o2, s2, _, _ = T.held_turn(e2, nxt, "p2", given=False)
    of, _, _, _ = T.held_turn(T.held_engine(d, ctx=16384), nxt, "fresh", given=False)
    say("prompt_end.no_tools_thinking", s1b["how"] == "resumed at prompt end" and o1b == o1 and sp.ckpt is not None
        and s2["how"] == "resumed at checkpoint" and o2 == of and e2.stored_bytes() >= sp.top.nbytes + sp.ckpt.nbytes,
        f"again: {s1b['how']}; history checkpoint kept {sp.ckpt is not None}; next turn {s2['how']}, as a new engine's {o2 == of}")
    # a budget for one state: the prompt-end checkpoint of a session that has both goes first, the session stays
    e3 = T.held_engine(d, ctx=16384)
    T.held_turn(e3, plain, "q1", given=False)
    sq = next(x for x in e3.sessions.values() if x.top is not None)
    e3.budget = e3.store.budget = e3.stored_bytes() - 1
    e3.trim()
    say("prompt_end.trimmed_first", sq.top is None and sq.ckpt is not None and e3.store.get(sq.sid) is sq, "the prompt-end checkpoint dropped, the session kept")
    # counter-examples: the first token taken greedy while sampling; the checkpoint's state not loaded
    keep = serve.Engine.top_first
    serve.Engine.top_first = lambda self, top, ch, light: top.greedy
    try:
        req = {**tools_req, "temperature": 1.0, "seed": 11, "max_tokens": 4}
        r = [e.chat(req, f"x{i}", None, given=False)[0] for i in range(2)]
    finally:
        serve.Engine.top_first = keep
    caught("prompt_end.greedy_first_while_sampling", r[0] != r[1], f"{r}")
    keep = serve.Engine.switch_to

    def no_load(self, sess, at_checkpoint=False):
        if at_checkpoint == "top":
            self.cur = None
            sess.hist, sess.pending = array("i", sess.top.ids), []
            self.cur = sess
            return
        return keep(self, sess, at_checkpoint)
    serve.Engine.switch_to = no_load
    try:
        e4 = T.held_engine(d, ctx=16384)
        e4.chat(tools_req, "y1", None, given=False)
        e4.chat({**tools_req, "messages": [SYS, u("something else entirely")]}, "y2", None, given=False)
        r = run_ok = T.run(lambda: e4.chat(tools_req, "y3", None, given=False))  # (found y1's session by its tokens)
        o_first = T.held_engine(d, ctx=16384).chat(tools_req, "f", None, given=False)[0]
    finally:
        serve.Engine.switch_to = keep
    caught("prompt_end.state_not_loaded", isinstance(run_ok, str) or r[0] != o_first, f"{run_ok if isinstance(run_ok, str) else r[1]['how']}")


def main():
    if not os.path.isfile(os.path.join(CKPT, "encoding", "encoding.py")):
        sys.exit(f"{CKPT}: no encoding/encoding.py (the DeepSeek-V4.1 checkpoint directory)")
    with contextlib.redirect_stderr(open(os.devnull, "w")):  # serve's log lines
        for fn in (check_efforts, check_parse, check_history, check_tool_loop, check_stream, check_serve):
            r = T.run(fn)
            if isinstance(r, str):  # a check that could not run
                say(fn.__name__, False, r)
    print(f"test_ds_chat: {T.RESULTS['fail']} failed, {T.RESULTS['uncaught']} counter-examples not caught")
    sys.exit(1 if T.RESULTS["fail"] or T.RESULTS["uncaught"] else 0)


if __name__ == "__main__":
    main()
