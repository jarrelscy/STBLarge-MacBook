"""DeepSeek-V4.1's completions: reasoning, content and DSML tool calls, by the checkpoint's own parser
(encoding.parse_message_from_completion_text).

stream_calls reads the calls of a growing completion by the parser's own rules (parse_tool_calls: its tags, its two patterns,
">\\n" between tags), a call once the tag after its name has begun, a parameter once its closing tag has, and a string
parameter's value as it is written (its JSON so far, without the closing quote, is the start of its JSON once whole). The parser gives a
call's arguments as text: each parameter "key": value, a string one as JSON, another as the model wrote it; serve streams them
as JSON, so a parameter is streamed only while its JSON is that text (else the rest comes with the final message), and a
completion the parser would refuse (a duplicate parameter, a malformed tag) streams nothing more.

decode reads a completion from its token ids: the DSML marker, </think> and the other control strings count only where the
model wrote their special tokens; spelled out in ordinary tokens (code, docs about the format) they are text, which the parser
and the stream never take for a tool call or the end of the thinking."""

import json
import re


PLAIN = 0x10FF00  # the first of the characters that stand for a control string written as ordinary text (Unicode private use)


class Tools:
    def __init__(self, chat):
        self.E = chat.E
        self.stops = [f"\n\n<{self.E.dsml_token}{self.E.tool_calls_block_name}"]  # where the tool calls block starts
        # the control strings the parser reads, each a token of its own: the tool calls' DSML marker, the end of the thinking, ...
        self.controls = [c for c in (getattr(self.E, n, None) for n in ("dsml_token", "thinking_end_token", "thinking_start_token",
                                                                       "eos_token", "bos_token")) if c]
        self.plain = {c: chr(PLAIN + k) for k, c in enumerate(self.controls)}
        self.back = {v: c for c, v in self.plain.items()}
        self._ids = {}  # tokenizer -> {control token id: its string}

    def control_ids(self, tok):
        """{id: string} of the control strings that are one token of tok's (the special tokens the model writes them with)."""
        k = id(tok)
        if k not in self._ids:
            got = {}
            for c in self.controls:
                ids = tok.encode(c, add_special_tokens=False)
                if len(ids) == 1 and tok.decode(ids) == c:
                    got[ids[0]] = c
            self._ids[k] = got
        return self._ids[k]

    def decode(self, ids, tok):
        """The text of a completion's ids with each control string (DSML, </think>, ...) only where the model wrote its special
        token: one spelled out by ordinary tokens (in code, in docs about the format, in a quoted tool call) is its stand-in
        character (restore() gives it back), so the parser, the stream's stops and the thinking split never read it as a tool
        call or the end of the thinking (ds41-fast's MarkedText: control markers recognised only where the control token was
        emitted). (A stand-in character the model writes itself, U+10FF00 to U+10FF04, comes back as its control string.)"""
        ctl = self.control_ids(tok)
        parts, run = [], []

        def flush():
            if run:
                t = tok.decode(run)
                for c in self.controls:
                    if c in t:
                        t = t.replace(c, self.plain[c])
                parts.append(t)
                run.clear()
        for t in ids:
            if t in ctl:
                flush()
                parts.append(ctl[t])
            else:
                run.append(t)
        flush()
        return "".join(parts)

    def restore(self, text):
        """decode()'s text as the model wrote it: each stand-in character its control string again."""
        if not text or not any(v in text for v in self.back):
            return text
        for v, c in self.back.items():
            text = text.replace(v, c)
        return text

    def parse(self, text, thinking_mode):
        return self.E.parse_message_from_completion_text(text, (thinking_mode or "chat").partition(":")[0])

    def stream_calls(self, text, tools=None):
        """[{"name", "params": [(key, value)], "closed"}] of a growing completion (after its thinking, when closed); the last
        call's "open": (key, its value so far) while a string parameter of it is being written."""
        E = self.E
        if not all(hasattr(E, n) for n in ("tool_call_tag_name", "tool_parameter_tag_name", "_split_tool_name")):
            return None
        text = text.partition(E.thinking_end_token)[2] if E.thinking_end_token in text else text
        i = text.find(self.stops[0])
        if i < 0:
            return []
        d = E.dsml_token
        call_o, call_c = f"<{d}{E.tool_call_tag_name}", f"</{d}{E.tool_call_tag_name}"
        par_o, par_c = f"<{d}{E.tool_parameter_tag_name}", f"/{d}{E.tool_parameter_tag_name}"

        def next_tag(at, tags):  # (position, tag) of the first of tags from at; (-1, None) for none yet
            found = [(p, t) for t in tags for p in [text.find(t, at)] if p >= 0]
            return min(found) if found else (-1, None)
        calls, at = [], i + len(self.stops[0])
        while True:
            j = text.find(call_o, at)
            if j < 0 or text[at:j] != ">\n":  # the block's end, not there yet or malformed
                return calls
            at = j + len(call_o)
            k, tag = next_tag(at, (par_o, call_c))
            name = re.findall(r'^\s*name="(.*?)">\n$', text[at:k], flags=re.DOTALL) if k >= 0 else []
            if len(name) != 1:
                return calls
            try:
                name = E._split_tool_name(name[0])[1]
            except AssertionError:
                return calls
            call = {"name": name, "params": [], "closed": False}
            calls.append(call)
            at = k + len(tag)
            while tag == par_o:
                q = text.find(par_c, at)
                if q < 0:  # a parameter still being written: a string one's value so far (less what may be its closing tag)
                    head = re.match(r' name="([^"]*)" string="true">', text[at:])
                    if head and head.group(1) not in dict(call["params"]):
                        v, end = text[at + head.end():], "<" + par_c
                        v = next((v[:-n] for n in range(min(len(end) - 1, len(v)), 0, -1) if v.endswith(end[:n])), v)
                        call["open"] = (head.group(1), v.rstrip("\ufffd"))
                    return calls
                kv = re.findall(r'^ name="(.*?)" string="(true|false)">(.*?)<$', text[at:q], flags=re.DOTALL)
                if len(kv) != 1 or kv[0][0] in dict(call["params"]):
                    return calls
                key, is_str, v = kv[0]
                if is_str == "false":
                    try:
                        val = json.loads(v)
                    except ValueError:
                        return calls
                    if json.dumps(val, ensure_ascii=False) != v:  # not its JSON as written: the rest with the final message
                        return calls
                    v = val
                call["params"].append((key, v))
                at = q + len(par_c)
                k, tag = next_tag(at, (par_o, call_c))
                if k < 0 or text[at:k] != ">\n":
                    return calls
                at = k + len(tag)
            call["closed"] = True
