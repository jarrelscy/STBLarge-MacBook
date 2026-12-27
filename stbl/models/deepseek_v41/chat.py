"""DeepSeek-V4.1's chat encoding: the checkpoint's own encoding/encoding.py (encode_messages; the chat or thinking mode).

thinking_mode: "chat"; "thinking" (the encoder's default reasoning effort, high); "thinking:<effort>" that reasoning_effort, as
encode_messages takes it: low, high, max, or an integer from 1 to 100 (written in digits)."""

import importlib.util
import os
import types


OTHER_MEDIA = ("video", "video_url", "audio", "audio_url", "input_audio")


def _normalize_blocks(blocks):
    out = None
    for i, b in enumerate(blocks):
        if not isinstance(b, dict):
            if out is not None:
                out.append(b)
            continue
        t = b.get("type")
        if t in OTHER_MEDIA:
            raise ValueError(f"{t} parts: the server takes text and images on this model")
        nb = b
        if t == "image" and isinstance(b.get("image"), str) and not any(k in b for k in ("source", "url", "data")):
            nb = {**b, "url": b["image"]}
        elif t is None and isinstance(b.get("image"), str) and not any(k in b for k in ("source", "url", "data")):
            nb = {**b, "type": "image", "url": b["image"]}
        elif t is None and "image_url" in b:
            nb = {**b, "type": "image_url"}
        elif t == "tool_result" and isinstance(b.get("content"), (list, tuple)):
            inner = _normalize_blocks(b["content"])
            if inner is not b["content"]:
                nb = {**b, "content": inner}
        if nb is not b:
            if out is None:
                out = list(blocks[:i])
            out.append(nb)
        elif out is not None:
            out.append(b)
    return blocks if out is None else out


def _normalize_media(msgs):
    """Refuse video/audio parts and adapt {"type": "image", "image": ...} for encoding.py without mutating callers' dicts."""
    out = None
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            if out is not None:
                out.append(m)
            continue
        nm = m
        for key in ("content", "content_blocks"):
            v = m.get(key)
            if isinstance(v, (list, tuple)):
                nv = _normalize_blocks(v)
                if nv is not v:
                    if nm is m:
                        nm = dict(m)
                    nm[key] = nv
        if nm is not m:
            if out is None:
                out = list(msgs[:i])
            out.append(nm)
        elif out is not None:
            out.append(m)
    return msgs if out is None else out


def mode_of(thinking_mode):
    """(encode_messages' thinking_mode, its reasoning_effort or None) of the engine's thinking_mode."""
    mode, sep, eff = (thinking_mode or "chat").partition(":")
    if mode not in ("chat", "thinking") or sep and (mode == "chat" or not eff):
        raise ValueError(f"thinking_mode {thinking_mode!r}: chat or thinking[:low|high|max|1-100]")
    return mode, None if not eff else int(eff) if eff.isascii() and eff.isdigit() else eff


REMINDER_OPEN, REMINDER_CLOSE = "<system-reminder>", "</system-reminder>"


def reminder_only(text):
    """Whether text is one or more <system-reminder>...</system-reminder> blocks (as Claude Code adds them after tool results)
    and white space between them, and not blank: an unclosed or nested reminder, or any other text, is not."""
    rest = text.strip()
    if not rest:
        return False
    while rest:
        if not rest.startswith(REMINDER_OPEN):
            return False
        body, sep, rest = rest[len(REMINDER_OPEN):].partition(REMINDER_CLOSE)
        if not sep or REMINDER_OPEN in body:
            return False
        rest = rest.lstrip()
    return True


def tool_loop_turns(find_last_user_index):
    """encoding.find_last_user_index with one more message that starts no turn: a user message of tool results whose other
    blocks are text made of <system-reminder> blocks only (Claude Code's after a tool result; an OpenAI client's user message of
    them right after tool messages, which merge_tool_messages puts in the same message). The official rule counts such a message
    as the user's turn, so in the thinking mode without tools the reasoning of the tool calls before it is dropped and the prompt
    no longer starts with the one before (whose cached state then cannot be reused). The text still renders where it stands, in
    the same <｜User｜> block after the results (ds41-fast's encoding1214 last_user_index, the same rule). Real text, an image
    (by then a text block of the image placeholder) or a blank text block next to the results still starts a turn."""
    def continuation(m):
        blocks = m.get("content_blocks") if m.get("role") == "user" else None
        if not blocks or not any(isinstance(b, dict) and b.get("type") == "tool_result" for b in blocks):
            return False
        others = [b for b in blocks if not (isinstance(b, dict) and b.get("type") == "tool_result")]
        return bool(others) and all(isinstance(b, dict) and b.get("type") == "text" and reminder_only(b.get("text") or "")
                                    for b in others)

    def last_user_index(messages):
        return find_last_user_index([{**m, "content_blocks": [b for b in m["content_blocks"] if b.get("type") == "tool_result"]}
                                     if continuation(m) else m for m in messages])
    last_user_index.tool_loop = True
    return last_user_index


def load_encoding(ckpt):
    """The checkpoint's encoding/encoding.py as a module of this Chat's own (the file read, never changed), its turn rule
    tool_loop_turns' when it has find_last_user_index; the module named encoding stays the official one."""
    path = os.path.join(ckpt, "encoding", "encoding.py")
    spec = importlib.util.spec_from_file_location(f"stbl_dsv41_encoding_{abs(hash(os.path.abspath(path))):x}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if hasattr(mod, "find_last_user_index"):
        mod.find_last_user_index = tool_loop_turns(mod.find_last_user_index)
    return mod


class Chat:
    def __init__(self, ckpt):
        encoding = load_encoding(ckpt)
        self.E = encoding
        self.eos_token, self.thinking_end_token = encoding.eos_token, encoding.thinking_end_token
        self.ckpt, self._fast = ckpt, None
        # An encoder that tokenizes its own prompts (encoding.tokenize_prompt, the official way from DeepSeek-V4.1-Flash-1214 on):
        # control tokens only where the template writes them; the same text in the caller's messages (user, system, tool results,
        # tool definitions, response_format) is plain text. The prompt's ids then come from it (model_registry.Format.native_ids),
        # not from the rendered text tokenized whole; an encoder without it keeps the text's tokens, as its own checkpoint does.
        if hasattr(encoding, "tokenize_prompt") and os.path.isfile(os.path.join(ckpt, "tokenizer.json")):
            self.encode_ids, self.history_ids, self.prefix_ids = self._encode_ids, self._history_ids, self._prefix_ids

    def prompt_ids(self, prompt):
        """The ids of an intact prompt of the encoder (encode_messages' result) by its own tokenize_prompt, on the checkpoint's
        tokenizer.json (what it reads of a fast tokenizer: its backend_tokenizer, the tokenizers library's)."""
        if self._fast is None:
            from tokenizers import Tokenizer
            self._fast = types.SimpleNamespace(backend_tokenizer=Tokenizer.from_file(os.path.join(self.ckpt, "tokenizer.json")))
        return self.E.tokenize_prompt(prompt, self._fast)

    def _encode_ids(self, msgs, thinking_mode="chat"):
        return self.prompt_ids(self.encode(msgs, thinking_mode))

    def _history_ids(self, msgs, thinking_mode="chat"):
        """history()'s ids: the prompt's ids without the template markers history() cuts off its text, each one id (the text
        before them is tokenized up to there on its own, so the ids are those of every later prompt's start). None where
        history() has none."""
        E = self.E
        user, asst = getattr(E, "USER_SP_TOKEN", None), getattr(E, "ASSISTANT_SP_TOKEN", None)
        if not (msgs and user and asst):
            return None
        if msgs[-1].get("role") == "assistant":
            p, head = self.encode(list(msgs) + [{"role": "user", "content": ""}], thinking_mode), (user, asst)
        else:
            p, head = self.encode(msgs, thinking_mode), (asst,)
        for end in (E.thinking_start_token, E.thinking_end_token):
            tail = head + (end,)
            cut = len(p) - len("".join(tail))
            if p.endswith("".join(tail)):
                spans = [s for s in getattr(p, "special_spans", ()) if s[1] > cut]
                if [p[a:b] for a, b in spans] != list(tail) or spans[0][0] != cut:
                    return None  # not the template's own markers
                return self.prompt_ids(p)[:-len(tail)]
        return None

    def _prefix_ids(self, msgs, thinking_mode="chat"):
        """The ids of the leading system message's prompt alone (model_registry.Format.prefix's text, as this encoder tokenizes
        it); None without one."""
        return self._encode_ids(msgs[:1], thinking_mode) if msgs and msgs[0].get("role") == "system" else None

    def segment_ids(self, prev, full):
        """The multi-turn replay's new ids (scripts/bench_suite.py build) after a history's ids `prev` in a prompt's ids `full`,
        which begin with them: the rest of `full`."""
        return full[len(prev):]

    def _mode(self, thinking_mode):
        mode, eff = mode_of(thinking_mode)
        levels = getattr(self.E, "REASONING_EFFORT_MAPPINGS", {})
        if eff is not None and not (isinstance(eff, int) and 1 <= eff <= 100 or eff in levels):
            raise ValueError(f"reasoning_effort {eff!r}: {', '.join(levels)} or an integer from 1 to 100")
        return mode, eff

    def encode(self, msgs, thinking_mode="chat"):
        mode, eff = self._mode(thinking_mode)
        msgs = _normalize_media(msgs)
        return self.E.encode_messages(msgs, thinking_mode=mode, **({"reasoning_effort": eff} if eff is not None else {}))

    def history(self, msgs, thinking_mode="chat"):
        """The text every later prompt of the conversation starts with: the prompt for msgs without its generation prompt (the
        "<｜Assistant｜>" and thinking token the encoder writes after the last user message). msgs ending with an answer: the
        prompt with a user message after them, without that message, as a later prompt renders them (in the thinking mode the
        encoder drops the reasoning of the answers before the last user message). None for another shape, and for an encoding
        without these names."""
        E = self.E
        user, asst = getattr(E, "USER_SP_TOKEN", None), getattr(E, "ASSISTANT_SP_TOKEN", None)
        if not (msgs and user and asst):
            return None
        if msgs[-1].get("role") == "assistant":
            text, head = self.encode(list(msgs) + [{"role": "user", "content": ""}], thinking_mode), user + asst
        else:
            text, head = self.encode(msgs, thinking_mode), asst
        for end in (E.thinking_start_token, E.thinking_end_token):
            if text.endswith(head + end):
                return text[:-len(head + end)]
        return None
