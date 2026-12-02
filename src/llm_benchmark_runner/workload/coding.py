"""Compile complete model-native turns over frozen cases and distinct same-project context."""

from __future__ import annotations

from bisect import bisect_right
from itertools import accumulate

import hashlib
import json
import math
from functools import cached_property
from importlib import resources
from pathlib import Path

from jinja2 import TemplateError, nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from ..errors import BenchmarkError
from ..storage import digest
from .completions import CompletionFixture, CompletionFixtureFactory

NATURAL = "coding-turn-v2"
EXACT = "coding-append-2k-v2"
CODING = (NATURAL, EXACT)
CASES = json.loads((Path(__file__).resolve().parents[1] / "data/coding-cases-v2.json").read_text())
# Each file appears once. These parts of aiohttp predate the independent application exercises.
MODULES = (
    "helpers",
    "http_parser",
    "streams",
    "web_request",
    "web_urldispatcher",
    "http_writer",
    "web_protocol",
    "multipart",
    "connector",
    "client_reqrep",
    "client",
    "web_response",
    "web_app",
    "web_runner",
    "payload",
    "cookiejar",
    "web_fileresponse",
)


class Generation(Extension):
    """HF generation spans affect assistant masks, not rendered prompt text."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return nodes.Scope(parser.parse_statements(("name:endgeneration",), drop_needle=True))


def fail_template(message):
    raise TemplateError(message)


def reference_vectors(profile):
    initial = {**profile["golden"], "add_generation_prompt": True}
    more = profile.get("goldens", [])
    previous = [
        g
        for g in more
        if g.get("add_generation_prompt") is False
        and g["messages"]
        and g["messages"][-1]["role"] == "assistant"
    ]
    followups = [
        g
        for g in more
        if g.get("add_generation_prompt") is True and g["messages"] and g["messages"][-1]["role"] == "user"
    ]
    if not any(
        f["messages"][:-1] == h["messages"] and f["token_ids"][: len(h["token_ids"])] == h["token_ids"]
        for h in previous
        for f in followups
    ):
        raise BenchmarkError(
            "renderer goldens need an independent prior assistant turn (false) and its extended user turn (true)"
        )
    for g in [initial, *more]:
        if (
            type(g.get("add_generation_prompt")) is not bool
            or not g["token_ids"]
            or not all(type(i) is int and i >= 0 for i in g["token_ids"])
        ):
            raise BenchmarkError("invalid renderer golden generation flag or token IDs")
    return [initial, *more]


class Renderer:
    def __init__(self, profile, tokenizer):
        self.profile = profile
        self.tokenizer = tokenizer
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=[Generation, "jinja2.ext.loopcontrols"]
        )
        env.globals["raise_exception"] = fail_template
        env.filters["tojson"] = lambda value, **kwargs: json.dumps(value, ensure_ascii=False, **kwargs)
        try:
            self.template = env.from_string(profile["template"])
            for golden in reference_vectors(profile):
                if (
                    self.ids(golden["messages"], generate=golden["add_generation_prompt"])
                    != golden["token_ids"]
                ):
                    raise BenchmarkError(
                        "rendered golden token IDs differ from the independent renderer reference"
                    )
        except (TemplateError, TypeError, KeyError) as error:
            raise BenchmarkError(f"cannot qualify chat renderer: {error}") from error

    def ids(self, messages, *, generate):
        try:
            text = self.template.render(
                **self.profile.get("special_tokens", {}),
                **self.profile.get("template_kwargs", {}),
                messages=messages,
                tools=None,
                add_generation_prompt=generate,
            )
        except TemplateError as error:
            raise BenchmarkError(f"cannot render this model's chat template: {error}") from error
        return self.tokenizer.encode(text)


def load_profile(path, model, tokenizer, tokenizer_sha):
    if path is None:
        raise BenchmarkError(
            "coding workloads require --renderer-profile with a pinned template and independent golden token IDs"
        )
    profile = json.loads(path.read_text())
    if profile.get("model") != model or profile.get("tokenizer_sha256") != tokenizer_sha:
        raise BenchmarkError("renderer model or tokenizer digest differs from the requested model/tokenizer")
    template = (path.parent / profile.pop("template_path")).read_bytes()
    if hashlib.sha256(template).hexdigest() != profile.get("template_sha256"):
        raise BenchmarkError("chat template SHA-256 differs from renderer profile")
    profile["template"] = template.decode()
    if (
        not isinstance(profile.get("reference"), (str, dict))
        or not profile["reference"]
        or not isinstance(profile.get("thinking"), str)
        or not profile["thinking"].strip()
    ):
        raise BenchmarkError(
            "renderer needs independent reference provenance and an explicit thinking setting"
        )
    golden = profile["golden"]
    if (
        not isinstance(golden["token_ids"], list)
        or not golden["token_ids"]
        or not all(type(token) is int and token >= 0 for token in golden["token_ids"])
        or not any(m.get("role") == "user" for m in golden["messages"])
    ):
        raise BenchmarkError("golden must contain a user turn and its complete independent token IDs")
    sampling = profile["sampling"]
    if (
        set(sampling) - {"temperature", "top_p", "min_p", "top_k"}
        or not math.isfinite(sampling["temperature"])
        or sampling["temperature"] < 0
        or not 0 < sampling.get("top_p", 1) <= 1
        or not 0 <= sampling.get("min_p", 0) <= 1
    ):
        raise BenchmarkError("invalid renderer sampling settings")
    stop = profile.get("stop")
    if not isinstance(stop, list) or not all(isinstance(s, str) and s for s in stop):
        raise BenchmarkError("renderer stop must be a list of model stop strings (possibly empty)")
    if (
        type(profile.get("expected_prompt_overhead", 0)) is not int
        or profile.get("expected_prompt_overhead", 0) < 0
    ):
        raise BenchmarkError("expected_prompt_overhead must be a nonnegative integer")
    spans = profile.get("reasoning_spans")
    if spans is not None:
        if (
            not isinstance(spans, dict)
            or set(spans) != {"start", "end", "answer_after_end"}
            or type(spans["answer_after_end"]) is not bool
        ):
            raise BenchmarkError("reasoning_spans requires start, end and a boolean answer_after_end")
        markers = [spans["start"], spans["end"]]
        if profile.get("answer_marker") is not None:
            markers.append(profile["answer_marker"])
        if not all(isinstance(m, str) and m for m in markers) or len(set(markers)) != len(markers):
            raise BenchmarkError("reasoning and answer markers must be distinct nonempty strings")
    Renderer(profile, tokenizer)
    return profile


class ContextPack:
    """Read stable source bytes from the exact aiohttp distribution pinned by the lockfile."""

    def __init__(self, manifest=None, root=None):
        self.manifest = manifest
        self.root = root

    def sources(self):
        if self.manifest is None:
            base = resources.files("aiohttp")
            for module in MODULES:
                yield f"aiohttp/{module}.py", base.joinpath(module + ".py").read_text(encoding="utf-8")
            return
        seen_paths = set()
        seen_digests = set()
        for entry in self.manifest["files"]:
            name, expected = entry["path"], entry["sha256"]
            relative = Path(name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or name in seen_paths
                or expected in seen_digests
            ):
                raise BenchmarkError(f"unsafe or duplicate context source entry: {name}")
            seen_paths.add(name)
            seen_digests.add(expected)
            path = (self.root / relative).resolve()
            if not path.is_relative_to(self.root):
                raise BenchmarkError(f"context file escapes selected root: {name}")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != expected:
                raise BenchmarkError(f"context file digest differs from the selected pack: {name}")
            yield name, raw.decode("utf-8")

    @cached_property
    def blocks(self):
        blocks = []
        for filename, contents in self.sources():
            lines = contents.splitlines(keepends=True)
            for start in range(0, len(lines), 8):
                excerpt = "".join(lines[start : start + 8]).rstrip()
                if excerpt:
                    blocks.append(f"{filename} lines {start + 1}–{min(start + 8, len(lines))}\n{excerpt}\n")
        if not blocks:
            raise BenchmarkError("context pack contains no nonempty source excerpts")
        return blocks

    @cached_property
    def identity(self):
        return {
            "id": CASES["version"],
            "provenance": CASES["provenance"],
            "cases_sha256": digest(CASES),
            "background_sha256": digest(self.blocks),
            **(
                {
                    "source_pack": {k: self.manifest[k] for k in ("id", "source", "revision", "description")},
                    "source_manifest_sha256": digest(self.manifest),
                    "source_file_count": len(self.manifest["files"]),
                }
                if self.manifest
                else {}
            ),
        }


PACK = ContextPack()


def select_pack(root, manifest_path):
    if root is None:
        if manifest_path is not None:
            raise BenchmarkError("--context-pack requires --context-root for its frozen files")
        return PACK
    if manifest_path is None:
        manifest_path = Path(__file__).resolve().parents[1] / "data/aiohttp-source-pack.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not all(
        isinstance(manifest.get(k), str) and manifest[k].strip()
        for k in ("id", "source", "revision", "description")
    ):
        raise BenchmarkError("context manifest requires id, source, revision and description")
    if not isinstance(manifest.get("files"), list) or not manifest["files"]:
        raise BenchmarkError("context manifest needs an ordered list of hashed source files")
    return ContextPack(manifest, root.resolve())


class CodingFactory:
    def __init__(self, tokenizer, settings, overhead, extra, pack=PACK):
        self.renderer = Renderer(settings["renderer"], tokenizer)
        self.settings = settings
        self.overhead = overhead
        self.extra = extra
        self._sizes = {}
        self.pack = pack

    @cached_property
    def block_ends(self):
        # Estimates exclude merges across excerpt boundaries. Choose a starting
        # point cheaply, then measure the complete rendered prompt to correct it.
        return [0, *accumulate(self.renderer.tokenizer.count(block + "\n") for block in self.pack.blocks)]

    def fixture(self, *, identity, depth, case):
        nonce = hashlib.sha256(identity.encode()).hexdigest()[:16]
        system = {
            "role": "system",
            "content": f"Session {nonce}. You are helping maintain a Python application that uses aiohttp.",
        }
        question = {"role": "user", "content": CASES["cases"][case]}
        exact = self.settings["workload"] == EXACT
        if not depth and not exact:
            final = self.renderer.ids([system, question], generate=True)
            return CompletionFixture(identity, 0, None, self._prompt(final))
        blocks = self.pack.blocks

        def messages(material):
            reference = {"role": "user", "content": "Earlier library source reference:\n" + material}
            ack = {
                "role": "assistant",
                "content": "I have the aiohttp source reference. What change should I review?",
            }
            return [system, reference, ack]

        def render_reference(material):
            history = messages(material)
            prefix = self.renderer.ids(history, generate=False)
            final = self.renderer.ids(history + [question], generate=True)
            if final[: len(prefix)] != prefix:
                raise BenchmarkError(
                    "model template does not preserve the complete prior turn as a token prefix"
                )
            return prefix, final

        def render(n):
            return render_reference("\n".join(blocks[:n]))

        if not depth:
            # Preserve every role and the final user request. Vary only the
            # end of a real source excerpt inside the earlier user message.
            tokenizer = self.renderer.tokenizer
            material = []
            for block in blocks:
                material.append(block)
                if len(material) % 16 == 0 and tokenizer.count("\n".join(material)) >= 2500:
                    break
            all_ids = tokenizer.encode("\n".join(material))
            target = 2048 - self.overhead
            for start in (0, 1, 4, 8):
                guess = target - len(render_reference("")[1])
                visited = set()
                for _ in range(8):
                    if guess <= 0 or start + guess > len(all_ids) or guess in visited:
                        break
                    visited.add(guess)
                    source = tokenizer.decode(all_ids[start : start + guess])
                    final = render_reference(source)[1]
                    if len(final) == target:
                        return CompletionFixture(identity, 0, None, self._prompt(final))
                    guess += target - len(final)
            raise BenchmarkError(
                "could not form an exact 2048-token cold turn from the distinct source material"
            )

        # Choose whole source excerpts. The natural history bin can be slightly below target.
        def split(prefix, final):
            return len(final) - 2048 if exact else len(prefix)

        def actual_size(n):
            history = messages("\n".join(blocks[:n]))
            ids = (
                self.renderer.ids(history + [question], generate=True)
                if exact
                else self.renderer.ids(history, generate=False)
            )
            return len(ids) + self.overhead - (2048 if exact else 0)

        base = actual_size(0)
        ends = self.block_ends
        lo, hi = 0, len(blocks)
        hint = self._sizes.get((case, depth), max(0, bisect_right(ends, depth - base) - 1))
        # Bracket using actual render lengths; use the cumulative token estimate
        # as an interpolation hint. The bracket shrinks even when estimates drift.
        while lo < hi:
            index = min(hi, max(lo + 1, hint))
            measured = actual_size(index)
            if measured <= depth:
                lo = index
                hint = max(lo + 1, bisect_right(ends, ends[index] + depth - measured) - 1)
            else:
                hi = index - 1
                hint = min(hi, bisect_right(ends, ends[index] + depth - measured) - 1)
        self._sizes[case, depth] = lo
        prefix, final = render(lo)
        split_at = split(prefix, final)
        actual = split_at + self.overhead
        if split_at <= 0 or not 0 <= depth - actual <= max(512, int(depth * 0.05)):
            raise BenchmarkError(
                f"distinct source cannot supply history bin {depth} (available {actual}); choose another depth"
            )
        setup = final[: split_at + self.extra]
        return CompletionFixture(identity, actual, self._prompt(setup), self._prompt(final))

    def _prompt(self, ids):
        return CompletionFixtureFactory._prompt(ids, expected_server_tokens=len(ids) + self.overhead)
