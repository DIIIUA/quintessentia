"""Incremental Harmony channel parsing, independent of transports and token counts."""
from __future__ import annotations


class HarmonyStreamSplitter:
    MARKERS = ('<|start|>', '<|channel|>', '<|message|>', '<|end|>', '<|return|>',
               '<|im_start|>', '<|im_sep|>', '<|im_end|>', '<|meta_sep|>',
               '<|fim_suffix|>', '<|ghissue|>', '<|yield|>')

    def __init__(self, prompt_tail: str = ''):
        self.phase = 'answer'
        self.buf = ''
        self.header: str | None = None
        channel = max(prompt_tail.rfind('<|channel|>'), prompt_tail.rfind('<|meta_sep|>'))
        message = max(prompt_tail.rfind('<|message|>'), prompt_tail.rfind('<|im_sep|>'))
        start = max(prompt_tail.rfind('<|start|>'), prompt_tail.rfind('<|im_start|>'))
        if channel >= 0 and message > channel:
            self._channel(prompt_tail[channel:message])
        elif max(start, channel) > message:
            self.header = prompt_tail[max(start, channel):]

    def _channel(self, header: str):
        channel = header.replace('<|meta_sep|>', '<|channel|>').rsplit('<|channel|>', 1)
        name = channel[1].strip().split()[0] if len(channel) > 1 and channel[1].strip() else 'final'
        self.phase = 'thinking' if name == 'analysis' else 'answer'

    def push(self, text: str, final: bool = False) -> list[tuple[str, str]]:
        self.buf += text
        result = []
        while self.buf:
            matches = [(self.buf.find(marker), marker) for marker in self.MARKERS if marker in self.buf]
            if matches:
                index, marker = min(matches, key=lambda item: item[0])
                prefix, self.buf = self.buf[:index], self.buf[index+len(marker):]
                if self.header is not None:
                    self.header += prefix
                elif prefix:
                    result.append((self.phase, prefix))
                if marker in ('<|start|>', '<|im_start|>'):
                    self.header = marker
                elif marker in ('<|channel|>', '<|meta_sep|>'):
                    self.header = (self.header or '') + marker
                elif marker in ('<|message|>', '<|im_sep|>'):
                    self._channel(self.header or '')
                    self.header = None
                else:
                    # Message/turn terminators are protocol, never user-facing text.
                    self.header = None
                continue
            hold = 0
            for marker in self.MARKERS:
                for length in range(1, min(len(marker), len(self.buf)+1)):
                    if self.buf.endswith(marker[:length]):
                        hold = max(hold,length)
            emitted = self.buf[:-hold] if hold else self.buf
            self.buf = self.buf[-hold:] if hold else ''
            if self.header is not None:
                self.header += emitted
            elif emitted:
                result.append((self.phase,emitted))
            break
        if final:
            # Discard incomplete protocol delimiters/headers at EOS.
            self.buf = ''
            self.header = None
        return result
